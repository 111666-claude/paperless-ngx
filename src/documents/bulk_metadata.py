"""Two-phase preview-and-confirm for bounded metadata-only bulk edits.

The legacy ``/api/documents/bulk_edit/`` endpoint dispatches one method per
request to a tracked Celery operation that applies changes document by
document. This module implements a different contract for the case where a
bounded set of documents (e.g. a batch of contracts) must all end up with the
same classification and tags:

1. ``preview_bulk_metadata`` resolves the combined change once and reports,
   per document, the current values, the proposed values and the acting
   user's write permission. Each document also receives an opaque revision
   token fingerprinting the metadata this operation can touch.
2. ``confirm_bulk_metadata`` re-runs every check inside a single database
   transaction with the document rows locked in a stable order: the requested
   set must still exist exactly, every revision token must still match the
   current state (so a concurrent tag/classification change is detected) and
   every document must still be writable by the user. Only then are the
   writes performed. Any failure raises ``BulkMetadataRejected`` and the
   transaction rolls back, so the batch is all-or-nothing.

Only metadata fields are in scope: document type, correspondent, storage
path and tags. PDF files, archive files and OCR/content are never touched by
this flow. The legacy bulk edit API is unchanged.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import Final

from auditlog.context import set_actor
from auditlog.models import LogEntry
from django.conf import settings
from django.core.signing import BadSignature
from django.core.signing import Signer
from django.db import transaction

from documents.models import Correspondent
from documents.models import Document
from documents.models import DocumentType
from documents.models import PaperlessTask
from documents.models import StoragePath
from documents.models import Tag
from documents.permissions import permitted_document_ids
from documents.tasks import bulk_update_documents

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from django.contrib.auth.models import User

logger: logging.Logger = logging.getLogger("paperless.bulk_metadata")

VERSION_SIGNER_SALT: Final[str] = "documents.bulk_metadata.version"
VERSION_ALGORITHM: Final[str] = "sha256"

# Blocker codes surfaced to the API client in the confirm error response.
BLOCKER_NOT_FOUND: Final[str] = "not_found"
BLOCKER_SET_MISMATCH: Final[str] = "set_mismatch"
BLOCKER_VERSION_CHANGED: Final[str] = "version_changed"
BLOCKER_PERMISSION_DENIED: Final[str] = "permission_denied"

# Permission reasons reported by the preview's per-document permission block.
PERM_REASON_SUPERUSER: Final[str] = "superuser"
PERM_REASON_OWNER: Final[str] = "owner"
PERM_REASON_UNOWNED: Final[str] = "unowned"
PERM_REASON_OBJECT_PERMISSION: Final[str] = "object_permission"
PERM_REASON_INACTIVE: Final[str] = "inactive"
PERM_REASON_MISSING_GLOBAL_CHANGE: Final[str] = "missing_global_change_permission"
PERM_REASON_OBJECT_DENIED: Final[str] = "object_change_permission_denied"


class BulkMetadataError(Exception):
    """Base class for failures of the preview/confirm flow."""


@dataclass(frozen=True)
class BulkMetadataBlocker:
    """One document-level reason the batch cannot be committed."""

    document_id: int | None
    code: str
    message: str


class BulkMetadataAccessDenied(BulkMetadataError):
    """The user cannot even view one or more requested documents."""

    def __init__(self, blockers: list[BulkMetadataBlocker]) -> None:
        self.blockers = blockers
        super().__init__("; ".join(blocker.message for blocker in blockers))


class BulkMetadataRejected(BulkMetadataError):
    """Confirm-time revalidation failed; nothing was written."""

    def __init__(self, blockers: list[BulkMetadataBlocker]) -> None:
        self.blockers = blockers
        super().__init__("; ".join(blocker.message for blocker in blockers))


@dataclass(frozen=True)
class TaxonomyRef:
    """A classification value as shown in the preview (id plus display name)."""

    id: int | None
    name: str | None


@dataclass(frozen=True)
class DocumentSnapshot:
    """The in-scope metadata state of one document."""

    document_type: TaxonomyRef
    correspondent: TaxonomyRef
    storage_path: TaxonomyRef
    tags: tuple[TaxonomyRef, ...]


@dataclass(frozen=True)
class TaxonomyMaps:
    """Display names for every taxonomy id referenced by a preview/confirm."""

    document_types: dict[int, str]
    correspondents: dict[int, str]
    storage_paths: dict[int, str]
    tags: dict[int, str]


@dataclass
class DocumentPlan:
    """The resolved old/new state and write plan for one document."""

    document: Document
    current: DocumentSnapshot
    proposed: DocumentSnapshot
    version: str
    new_version: str
    permission: dict[str, Any]
    type_changed: bool
    correspondent_changed: bool
    storage_path_changed: bool
    tags_changed: bool
    add_expanded: frozenset[int]
    remove_expanded: frozenset[int]

    @property
    def changed(self) -> bool:
        return (
            self.type_changed
            or self.correspondent_changed
            or self.storage_path_changed
            or self.tags_changed
        )


def _version_signer() -> Signer:
    return Signer(salt=VERSION_SIGNER_SALT, algorithm=VERSION_ALGORITHM)


def _fingerprint(
    *,
    document_id: int,
    modified_iso: str,
    document_type_id: int | None,
    correspondent_id: int | None,
    storage_path_id: int | None,
    tag_ids: Sequence[int],
) -> str:
    """Hash exactly the metadata this operation reads and can change.

    Tag membership is part of the fingerprint even though M2M through rows do
    not update ``Document.modified``, so a concurrent tag edit invalidates the
    preview token just like a classification change does.
    """
    material = "\n".join(
        [
            str(document_id),
            modified_iso,
            str(document_type_id),
            str(correspondent_id),
            str(storage_path_id),
            ",".join(str(tag_id) for tag_id in sorted(tag_ids)),
        ],
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _token_for_state(
    document: Document,
    tag_ids: Sequence[int],
    *,
    document_type_id: int | None,
    correspondent_id: int | None,
    storage_path_id: int | None,
) -> str:
    fingerprint = _fingerprint(
        document_id=document.pk,
        modified_iso=(document.modified.isoformat() if document.modified else ""),
        document_type_id=document_type_id,
        correspondent_id=correspondent_id,
        storage_path_id=storage_path_id,
        tag_ids=tag_ids,
    )
    return _version_signer().sign(f"{document.pk}:{fingerprint}")


def parse_version_token(token: str) -> tuple[int, str] | None:
    """Return ``(document_id, fingerprint)`` for a preview token, or None."""
    try:
        payload = _version_signer().unsign(token)
    except BadSignature:
        return None
    document_id_raw, separator, fingerprint = payload.partition(":")
    if not separator or not fingerprint:
        return None
    try:
        return int(document_id_raw), fingerprint
    except ValueError:
        return None


def _current_tag_ids(document_ids: Sequence[int]) -> dict[int, list[int]]:
    """Sorted direct tag ids per document in one query."""
    rows = (
        Document.tags.through.objects.filter(document_id__in=list(document_ids))
        .order_by("document_id", "tag_id")
        .values_list("document_id", "tag_id")
    )
    result: dict[int, list[int]] = {document_id: [] for document_id in document_ids}
    for document_id, tag_id in rows:
        result[document_id].append(tag_id)
    return result


def _writable_document_ids(user: User) -> set[int]:
    """Documents the user may change with the metadata-only bulk flow.

    Mirrors the metadata branches of
    :func:`documents.permissions.has_document_operation_permissions`: active
    users need the global ``documents.change_document`` permission and an
    owner/unowned/guardian change grant on every row. Superusers pass.
    """
    if not user.is_active or not user.is_authenticated:
        return set()
    if user.is_superuser:
        return set(Document.objects.values_list("pk", flat=True))
    if not user.has_perm("documents.change_document"):
        return set()
    return set(permitted_document_ids(user, perm="change_document"))


def _viewable_document_ids(user: User, document_ids: Sequence[int]) -> set[int]:
    if not user.is_active or not user.is_authenticated:
        return set()
    if user.is_superuser:
        return set(document_ids)
    if not user.has_perm("documents.view_document"):
        return set()
    return set(permitted_document_ids(user, perm="view_document")) & set(document_ids)


def _permission_info(
    user: User,
    document: Document,
    writable_ids: set[int],
) -> dict[str, Any]:
    if not user.is_active or not user.is_authenticated:
        return {"can_change": False, "reason": PERM_REASON_INACTIVE}
    if user.is_superuser:
        return {"can_change": True, "reason": PERM_REASON_SUPERUSER}
    if not user.has_perm("documents.change_document"):
        return {
            "can_change": False,
            "reason": PERM_REASON_MISSING_GLOBAL_CHANGE,
        }
    if document.pk not in writable_ids:
        return {
            "can_change": False,
            "reason": PERM_REASON_OBJECT_DENIED,
        }
    if document.owner_id == user.pk:
        reason = PERM_REASON_OWNER
    elif document.owner_id is None:
        reason = PERM_REASON_UNOWNED
    else:
        reason = PERM_REASON_OBJECT_PERMISSION
    return {"can_change": True, "reason": reason}


def _expanded_tag_changes(
    changes: dict[str, Any],
) -> tuple[frozenset[int], frozenset[int]]:
    """Resolve raw add/remove tag ids with the same hierarchy rules as the
    legacy ``modify_tags`` operation (add implies ancestors, remove implies
    descendants).
    """
    tag_changes = changes.get("tags") or {"add": [], "remove": []}
    hierarchy = Tag.get_hierarchy()
    add_expanded = frozenset(
        hierarchy.with_ancestors(tag_changes.get("add", [])),
    )
    remove_expanded = frozenset(
        hierarchy.with_descendants(tag_changes.get("remove", [])),
    )
    return add_expanded, remove_expanded


def _build_taxonomy_maps(
    documents: Sequence[Document],
    tag_ids_by_doc: Mapping[int, Sequence[int]],
    changes: dict[str, Any],
    add_expanded: frozenset[int],
    remove_expanded: frozenset[int],
) -> TaxonomyMaps:
    type_ids = {
        doc.document_type_id for doc in documents if doc.document_type_id is not None
    }
    corr_ids = {
        doc.correspondent_id for doc in documents if doc.correspondent_id is not None
    }
    path_ids = {
        doc.storage_path_id for doc in documents if doc.storage_path_id is not None
    }
    if (value := changes.get("document_type")) is not None:
        type_ids.add(value)
    if (value := changes.get("correspondent")) is not None:
        corr_ids.add(value)
    if (value := changes.get("storage_path")) is not None:
        path_ids.add(value)

    tag_ids: set[int] = set(add_expanded) | set(remove_expanded)
    for ids in tag_ids_by_doc.values():
        tag_ids.update(ids)

    return TaxonomyMaps(
        document_types=dict(
            DocumentType.objects.filter(pk__in=type_ids).values_list("pk", "name"),
        ),
        correspondents=dict(
            Correspondent.objects.filter(pk__in=corr_ids).values_list("pk", "name"),
        ),
        storage_paths=dict(
            StoragePath.objects.filter(pk__in=path_ids).values_list("pk", "name"),
        ),
        tags=dict(Tag.objects.filter(pk__in=tag_ids).values_list("pk", "name")),
    )


def _taxonomy_ref(taxonomy_id: int | None, names: dict[int, str]) -> TaxonomyRef:
    if taxonomy_id is None:
        return TaxonomyRef(id=None, name=None)
    return TaxonomyRef(id=taxonomy_id, name=names.get(taxonomy_id))


def _tag_refs(tag_ids: Sequence[int], names: dict[int, str]) -> tuple[TaxonomyRef, ...]:
    return tuple(
        TaxonomyRef(id=tag_id, name=names.get(tag_id)) for tag_id in sorted(tag_ids)
    )


def _build_plan(
    *,
    user: User,
    document: Document,
    current_tag_ids: Sequence[int],
    changes: dict[str, Any],
    maps: TaxonomyMaps,
    add_expanded: frozenset[int],
    remove_expanded: frozenset[int],
    writable_ids: set[int],
) -> DocumentPlan:
    current_type_id = document.document_type_id
    current_corr_id = document.correspondent_id
    current_path_id = document.storage_path_id

    proposed_type_id = changes.get("document_type", current_type_id)
    proposed_corr_id = changes.get("correspondent", current_corr_id)
    proposed_path_id = changes.get("storage_path", current_path_id)

    current_tag_set = set(current_tag_ids)
    proposed_tag_set = (current_tag_set - remove_expanded) | add_expanded
    proposed_tag_ids = tuple(sorted(proposed_tag_set))

    current_snapshot = DocumentSnapshot(
        document_type=_taxonomy_ref(current_type_id, maps.document_types),
        correspondent=_taxonomy_ref(current_corr_id, maps.correspondents),
        storage_path=_taxonomy_ref(current_path_id, maps.storage_paths),
        tags=_tag_refs(current_tag_ids, maps.tags),
    )
    proposed_snapshot = DocumentSnapshot(
        document_type=_taxonomy_ref(proposed_type_id, maps.document_types),
        correspondent=_taxonomy_ref(proposed_corr_id, maps.correspondents),
        storage_path=_taxonomy_ref(proposed_path_id, maps.storage_paths),
        tags=_tag_refs(proposed_tag_ids, maps.tags),
    )

    version = _token_for_state(
        document,
        current_tag_ids,
        document_type_id=current_type_id,
        correspondent_id=current_corr_id,
        storage_path_id=current_path_id,
    )
    new_version = _token_for_state(
        document,
        proposed_tag_ids,
        document_type_id=proposed_type_id,
        correspondent_id=proposed_corr_id,
        storage_path_id=proposed_path_id,
    )

    return DocumentPlan(
        document=document,
        current=current_snapshot,
        proposed=proposed_snapshot,
        version=version,
        new_version=new_version,
        permission=_permission_info(user, document, writable_ids),
        type_changed=proposed_type_id != current_type_id,
        correspondent_changed=proposed_corr_id != current_corr_id,
        storage_path_changed=proposed_path_id != current_path_id,
        tags_changed=set(current_tag_ids) != set(proposed_tag_ids),
        add_expanded=add_expanded,
        remove_expanded=remove_expanded,
    )


def snapshot_to_dict(snapshot: DocumentSnapshot) -> dict[str, Any]:
    return {
        "document_type": {
            "id": snapshot.document_type.id,
            "name": snapshot.document_type.name,
        },
        "correspondent": {
            "id": snapshot.correspondent.id,
            "name": snapshot.correspondent.name,
        },
        "storage_path": {
            "id": snapshot.storage_path.id,
            "name": snapshot.storage_path.name,
        },
        "tags": [{"id": tag.id, "name": tag.name} for tag in snapshot.tags],
    }


def plan_to_preview_dict(plan: DocumentPlan) -> dict[str, Any]:
    return {
        "id": plan.document.pk,
        "title": plan.document.title,
        "version": plan.version,
        "current": snapshot_to_dict(plan.current),
        "proposed": snapshot_to_dict(plan.proposed),
        "permission": plan.permission,
        "changed": plan.changed,
    }


def plan_to_confirm_dict(plan: DocumentPlan) -> dict[str, Any]:
    return {
        "id": plan.document.pk,
        "changed": plan.changed,
        "version": plan.new_version,
        "current": snapshot_to_dict(plan.proposed),
        "permission": plan.permission,
    }


def _load_documents(document_ids: Sequence[int]) -> dict[int, Document]:
    queryset = Document.objects.select_related(
        "document_type",
        "correspondent",
        "storage_path",
    )
    return {doc.pk: doc for doc in queryset.filter(pk__in=list(document_ids))}


def _load_locked_documents(document_ids: Sequence[int]) -> dict[int, Document]:
    # Stable lock ordering so concurrent confirms on overlapping sets cannot
    # deadlock (same convention as merge_as_versions).
    queryset = (
        Document.objects.select_related(
            "document_type",
            "correspondent",
            "storage_path",
        )
        .select_for_update()
        .order_by("id")
    )
    return {doc.pk: doc for doc in queryset.filter(pk__in=list(document_ids))}


def preview_bulk_metadata(
    *,
    user: User,
    document_ids: list[int],
    changes: dict[str, Any],
) -> dict[str, Any]:
    """Build the per-document old/new/permission preview without writing."""
    documents_by_id = _load_documents(document_ids)
    missing = [doc_id for doc_id in document_ids if doc_id not in documents_by_id]
    if missing:
        raise BulkMetadataError(
            f"Some documents do not exist: {', '.join(str(doc_id) for doc_id in missing)}",
        )

    viewable_ids = _viewable_document_ids(user, document_ids)
    inaccessible = [doc_id for doc_id in document_ids if doc_id not in viewable_ids]
    if inaccessible:
        raise BulkMetadataAccessDenied(
            [
                BulkMetadataBlocker(
                    document_id=doc_id,
                    code=BLOCKER_PERMISSION_DENIED,
                    message=f"User cannot view document {doc_id}",
                )
                for doc_id in inaccessible
            ],
        )

    tag_ids_by_doc = _current_tag_ids(document_ids)
    add_expanded, remove_expanded = _expanded_tag_changes(changes)
    documents = [documents_by_id[doc_id] for doc_id in document_ids]
    maps = _build_taxonomy_maps(
        documents,
        tag_ids_by_doc,
        changes,
        add_expanded,
        remove_expanded,
    )
    writable_ids = _writable_document_ids(user)

    plans = [
        _build_plan(
            user=user,
            document=documents_by_id[doc_id],
            current_tag_ids=tag_ids_by_doc[doc_id],
            changes=changes,
            maps=maps,
            add_expanded=add_expanded,
            remove_expanded=remove_expanded,
            writable_ids=writable_ids,
        )
        for doc_id in document_ids
    ]

    return {
        "documents": [plan_to_preview_dict(plan) for plan in plans],
        "changes": changes,
        "summary": {
            "document_count": len(plans),
            "changed_count": sum(plan.changed for plan in plans),
            "writable_count": sum(plan.permission["can_change"] for plan in plans),
        },
    }


def _apply_tag_transition(
    document_id: int,
    add_expanded: frozenset[int],
    remove_expanded: frozenset[int],
) -> None:
    through = Document.tags.through
    if remove_expanded:
        through.objects.filter(
            document_id=document_id,
            tag_id__in=remove_expanded,
        ).delete()

    if add_expanded:
        existing_pairs = set(
            through.objects.filter(
                document_id=document_id,
                tag_id__in=add_expanded,
            ).values_list("tag_id", flat=True),
        )
        rows = [
            through(document_id=document_id, tag_id=tag_id)
            for tag_id in add_expanded
            if tag_id not in existing_pairs
        ]
        if rows:
            through.objects.bulk_create(rows, ignore_conflicts=True)


def _write_audit_entry(plan: DocumentPlan, user: User) -> None:
    if not settings.AUDIT_LOG_ENABLED or not plan.changed:
        return
    changes: dict[str, list[Any]] = {}
    if plan.type_changed:
        changes["document_type"] = [
            plan.current.document_type.id,
            plan.proposed.document_type.id,
        ]
    if plan.correspondent_changed:
        changes["correspondent"] = [
            plan.current.correspondent.id,
            plan.proposed.correspondent.id,
        ]
    if plan.storage_path_changed:
        changes["storage_path"] = [
            plan.current.storage_path.id,
            plan.proposed.storage_path.id,
        ]
    if plan.tags_changed:
        changes["tags"] = [
            [tag.id for tag in plan.current.tags],
            [tag.id for tag in plan.proposed.tags],
        ]

    LogEntry.objects.log_create(
        instance=plan.document,
        changes=changes,
        action=LogEntry.Action.UPDATE,
        actor=user,
        additional_data={"reason": "Bulk metadata preview and confirm"},
    )


def _apply_plans(plans: list[DocumentPlan], user: User) -> list[int]:
    actor_context = set_actor(user) if settings.AUDIT_LOG_ENABLED else nullcontext()
    changed_ids: list[int] = []
    with actor_context:
        for plan in plans:
            document = plan.document
            field_updates: dict[str, int | None] = {}
            if plan.type_changed:
                field_updates["document_type"] = plan.proposed.document_type.id
            if plan.correspondent_changed:
                field_updates["correspondent"] = plan.proposed.correspondent.id
            if plan.storage_path_changed:
                field_updates["storage_path"] = plan.proposed.storage_path.id

            if field_updates:
                # QuerySet.update() does not fire model signals or bump
                # auto_now fields, matching the legacy bulk metadata path;
                # audit entries are written explicitly below.
                Document.objects.filter(pk=document.pk).update(**field_updates)
                for field_name, value in field_updates.items():
                    setattr(document, f"{field_name}_id", value)

            if plan.tags_changed:
                _apply_tag_transition(
                    document.pk,
                    plan.add_expanded,
                    plan.remove_expanded,
                )

            _write_audit_entry(plan, user)
            if plan.changed:
                changed_ids.append(document.pk)
    return changed_ids


def confirm_bulk_metadata(
    *,
    user: User,
    document_ids: list[int],
    changes: dict[str, Any],
    expected_versions: dict[str, str],
) -> dict[str, Any]:
    """Re-validate the preview snapshot and atomically commit the change.

    Raises :class:`BulkMetadataRejected` with every discovered blocker; the
    surrounding transaction is rolled back and no document is modified.
    """
    blockers: list[BulkMetadataBlocker] = []

    with transaction.atomic():
        documents_by_id = _load_locked_documents(document_ids)
        tag_ids_by_doc = _current_tag_ids(document_ids)
        writable_ids = _writable_document_ids(user)

        # --- Re-validate the document set ---------------------------------
        for document_id in document_ids:
            if document_id not in documents_by_id:
                blockers.append(
                    BulkMetadataBlocker(
                        document_id=document_id,
                        code=BLOCKER_NOT_FOUND,
                        message=f"Document {document_id} no longer exists",
                    ),
                )

        expected_keys = set(expected_versions)
        requested_keys = {str(document_id) for document_id in document_ids}
        if expected_keys != requested_keys:
            blockers.append(
                BulkMetadataBlocker(
                    document_id=None,
                    code=BLOCKER_SET_MISMATCH,
                    message=(
                        "The confirm version set does not match the preview "
                        f"document set (missing: {sorted(requested_keys - expected_keys)}, "
                        f"unexpected: {sorted(expected_keys - requested_keys)})"
                    ),
                ),
            )

        # --- Re-validate per-document versions -----------------------------
        for document_id in document_ids:
            document = documents_by_id.get(document_id)
            if document is None:
                continue
            token = expected_versions.get(str(document_id), "")
            parsed = parse_version_token(token) if token else None
            current_fingerprint = _fingerprint(
                document_id=document.pk,
                modified_iso=(
                    document.modified.isoformat() if document.modified else ""
                ),
                document_type_id=document.document_type_id,
                correspondent_id=document.correspondent_id,
                storage_path_id=document.storage_path_id,
                tag_ids=tag_ids_by_doc[document_id],
            )
            if (
                parsed is None
                or parsed[0] != document_id
                or not hmac.compare_digest(parsed[1], current_fingerprint)
            ):
                blockers.append(
                    BulkMetadataBlocker(
                        document_id=document_id,
                        code=BLOCKER_VERSION_CHANGED,
                        message=(
                            f"Document {document_id} changed after the preview; "
                            "review the new values and preview again"
                        ),
                    ),
                )

        # --- Re-validate write permissions for every document --------------
        for document_id in document_ids:
            if document_id in documents_by_id and document_id not in writable_ids:
                blockers.append(
                    BulkMetadataBlocker(
                        document_id=document_id,
                        code=BLOCKER_PERMISSION_DENIED,
                        message=f"Current user may no longer edit document {document_id}",
                    ),
                )

        if blockers:
            # Raising inside the atomic block rolls back any partial work;
            # no writes have been performed at this point anyway.
            raise BulkMetadataRejected(blockers)

        add_expanded, remove_expanded = _expanded_tag_changes(changes)
        documents = [documents_by_id[doc_id] for doc_id in document_ids]
        maps = _build_taxonomy_maps(
            documents,
            tag_ids_by_doc,
            changes,
            add_expanded,
            remove_expanded,
        )
        plans = [
            _build_plan(
                user=user,
                document=documents_by_id[doc_id],
                current_tag_ids=tag_ids_by_doc[doc_id],
                changes=changes,
                maps=maps,
                add_expanded=add_expanded,
                remove_expanded=remove_expanded,
                writable_ids=writable_ids,
            )
            for doc_id in document_ids
        ]

        changed_ids = _apply_plans(plans, user)
        response_documents = [plan_to_confirm_dict(plan) for plan in plans]

    # The transaction has committed. Follow-up indexing/signals run through
    # the same bulk-update path as the legacy metadata operations.
    task_id: str | None = None
    if changed_ids:
        async_result = bulk_update_documents.apply_async(
            kwargs={"document_ids": changed_ids},
            headers={"trigger_source": PaperlessTask.TriggerSource.WEB_UI},
        )
        task_id = getattr(async_result, "id", None)

    logger.info(
        "Atomically applied bulk metadata change to %s/%s documents (user %s)",
        len(changed_ids),
        len(document_ids),
        user.pk,
    )

    return {
        "result": "OK",
        "committed": True,
        "documents": response_documents,
        "updated_document_ids": changed_ids,
        "task_id": task_id,
    }
