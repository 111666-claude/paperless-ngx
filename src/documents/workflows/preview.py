"""
Read-only impact preview for a single workflow.

The preview answers an operational question -- "if this workflow ran against
these documents right now, what would happen?" -- without triggering
consumption, OCR, parsing, Celery tasks, emails, webhooks or any database
write.  It reuses the same trigger matching and mutation logic as the real
runner (``documents.signals.handlers.run_workflows`` and
``documents.workflows.mutations``) but applies metadata mutations to an
in-memory :class:`~documents.data_models.DocumentMetadataOverrides` copy that
is never saved.

Every preview is bound to the exact workflow rules it was computed from by a
:func:`workflow_fingerprint`.  A confirmation token wraps that fingerprint
(plus the document set and trigger type) in an HMAC signed by
``settings.SECRET_KEY``.  When the workflow's triggers or actions change, the
fingerprint changes and every previously issued token fails validation, so a
stale preview can never be mistaken for a fresh one.  Tokens carry no state
of their own and nothing is persisted, which keeps the preview strictly
read-only.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import json
import logging
from typing import TYPE_CHECKING

from django.conf import settings
from django.utils import timezone

from documents.data_models import DocumentMetadataOverrides
from documents.matching import existing_document_matches_workflow
from documents.models import Document
from documents.models import Workflow
from documents.models import WorkflowAction
from documents.models import WorkflowTrigger
from documents.permissions import permitted_object_ids
from documents.workflows.mutations import apply_assignment_to_overrides
from documents.workflows.mutations import apply_removal_to_overrides
from documents.workflows.utils import get_workflows_for_trigger

if TYPE_CHECKING:
    from collections.abc import Iterable

    from django.contrib.auth.models import User

logger = logging.getLogger("paperless.workflows.preview")

# Trigger types that operate on documents that already exist in the database.
# Consumption previews are not supported: there is no stored document to
# restrict to and the consumption-only actions (remote OCR, file deletion)
# cannot be evaluated without a staged file.
EXISTING_DOCUMENT_TRIGGER_TYPES = frozenset(
    [
        WorkflowTrigger.WorkflowTriggerType.DOCUMENT_ADDED,
        WorkflowTrigger.WorkflowTriggerType.DOCUMENT_UPDATED,
        WorkflowTrigger.WorkflowTriggerType.SCHEDULED,
        WorkflowTrigger.WorkflowTriggerType.MANUAL,
    ],
)

# Actions whose effects are pure metadata changes that can be simulated on an
# in-memory overrides object.
_SIMULATED_ACTION_TYPES = frozenset(
    [
        WorkflowAction.WorkflowActionType.ASSIGNMENT,
        WorkflowAction.WorkflowActionType.REMOVAL,
    ],
)

# Human-readable descriptions for actions that have side effects the preview
# must not execute. Keyed by the integer action type (``action.type`` is
# inferred as a plain int by the type checker).
_SIDE_EFFECT_ACTION_LABELS: dict[int, str] = {
    int(WorkflowAction.WorkflowActionType.EMAIL): "Send notification email",
    int(WorkflowAction.WorkflowActionType.WEBHOOK): "Send webhook request",
    int(WorkflowAction.WorkflowActionType.PASSWORD_REMOVAL): (
        "Attempt PDF password removal"
    ),
    int(WorkflowAction.WorkflowActionType.MOVE_TO_TRASH): "Move document to trash",
    int(WorkflowAction.WorkflowActionType.REMOTE_OCR): (
        "Queue remote OCR (existing-document triggers ignore this action)"
    ),
    int(WorkflowAction.WorkflowActionType.APPLY_AI_SUGGESTIONS): (
        "Queue AI suggestion processing"
    ),
}

_METADATA_FIELDS = (
    "title",
    "correspondent_id",
    "document_type_id",
    "storage_path_id",
    "owner_id",
    "tag_ids",
    "view_users",
    "view_groups",
    "change_users",
    "change_groups",
    "custom_fields",
)


class PreviewTokenError(Exception):
    """Raised when a confirmation token cannot be validated."""


def _json_default(obj):
    if isinstance(obj, set):
        return sorted(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return str(obj)


def _canonical_json(value) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_default,
    )


def _trigger_fingerprint_data(trigger: WorkflowTrigger) -> dict:
    """
    Serialize every rule-bearing field of a trigger.  M2M relations are read
    directly; the trigger querysets are prefetched by the view.
    """
    return {
        "id": trigger.pk,
        "type": trigger.type,
        "sources": sorted(str(s) for s in trigger.sources),
        "filter_path": trigger.filter_path,
        "filter_filename": trigger.filter_filename,
        # The cross-app FK's generated id is not visible to the type checker.
        "filter_mailrule_id": getattr(trigger, "filter_mailrule_id", None),
        "match": trigger.match,
        "matching_algorithm": trigger.matching_algorithm,
        "is_insensitive": trigger.is_insensitive,
        "filter_has_tags": sorted(
            trigger.filter_has_tags.values_list("pk", flat=True),
        ),
        "filter_has_all_tags": sorted(
            trigger.filter_has_all_tags.values_list("pk", flat=True),
        ),
        "filter_has_not_tags": sorted(
            trigger.filter_has_not_tags.values_list("pk", flat=True),
        ),
        "filter_has_document_type_id": trigger.filter_has_document_type_id,
        "filter_has_any_document_types": sorted(
            trigger.filter_has_any_document_types.values_list("pk", flat=True),
        ),
        "filter_has_not_document_types": sorted(
            trigger.filter_has_not_document_types.values_list("pk", flat=True),
        ),
        "filter_has_correspondent_id": trigger.filter_has_correspondent_id,
        "filter_has_any_correspondents": sorted(
            trigger.filter_has_any_correspondents.values_list("pk", flat=True),
        ),
        "filter_has_not_correspondents": sorted(
            trigger.filter_has_not_correspondents.values_list("pk", flat=True),
        ),
        "filter_has_storage_path_id": trigger.filter_has_storage_path_id,
        "filter_has_any_storage_paths": sorted(
            trigger.filter_has_any_storage_paths.values_list("pk", flat=True),
        ),
        "filter_has_not_storage_paths": sorted(
            trigger.filter_has_not_storage_paths.values_list("pk", flat=True),
        ),
        "filter_custom_field_query": trigger.filter_custom_field_query,
        "schedule_offset_days": trigger.schedule_offset_days,
        "schedule_date_field": trigger.schedule_date_field,
        "schedule_date_custom_field_id": trigger.schedule_date_custom_field_id,
        "schedule_is_recurring": trigger.schedule_is_recurring,
        "schedule_recurring_interval_days": trigger.schedule_recurring_interval_days,
    }


def _action_fingerprint_data(action: WorkflowAction) -> dict:
    """
    Serialize every effect-bearing field of an action.  Ordering is included
    because the runner applies actions in ``(order, pk)`` sequence.
    """
    return {
        "id": action.pk,
        "type": action.type,
        "order": action.order,
        "assign_title": action.assign_title,
        "assign_tags": sorted(action.assign_tags.values_list("pk", flat=True)),
        "assign_document_type_id": action.assign_document_type_id,
        "assign_correspondent_id": action.assign_correspondent_id,
        "assign_storage_path_id": action.assign_storage_path_id,
        "assign_owner_id": action.assign_owner_id,
        "assign_view_users": sorted(
            action.assign_view_users.values_list("pk", flat=True),
        ),
        "assign_view_groups": sorted(
            action.assign_view_groups.values_list("pk", flat=True),
        ),
        "assign_change_users": sorted(
            action.assign_change_users.values_list("pk", flat=True),
        ),
        "assign_change_groups": sorted(
            action.assign_change_groups.values_list("pk", flat=True),
        ),
        "assign_custom_fields": sorted(
            action.assign_custom_fields.values_list("pk", flat=True),
        ),
        "assign_custom_fields_values": action.assign_custom_fields_values,
        "remove_tags": sorted(action.remove_tags.values_list("pk", flat=True)),
        "remove_all_tags": action.remove_all_tags,
        "remove_document_types": sorted(
            action.remove_document_types.values_list("pk", flat=True),
        ),
        "remove_all_document_types": action.remove_all_document_types,
        "remove_correspondents": sorted(
            action.remove_correspondents.values_list("pk", flat=True),
        ),
        "remove_all_correspondents": action.remove_all_correspondents,
        "remove_storage_paths": sorted(
            action.remove_storage_paths.values_list("pk", flat=True),
        ),
        "remove_all_storage_paths": action.remove_all_storage_paths,
        "remove_owners": sorted(action.remove_owners.values_list("pk", flat=True)),
        "remove_all_owners": action.remove_all_owners,
        "remove_view_users": sorted(
            action.remove_view_users.values_list("pk", flat=True),
        ),
        "remove_view_groups": sorted(
            action.remove_view_groups.values_list("pk", flat=True),
        ),
        "remove_change_users": sorted(
            action.remove_change_users.values_list("pk", flat=True),
        ),
        "remove_change_groups": sorted(
            action.remove_change_groups.values_list("pk", flat=True),
        ),
        "remove_all_permissions": action.remove_all_permissions,
        "remove_custom_fields": sorted(
            action.remove_custom_fields.values_list("pk", flat=True),
        ),
        "remove_all_custom_fields": action.remove_all_custom_fields,
        "email_id": action.email_id,
        "webhook_id": action.webhook_id,
        "passwords": action.passwords,
        "ai_suggestion_fields": action.ai_suggestion_fields,
        "ai_create_missing": action.ai_create_missing,
        "ai_overwrite_existing": action.ai_overwrite_existing,
    }


def workflow_fingerprint(workflow: Workflow) -> str:
    """
    Return a stable SHA-256 fingerprint of the workflow's current rules:
    enabled flag, priority/order, triggers (all filter fields) and actions
    (all effect fields, in execution order).  Any rule change -- including a
    reordering -- changes the fingerprint.
    """
    data = {
        "name": workflow.name,
        "order": workflow.order,
        "enabled": workflow.enabled,
        "triggers": [
            _trigger_fingerprint_data(trigger)
            for trigger in sorted(workflow.triggers.all(), key=lambda t: t.pk)
        ],
        "actions": [
            _action_fingerprint_data(action)
            for action in workflow.actions.order_by("order", "pk")
        ],
    }
    payload = _canonical_json(data)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def issue_confirmation_token(
    workflow: Workflow,
    document_ids: Iterable[int],
    trigger_type: WorkflowTrigger.WorkflowTriggerType,
) -> str:
    """
    Mint a confirmation token binding a preview to the exact workflow rules
    (via their fingerprint), the document set and the trigger type.

    The token is stateless: a fixed-length HMAC signature followed by the
    base64-encoded JSON payload, the whole thing wrapped once more in base64.
    A delimiter-free layout keeps decoding unambiguous even if the payload
    happens to contain punctuation.  Nothing is written to the database.
    """
    body = {
        "workflow_id": workflow.pk,
        "fingerprint": workflow_fingerprint(workflow),
        "document_ids": sorted(int(pk) for pk in document_ids),
        "trigger_type": int(trigger_type),
        "issued_at": timezone.now().isoformat(),
    }
    payload = json.dumps(body, separators=(",", ":")).encode("utf-8")
    signature = hmac.new(
        settings.SECRET_KEY.encode("utf-8"),
        payload,
        hashlib.sha256,
    ).digest()
    encoded_payload = base64.urlsafe_b64encode(payload)
    return base64.urlsafe_b64encode(signature + encoded_payload).decode("ascii")


def validate_confirmation_token(
    token: str,
    workflow: Workflow,
    document_ids: Iterable[int],
    trigger_type: WorkflowTrigger.WorkflowTriggerType,
) -> dict:
    """
    Validate a confirmation token against the workflow's current rules.

    Returns the decoded token body on success.  Raises :class:`PreviewTokenError`
    when the token is malformed, the signature does not verify, it was minted
    for another workflow or document set/trigger type, or -- critically -- the
    workflow's rules have changed since the token was issued.
    """
    signature_length = hashlib.sha256().digest_size
    try:
        raw = base64.urlsafe_b64decode(token.encode("ascii"))
        if len(raw) <= signature_length:
            raise ValueError("token too short")
        signature = raw[:signature_length]
        payload = base64.urlsafe_b64decode(raw[signature_length:])
    except (ValueError, TypeError) as exc:
        raise PreviewTokenError("Malformed confirmation token") from exc

    expected_signature = hmac.new(
        settings.SECRET_KEY.encode("utf-8"),
        payload,
        hashlib.sha256,
    ).digest()
    if not hmac.compare_digest(signature, expected_signature):
        raise PreviewTokenError("Confirmation token signature is invalid")

    try:
        body = json.loads(payload.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise PreviewTokenError("Malformed confirmation token") from exc

    if body.get("workflow_id") != workflow.pk:
        raise PreviewTokenError(
            "Confirmation token was issued for a different workflow",
        )
    if body.get("trigger_type") != int(trigger_type):
        raise PreviewTokenError(
            "Confirmation token was issued for a different trigger type",
        )
    expected_ids = sorted(int(pk) for pk in body.get("document_ids", []))
    actual_ids = sorted(int(pk) for pk in document_ids)
    if expected_ids != actual_ids:
        raise PreviewTokenError(
            "Confirmation token was issued for a different document set",
        )
    current_fingerprint = workflow_fingerprint(workflow)
    if not hmac.compare_digest(
        str(body.get("fingerprint", "")),
        current_fingerprint,
    ):
        raise PreviewTokenError(
            "Workflow rules have changed since the preview was generated",
        )
    return body


def _metadata_diff(
    before: DocumentMetadataOverrides,
    after: DocumentMetadataOverrides,
) -> dict:
    """
    Compare two metadata snapshots and return only the fields that differ.
    Values are JSON-safe (lists are sorted where order carries no meaning).
    """
    changes: dict = {}
    for field in _METADATA_FIELDS:
        old_value = getattr(before, field)
        new_value = getattr(after, field)
        if field in {
            "tag_ids",
            "view_users",
            "view_groups",
            "change_users",
            "change_groups",
        }:
            old_value = sorted(old_value) if old_value else []
            new_value = sorted(new_value) if new_value else []
        elif field == "custom_fields":
            old_value = {str(k): v for k, v in (old_value or {}).items()}
            new_value = {str(k): v for k, v in (new_value or {}).items()}
            if old_value == new_value:
                continue
        if old_value != new_value:
            changes[field] = {"before": old_value, "after": new_value}
    return changes


def _trigger_evaluation(
    document: Document,
    workflow: Workflow,
    trigger_type: WorkflowTrigger.WorkflowTriggerType,
) -> dict:
    """
    Evaluate every trigger of the requested type on the document and report
    per-trigger outcomes plus the combined result, mirroring the OR semantics
    of ``matching.document_matches_workflow`` (the first matching trigger
    wins).
    """
    triggers = list(
        workflow.triggers.filter(type=trigger_type).prefetch_related(
            "filter_has_tags",
            "filter_has_all_tags",
            "filter_has_not_tags",
            "filter_has_any_document_types",
            "filter_has_not_document_types",
            "filter_has_any_correspondents",
            "filter_has_not_correspondents",
            "filter_has_any_storage_paths",
            "filter_has_not_storage_paths",
        ),
    )
    trigger_results: list[dict[str, object]] = []
    matched = False
    for trigger in triggers:
        trigger_matched, reason = existing_document_matches_workflow(document, trigger)
        if trigger_matched and not matched:
            matched = True
        trigger_results.append(
            {
                "trigger_id": trigger.pk,
                "matched": trigger_matched,
                "reason": reason
                or f"Document satisfies all filters of trigger {trigger.pk}",
            },
        )
    if not triggers:
        trigger_results.append(
            {
                "trigger_id": None,
                "matched": False,
                "reason": (
                    f"Workflow has no trigger of type {int(trigger_type)}, "
                    "the runner would skip it"
                ),
            },
        )
    return {
        "matched": matched,
        "triggers": trigger_results,
    }


def _project_title(document: Document, title_template: str) -> str | None:
    """
    Render an assign_title template the same way the runner does for existing
    documents (see ``mutations.apply_assignment_to_document``).  Returns None
    if rendering fails or produces an empty title, in which case the title is
    left unchanged.
    """
    from documents.models import CustomFieldInstance
    from documents.templating.workflows import parse_w_workflow_placeholders

    try:
        title = parse_w_workflow_placeholders(
            title_template,
            document.correspondent.name if document.correspondent else "",
            document.document_type.name if document.document_type else "",
            document.owner.username if document.owner else "",
            timezone.localtime(document.added),
            document.original_filename or "",
            document.filename or "",
            document.created,
            "",  # do not pass the current title, avoids recursion
            "",  # no document URLs in titles
            document.pk,
            custom_fields=CustomFieldInstance.global_objects.filter(
                document=document,
            ).select_related("field"),
        )
    except Exception:
        logger.exception(
            "Preview could not render title template %r for document %s",
            title_template,
            document.pk,
        )
        return None
    return title[:128] if title else None


def _simulate_document(
    document: Document,
    workflow: Workflow,
    trigger_type: WorkflowTrigger.WorkflowTriggerType,
) -> dict | None:
    """
    Simulate the workflow on one document.  Returns the preview entry, or
    None when the document does not match.  Metadata mutations run against a
    disposable overrides copy; no document instance is ever saved.
    """
    evaluation = _trigger_evaluation(document, workflow, trigger_type)
    if not evaluation["matched"]:
        return None

    before = DocumentMetadataOverrides.from_document(document)
    # A deep copy keeps the "before" snapshot pristine while the same
    # assignment/removal helpers the runner uses mutate the "after" copy.
    after = copy.deepcopy(before)

    side_effect_actions: list[dict] = []
    # Track the title as it evolves across actions, so a later action whose
    # template fails to render leaves the previous action's title in place,
    # matching apply_assignment_to_document's keep-on-failure behavior.
    running_title = before.title
    for action in workflow.actions.order_by("order", "pk"):
        if action.type in _SIMULATED_ACTION_TYPES:
            if action.type == WorkflowAction.WorkflowActionType.ASSIGNMENT:
                apply_assignment_to_overrides(action, after)
                if action.assign_title:
                    projected = _project_title(document, action.assign_title)
                    if projected is not None:
                        running_title = projected
                    # apply_assignment_to_overrides stored the raw template;
                    # always overwrite it with the resolved (or retained) title.
                    after.title = running_title
            else:
                apply_removal_to_overrides(action, after)
        else:
            side_effect_actions.append(
                {
                    "action_id": action.pk,
                    "type": int(action.type),
                    "description": _SIDE_EFFECT_ACTION_LABELS.get(
                        action.type,
                        f"Action type {int(action.type)} has side effects",
                    ),
                },
            )

    return {
        "document_id": document.pk,
        "match_reasons": evaluation["triggers"],
        "metadata_changes": _metadata_diff(before, after),
        "side_effect_actions": side_effect_actions,
    }


def preview_workflow(
    workflow: Workflow,
    document_ids: Iterable[int],
    trigger_type: WorkflowTrigger.WorkflowTriggerType,
    user: User,
) -> dict:
    """
    Build a read-only impact preview of ``workflow`` against ``document_ids``
    for ``trigger_type``, as seen by ``user``.

    Only documents the user has ``view_document`` permission for are included;
    requested ids that are missing, soft-deleted, version documents or
    inaccessible are reported separately rather than silently dropped.  The
    function performs read-only queries only.

    Raises ``ValueError`` for trigger types that cannot be previewed against
    stored documents (currently consumption).
    """
    trigger_type = WorkflowTrigger.WorkflowTriggerType(int(trigger_type))
    if trigger_type not in EXISTING_DOCUMENT_TRIGGER_TYPES:
        raise ValueError(
            f"Trigger type {int(trigger_type)} cannot be previewed against "
            "stored documents; only existing-document triggers are supported",
        )

    requested_ids = sorted({int(pk) for pk in document_ids})

    # Re-fetch with exactly the prefetches and has_* annotations the runner's
    # mutation helpers rely on, so the preview executes the same code paths
    # without touching how callers loaded the workflow instance.
    annotated_workflow = get_workflows_for_trigger(
        trigger_type,
        workflow,
    ).first()
    if annotated_workflow is None:
        raise Workflow.DoesNotExist(
            f"Workflow {workflow.pk} disappeared while building the preview",
        )

    permitted_ids = set(
        permitted_object_ids(user, Document, "view_document"),
    )
    # Version documents are skipped by the runner itself; mirror that.
    accessible_documents = (
        Document.objects.filter(pk__in=requested_ids, root_document__isnull=True)
        .select_related(
            "correspondent",
            "document_type",
            "storage_path",
            "owner",
        )
        .prefetch_related("tags", "custom_fields", "custom_fields__field")
    )

    documents: list[Document] = []
    excluded: list[dict] = []
    for document in accessible_documents:
        if document.pk not in permitted_ids:
            excluded.append(
                {"document_id": document.pk, "reason": "No view permission"},
            )
            continue
        documents.append(document)

    found_ids = {document.pk for document in accessible_documents}
    for missing_id in requested_ids:
        if missing_id not in found_ids:
            excluded.append(
                {
                    "document_id": missing_id,
                    "reason": "Document does not exist, is deleted or is a version document",
                },
            )

    matched_documents = []
    for document in documents:
        entry = _simulate_document(document, annotated_workflow, trigger_type)
        if entry is not None:
            matched_documents.append(entry)

    fingerprint = workflow_fingerprint(annotated_workflow)
    return {
        "workflow_id": workflow.pk,
        "workflow_name": workflow.name,
        "trigger_type": int(trigger_type),
        "fingerprint": fingerprint,
        "confirmation_token": issue_confirmation_token(
            annotated_workflow,
            requested_ids,
            trigger_type,
        ),
        "requested_document_ids": requested_ids,
        "matched_document_ids": [entry["document_id"] for entry in matched_documents],
        "documents": matched_documents,
        "excluded_documents": excluded,
    }


def assert_read_only_sql(queries: Iterable) -> None:
    """
    Fail if any captured query wrote data.  Used by tests to prove the preview
    path issues SELECTs only.
    """
    write_prefixes = (
        "INSERT",
        "UPDATE",
        "DELETE",
        "CREATE",
        "ALTER",
        "DROP",
        "REPLACE",
        "MERGE",
        "GRANT",
        "TRUNCATE",
    )
    writers = [
        query["sql"]
        for query in queries
        if query["sql"].lstrip().upper().startswith(write_prefixes)
    ]
    if writers:
        raise AssertionError(f"Preview issued write queries: {writers}")
