"""
Type-level custom-field constraints.

Administrators can configure, per :class:`~documents.models.DocumentType`,
combinations of :class:`~documents.models.CustomField` values that every
document of that type must carry. The rule set is versioned so the
preview -> publish flow can use an optimistic version condition: a preview
is always computed against a specific rule version, and publishing with a
stale ``expected_version`` is rejected instead of overwriting a newer rule
set.

The domain checks raise :class:`TypeConstraintViolationError` and
:class:`ConstraintVersionConflictError`, which the workflow/consumer and
bulk-task paths use directly for transaction rollback. The API layer translates
them into HTTP 400 via :class:`TypeConstraintViolationAPIError` and HTTP 409
(via the view's conflict exception).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any

from django.db import transaction
from django.db.models import F
from django.utils import timezone
from rest_framework.exceptions import APIException

from documents.models import CustomField
from documents.models import CustomFieldInstance
from documents.models import Document
from documents.models import DocumentType
from documents.models import TypeFieldConstraint

if TYPE_CHECKING:
    from django.contrib.auth.models import User

    from documents.data_models import DocumentMetadataOverrides

#: Stable machine-readable code used in API error payloads.
VIOLATION_CODE = "type_field_constraint_violation"
VERSION_CONFLICT_CODE = "type_field_constraint_version_conflict"
RULES_INVALID_CODE = "type_field_constraint_rules_invalid"


class ConstraintRulesError(ValueError):
    """The proposed rule structure is invalid (bad shape or unknown fields)."""

    def __init__(self, message: str, *, code: str = RULES_INVALID_CODE) -> None:
        self.code = code
        super().__init__(message)


class ConstraintVersionConflictError(Exception):
    """
    A publish carried an ``expected_version`` that no longer matches the
    stored rule version (another administrator published first).
    """

    def __init__(
        self,
        document_type_id: int,
        expected_version: int,
        current_version: int,
    ) -> None:
        self.document_type_id = document_type_id
        self.expected_version = expected_version
        self.current_version = current_version
        super().__init__(
            f"Constraint for document type {document_type_id} is at version "
            f"{current_version}; publish was based on version {expected_version}. "
            "Re-run the preview against the current rules and publish again.",
        )


@dataclass(frozen=True)
class MissingField:
    id: int
    name: str
    data_type: str

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "data_type": self.data_type}


@dataclass
class DocumentConstraintViolation:
    """One document that does not satisfy a type's required combinations."""

    document_id: int | None
    document_title: str
    document_type_id: int | None
    document_type_name: str | None
    missing_fields: list[MissingField] = field(default_factory=list)

    def actionable_message(self) -> str:
        field_names = ", ".join(
            f"'{mf.name}' (id {mf.id})" for mf in self.missing_fields
        )
        doc_ref = (
            f"document {self.document_id}"
            if self.document_id is not None
            else "this document"
        )
        type_ref = (
            f"document type '{self.document_type_name}'"
            if self.document_type_name
            else f"document type {self.document_type_id}"
        )
        return (
            f"{doc_ref} is assigned {type_ref} but the required custom "
            f"field(s) {field_names} are empty. Set the value(s) and submit "
            "again, or change the document type to one without constraints."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "document_title": self.document_title,
            "document_type": (
                {"id": self.document_type_id, "name": self.document_type_name}
                if self.document_type_id is not None
                else None
            ),
            "missing_fields": [mf.to_dict() for mf in self.missing_fields],
            "message": self.actionable_message(),
        }


class TypeConstraintViolationError(Exception):
    """One or more documents would violate the active type constraints."""

    def __init__(self, violations: list[DocumentConstraintViolation]) -> None:
        self.violations = violations
        messages = "; ".join(v.actionable_message() for v in violations)
        super().__init__(messages)

    def detail(self) -> dict[str, Any]:
        return {
            "code": VIOLATION_CODE,
            "message": str(self),
            "type_field_constraints": [v.to_dict() for v in self.violations],
        }


class TypeConstraintViolationAPIError(APIException):
    """
    HTTP 400 carrying the structured violation payload. Raised by the API
    layer (serializers/views) so the detail dict is not re-shaped as
    field-level serializer errors. The workflow/consumer paths keep raising
    the domain :class:`TypeConstraintViolationError` instead.
    """

    status_code = 400
    default_code = VIOLATION_CODE

    def __init__(self, error: TypeConstraintViolationError) -> None:
        self.violations = error.violations
        super().__init__(detail=None, code=VIOLATION_CODE)
        # Keep the structured payload (including integer ids) with its JSON
        # types instead of letting DRF wrap every leaf in an ErrorDetail str.
        self.detail = error.detail()


# ---------------------------------------------------------------------------
# Rule parsing / normalization
# ---------------------------------------------------------------------------


def normalize_rule_groups(rules: Any) -> list[list[int]]:
    """
    Validate a proposed rule set and return it as a list of field-id groups.

    Accepted shape::

        [{"fields": [1, 2]}, {"fields": [3]}]

    A bare list of id lists (``[[1, 2], [3]]``) is also accepted for
    convenience. Empty rule sets (``[]`` / ``None``) mean "no constraints".
    Duplicate groups are de-duplicated; ids inside a group are de-duplicated
    while preserving order.
    """
    if rules is None:
        return []
    if not isinstance(rules, list):
        raise ConstraintRulesError("rules must be a list of field groups.")

    groups: list[list[int]] = []
    seen_groups: set[tuple[int, ...]] = set()
    for index, group in enumerate(rules):
        if isinstance(group, Mapping):
            raw_fields = group.get("fields")
        elif isinstance(group, (list, tuple)):
            raw_fields = group
        else:
            raise ConstraintRulesError(
                f"rules[{index}] must be an object with a 'fields' list.",
            )
        if not isinstance(raw_fields, list) or not raw_fields:
            raise ConstraintRulesError(
                f"rules[{index}].fields must be a non-empty list of custom field ids.",
            )

        group_ids: list[int] = []
        seen_in_group: set[int] = set()
        for raw_id in raw_fields:
            try:
                field_id = int(raw_id)
            except (TypeError, ValueError) as exc:
                raise ConstraintRulesError(
                    f"rules[{index}].fields contains a non-integer field id: "
                    f"{raw_id!r}.",
                ) from exc
            if field_id <= 0:
                raise ConstraintRulesError(
                    f"rules[{index}].fields contains an invalid field id: {field_id}.",
                )
            if field_id not in seen_in_group:
                seen_in_group.add(field_id)
                group_ids.append(field_id)

        group_key = tuple(sorted(group_ids))
        if group_key not in seen_groups:
            seen_groups.add(group_key)
            groups.append(group_ids)

    return groups


def ensure_rule_fields_exist(groups: list[list[int]]) -> None:
    field_ids = {field_id for group in groups for field_id in group}
    if not field_ids:
        return
    existing = set(
        CustomField.objects.filter(id__in=field_ids).values_list("id", flat=True),
    )
    unknown = sorted(field_ids - existing)
    if unknown:
        raise ConstraintRulesError(
            "Some custom fields referenced by the rules do not exist: "
            + ", ".join(str(field_id) for field_id in unknown),
        )


def parse_rule_groups(rules: Any) -> list[list[int]]:
    groups = normalize_rule_groups(rules)
    ensure_rule_fields_exist(groups)
    return groups


def rules_to_payload(groups: list[list[int]]) -> list[dict[str, list[int]]]:
    return [{"fields": list(group)} for group in groups]


def groups_from_stored_rules(rules: Any) -> list[list[int]]:
    """Read rules from a stored JSONField value; stored data is trusted shape."""
    if not rules:
        return []
    try:
        return normalize_rule_groups(rules)
    except ConstraintRulesError:
        # A corrupt/legacy rule row must not break document edits; treat the
        # unparseable configuration as no enforceable rule rather than
        # blocking every write. The admin preview/publish surface validates
        # any new configuration before it is stored.
        return []


# ---------------------------------------------------------------------------
# Presence / evaluation
# ---------------------------------------------------------------------------


def is_value_present(value: Any) -> bool:
    """
    A required custom-field value counts as filled when it is not NULL and
    not an empty string/collection. ``False`` and ``0`` are explicit values
    (e.g. an unchecked boolean or a zero amount) and therefore present.
    """
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip() != ""
    if isinstance(value, (list, tuple, dict, set, frozenset)):
        return len(value) > 0
    return True


def get_published_groups(document_type_id: int | None) -> list[list[int]]:
    if not document_type_id:
        return []
    constraint = TypeFieldConstraint.objects.filter(
        document_type_id=document_type_id,
    ).first()
    if constraint is None:
        return []
    return groups_from_stored_rules(constraint.rules)


def _field_meta(field_ids: set[int]) -> dict[int, CustomField]:
    if not field_ids:
        return {}
    return CustomField.objects.in_bulk(field_ids)


def build_violation(
    *,
    document_id: int | None,
    document_title: str,
    document_type_id: int | None,
    document_type_name: str | None,
    groups: list[list[int]],
    values: Mapping[int, Any],
    fields_by_id: Mapping[int, CustomField] | None = None,
) -> DocumentConstraintViolation | None:
    """
    Evaluate one prospective document state against ``groups``.

    ``values`` maps custom field id to the prospective value (merged over the
    persisted values by the caller). Returns ``None`` when compliant.
    """
    if not document_type_id or not groups:
        return None

    missing_ids: list[int] = []
    for group in groups:
        for field_id in group:
            if field_id not in missing_ids and not is_value_present(
                values.get(field_id),
            ):
                missing_ids.append(field_id)

    if not missing_ids:
        return None

    fields = fields_by_id or _field_meta(set(missing_ids))
    missing_fields = [
        MissingField(
            id=field_id,
            name=fields[field_id].name if field_id in fields else f"Field {field_id}",
            data_type=(fields[field_id].data_type if field_id in fields else "unknown"),
        )
        for field_id in missing_ids
    ]
    return DocumentConstraintViolation(
        document_id=document_id,
        document_title=document_title or "",
        document_type_id=document_type_id,
        document_type_name=document_type_name,
        missing_fields=missing_fields,
    )


def persisted_field_values(document: Document) -> dict[int, Any]:
    """Map field id -> current value for all live instances of a document."""
    return {
        instance.field_id: instance.value
        for instance in document.custom_fields.select_related("field")
    }


def check_document_instance(
    document: Document,
    *,
    prospective_type_id: int | None = None,
    value_overrides: Mapping[int, Any] | None = None,
) -> None:
    """
    Validate a persisted (or about-to-be-saved) document against the active
    constraints. ``prospective_type_id``/``value_overrides`` describe a
    submission whose writes have not been committed yet (or whose custom
    field rows were written inside the caller's transaction).
    """
    type_id = (
        document.document_type_id
        if prospective_type_id is None
        else prospective_type_id
    )
    groups = get_published_groups(type_id)
    if not groups:
        return

    values = persisted_field_values(document)
    if value_overrides:
        values.update(value_overrides)

    type_name = (
        document.document_type.name
        if document.document_type_id == type_id and document.document_type
        else None
    )
    if type_name is None and type_id is not None:
        type_name = (
            DocumentType.objects.filter(pk=type_id)
            .values_list(
                "name",
                flat=True,
            )
            .first()
        )

    violation = build_violation(
        document_id=document.pk,
        document_title=document.title,
        document_type_id=type_id,
        document_type_name=type_name,
        groups=groups,
        values=values,
    )
    if violation is not None:
        raise TypeConstraintViolationError([violation])


def check_prospective_state(
    *,
    document_id: int | None,
    document_title: str,
    document_type_id: int | None,
    values: Mapping[int, Any],
) -> None:
    """Validate a not-yet-persisted submission (e.g. an upload)."""
    groups = get_published_groups(document_type_id)
    if not groups:
        return
    type_name = (
        DocumentType.objects.filter(pk=document_type_id)
        .values_list("name", flat=True)
        .first()
        if document_type_id
        else None
    )
    violation = build_violation(
        document_id=document_id,
        document_title=document_title,
        document_type_id=document_type_id,
        document_type_name=type_name,
        groups=groups,
        values=values,
    )
    if violation is not None:
        raise TypeConstraintViolationError([violation])


def check_metadata_overrides(overrides: DocumentMetadataOverrides) -> None:
    """
    Validate the merged metadata overrides of a document being consumed,
    before the Document row is created.
    """
    check_prospective_state(
        document_id=None,
        document_title=overrides.title or "",
        document_type_id=overrides.document_type_id,
        values=dict(overrides.custom_fields or {}),
    )


# ---------------------------------------------------------------------------
# Preview / status / versioned publish
# ---------------------------------------------------------------------------


def get_constraint_status(document_type_id: int) -> dict[str, Any]:
    constraint = (
        TypeFieldConstraint.objects.filter(
            document_type_id=document_type_id,
        )
        .select_related("updated_by")
        .first()
    )
    if constraint is None:
        return {
            "document_type": document_type_id,
            "configured": False,
            "version": 0,
            "rules": [],
            "updated": None,
            "updated_by": None,
        }
    return {
        "id": constraint.id,
        "document_type": document_type_id,
        "configured": True,
        "version": constraint.version,
        "rules": constraint.rules,
        "updated": constraint.updated,
        "updated_by": constraint.updated_by_id,
    }


def preview_rules(document_type: DocumentType | int, rules: Any) -> dict[str, Any]:
    """
    Evaluate a *proposed* rule set against the existing documents of the
    type without persisting anything. Returns the current published version
    as ``version`` — the value the caller must pass as ``expected_version``
    when publishing (0 when no constraint exists yet).
    """
    document_type_id = (
        document_type.pk
        if isinstance(document_type, DocumentType)
        else int(document_type)
    )
    document_type_obj = (
        document_type
        if isinstance(document_type, DocumentType)
        else DocumentType.objects.filter(pk=document_type_id).first()
    )
    if document_type_obj is None:
        raise DocumentType.DoesNotExist(document_type_id)

    groups = parse_rule_groups(rules)
    status = get_constraint_status(document_type_id)

    documents = list(
        Document.objects.filter(document_type_id=document_type_id).only("id", "title"),
    )
    required_ids = {field_id for group in groups for field_id in group}
    values_by_document: dict[int, dict[int, Any]] = {doc.pk: {} for doc in documents}
    if required_ids and documents:
        instances = CustomFieldInstance.objects.filter(
            document_id__in=[doc.pk for doc in documents],
            field_id__in=required_ids,
        ).select_related("field")
        for instance in instances:
            values_by_document.setdefault(instance.document_id, {})[
                instance.field_id
            ] = instance.value

    fields_by_id = _field_meta(required_ids)
    violations: list[DocumentConstraintViolation] = []
    compliant_count = 0
    for doc in documents:
        violation = build_violation(
            document_id=doc.pk,
            document_title=doc.title,
            document_type_id=document_type_id,
            document_type_name=document_type_obj.name,
            groups=groups,
            values=values_by_document.get(doc.pk, {}),
            fields_by_id=fields_by_id,
        )
        if violation is None:
            compliant_count += 1
        else:
            violations.append(violation)

    return {
        "document_type": {"id": document_type_id, "name": document_type_obj.name},
        "version": status["version"],
        "rules": rules_to_payload(groups),
        "total_documents": len(documents),
        "compliant_count": compliant_count,
        "non_compliant_count": len(violations),
        "violations": [v.to_dict() for v in violations],
    }


def publish_rules(
    *,
    document_type_id: int,
    rules: Any,
    expected_version: int,
    user: User | None = None,
) -> TypeFieldConstraint:
    """
    Publish a rule set with an optimistic version condition.

    Creates the constraint row at version 1 when none exists (requires
    ``expected_version=0``); otherwise atomically increments the version only
    when it still equals ``expected_version``. A concurrent publish that
    moved the version first raises :class:`ConstraintVersionConflictError`;
    the transaction is rolled back so the stale proposal is never stored.
    """
    groups = parse_rule_groups(rules)
    payload = rules_to_payload(groups)
    try:
        expected = int(expected_version)
    except (TypeError, ValueError) as exc:
        raise ConstraintRulesError("expected_version must be an integer.") from exc
    if expected < 0:
        raise ConstraintRulesError("expected_version must be zero or positive.")

    with transaction.atomic():
        constraint = (
            TypeFieldConstraint.objects.select_for_update()
            .filter(document_type_id=document_type_id)
            .first()
        )

        if constraint is None:
            if expected != 0:
                # A concurrent first-publish may have won the unique slot;
                # re-read to report the actual current version.
                current = TypeFieldConstraint.objects.filter(
                    document_type_id=document_type_id,
                ).first()
                raise ConstraintVersionConflictError(
                    document_type_id,
                    expected,
                    current.version if current else 0,
                )
            try:
                constraint = TypeFieldConstraint.objects.create(
                    document_type_id=document_type_id,
                    rules=payload,
                    version=1,
                    updated_by=user,
                )
            except Exception as exc:
                current = TypeFieldConstraint.objects.filter(
                    document_type_id=document_type_id,
                ).first()
                if current is not None:
                    raise ConstraintVersionConflictError(
                        document_type_id,
                        expected,
                        current.version,
                    ) from exc
                raise
            return constraint

        if constraint.version != expected:
            raise ConstraintVersionConflictError(
                document_type_id,
                expected,
                constraint.version,
            )

        # Conditional UPDATE is the real version condition: even if the read
        # above raced with another transaction, the row is only updated when
        # its version still matches.
        updated_rows = TypeFieldConstraint.objects.filter(
            pk=constraint.pk,
            version=expected,
        ).update(
            rules=payload,
            version=F("version") + 1,
            updated_by=user,
            updated=timezone.now(),
        )
        if updated_rows == 0:
            fresh = TypeFieldConstraint.objects.get(pk=constraint.pk)
            raise ConstraintVersionConflictError(
                document_type_id,
                expected,
                fresh.version,
            )

        constraint.refresh_from_db()
        return constraint


# ---------------------------------------------------------------------------
# Bulk-edit pre-flight
# ---------------------------------------------------------------------------


def _values_for_documents(
    document_ids: list[int],
    required_field_ids: set[int] | None = None,
) -> dict[int, dict[int, Any]]:
    qs = CustomFieldInstance.objects.filter(document_id__in=document_ids)
    if required_field_ids is not None:
        qs = qs.filter(field_id__in=required_field_ids)
    values_by_document: dict[int, dict[int, Any]] = {
        doc_id: {} for doc_id in document_ids
    }
    for instance in qs:
        values_by_document.setdefault(instance.document_id, {})[instance.field_id] = (
            instance.value
        )
    return values_by_document


def check_set_document_type(
    document_ids: list[int],
    new_document_type_id: int | None,
) -> None:
    """Prospective validation for bulk ``set_document_type``."""
    if not document_ids or not new_document_type_id:
        return
    groups = get_published_groups(new_document_type_id)
    if not groups:
        return

    type_name = (
        DocumentType.objects.filter(pk=new_document_type_id)
        .values_list(
            "name",
            flat=True,
        )
        .first()
    )
    required_ids = {field_id for group in groups for field_id in group}
    values_by_document = _values_for_documents(document_ids, required_ids)
    fields_by_id = _field_meta(required_ids)

    violations: list[DocumentConstraintViolation] = []
    for doc in Document.objects.filter(id__in=document_ids).only("id", "title"):
        violation = build_violation(
            document_id=doc.pk,
            document_title=doc.title,
            document_type_id=new_document_type_id,
            document_type_name=type_name,
            groups=groups,
            values=values_by_document.get(doc.pk, {}),
            fields_by_id=fields_by_id,
        )
        if violation is not None:
            violations.append(violation)
    if violations:
        raise TypeConstraintViolationError(violations)


def _normalize_add_custom_fields(
    add_custom_fields: list[int] | dict[Any, Any] | None,
) -> dict[int, Any]:
    if not add_custom_fields:
        return {}
    if isinstance(add_custom_fields, dict):
        return {int(field_id): value for field_id, value in add_custom_fields.items()}
    return {int(field_id): None for field_id in add_custom_fields}


def check_modify_custom_fields(
    document_ids: list[int],
    add_custom_fields: list[int] | dict[Any, Any] | None,
    remove_custom_fields: list[int] | None,
) -> None:
    """Prospective validation for bulk ``modify_custom_fields``."""
    if not document_ids:
        return

    adds = _normalize_add_custom_fields(add_custom_fields)
    removes = {int(field_id) for field_id in (remove_custom_fields or [])}

    docs = list(
        Document.objects.filter(id__in=document_ids).only(
            "id",
            "title",
            "document_type_id",
        ),
    )
    type_ids = {doc.document_type_id for doc in docs if doc.document_type_id}
    groups_by_type: dict[int, list[list[int]]] = {
        type_id: get_published_groups(type_id) for type_id in type_ids
    }
    active_type_ids = {tid for tid, groups in groups_by_type.items() if groups}
    if not active_type_ids:
        return

    required_ids = {
        field_id
        for tid in active_type_ids
        for group in groups_by_type[tid]
        for field_id in group
    }
    values_by_document = _values_for_documents(document_ids, required_ids)
    type_names = dict(
        DocumentType.objects.filter(id__in=active_type_ids).values_list("id", "name"),
    )
    fields_by_id = _field_meta(required_ids)

    violations: list[DocumentConstraintViolation] = []
    for doc in docs:
        groups = groups_by_type.get(doc.document_type_id or 0, [])
        if not groups:
            continue
        values = dict(values_by_document.get(doc.pk, {}))
        values.update(adds)
        for field_id in removes:
            values.pop(field_id, None)
        violation = build_violation(
            document_id=doc.pk,
            document_title=doc.title,
            document_type_id=doc.document_type_id,
            document_type_name=type_names.get(doc.document_type_id),
            groups=groups,
            values=values,
            fields_by_id=fields_by_id,
        )
        if violation is not None:
            violations.append(violation)
    if violations:
        raise TypeConstraintViolationError(violations)


def check_bulk_edit_submission(
    operation: str,
    parameters: Mapping[str, Any],
    document_ids: list[int],
) -> None:
    """
    Submission-time pre-flight used by ``BulkEditView``. ``operation`` is the
    ``bulk_edit`` function name (e.g. ``"set_document_type"``).
    """
    if operation == "set_document_type":
        new_type = parameters.get("document_type")
        check_set_document_type(
            document_ids,
            getattr(new_type, "pk", new_type) if new_type else None,
        )
    elif operation == "modify_custom_fields":
        check_modify_custom_fields(
            document_ids,
            parameters.get("add_custom_fields"),
            parameters.get("remove_custom_fields"),
        )
