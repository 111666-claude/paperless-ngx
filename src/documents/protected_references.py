from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING

from django.db import transaction
from rest_framework import status
from rest_framework.exceptions import APIException
from rest_framework.response import Response

from documents.models import CustomField
from documents.models import CustomFieldInstance

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator

    from django.db.models import QuerySet


class ProtectedDocumentLinkError(APIException):
    """
    Raised when one or more documents cannot be deleted because other,
    still-existing documents reference them through document link custom
    fields whose ``extra_data`` flags them as protected.

    Views are expected to catch this exception and build the structured
    response via :func:`protected_link_response`; when it propagates (e.g.
    from the ``pre_delete`` receiver) DRF renders the plain detail message.
    """

    status_code = status.HTTP_409_CONFLICT
    default_detail = "Document is referenced by a protected document link field."
    default_code = "protected_document_link"

    def __init__(self, references: list[dict]) -> None:
        self.references = references
        super().__init__(self.default_detail)


def protected_link_response(references: list[dict]) -> Response:
    """
    Build the structured 409 response carrying the referencing sources,
    keeping integer document and field ids intact.
    """
    return Response(
        {
            "detail": ProtectedDocumentLinkError.default_detail,
            "references": references,
        },
        status=status.HTTP_409_CONFLICT,
    )


# Document ids whose deletion is in progress in the current thread. The
# pre_delete receiver uses them to distinguish incoming references created by
# documents that are themselves part of the same (bulk) deletion from
# references that genuinely block the deletion. All deletion paths run on a
# single thread/connection, so a thread-local is sufficient and is correctly
# restored by the context manager even if the surrounding transaction rolls
# back.
_pending_deletion_ids = threading.local()


def get_pending_deletion_ids() -> set[int]:
    return set(getattr(_pending_deletion_ids, "ids", set()))


@contextmanager
def pending_document_deletion(ids: Iterable[int]) -> Iterator[None]:
    """
    Mark the given document ids as being deleted for the duration of the
    context so the pre_delete receiver can exclude references among documents
    deleted in the same batch.
    """
    previous = get_pending_deletion_ids()
    _pending_deletion_ids.ids = previous | set(ids)
    try:
        yield
    finally:
        _pending_deletion_ids.ids = previous


@contextmanager
def guarded_batch_deletion(ids: Iterable[int]) -> Iterator[None]:
    """
    Wrap a batch deletion whose referencing documents have already been
    validated as a whole inside the same transaction (row locks held, final
    check done). While active, the per-instance ``pre_delete`` receiver skips
    its own query to avoid an N+1 scan over a batch that is already verified;
    the pending-id context still excludes references internal to the batch.
    """
    previous_guarded = getattr(_pending_deletion_ids, "guarded", False)
    _pending_deletion_ids.guarded = True
    try:
        with pending_document_deletion(ids):
            yield
    finally:
        _pending_deletion_ids.guarded = previous_guarded


def is_batch_deletion_guarded() -> bool:
    return bool(getattr(_pending_deletion_ids, "guarded", False))


def get_protected_doclink_fields() -> QuerySet[CustomField]:
    """
    Document link fields that administrators marked as protected. The flag is
    stored in the field's free-form ``extra_data`` JSON, so non-protected
    fields keep the historical behavior without any data migration.
    """
    return CustomField.objects.filter(
        data_type=CustomField.FieldDataType.DOCUMENTLINK,
    )


def get_protected_references(
    target_doc_ids: Iterable[int],
) -> list[dict]:
    """
    Return the protected incoming references for the given documents, i.e. the
    still-existing documents that reference any of them through a protected
    document link field. Documents whose deletion is already pending in this
    same operation are excluded: references among documents deleted together
    must not block each other.

    Each entry groups one referencing document and field::

        {"source_document": <id>, "field": <id>, "referenced_documents": [...]}
    """
    target_ids = set(target_doc_ids)
    if not target_ids:
        return []

    references: list[dict] = []
    # The protected flag is read from ``extra_data`` in Python rather than via
    # a JSON key-path lookup, whose semantics differ across supported database
    # backends.
    protected_field_ids = {
        field.pk
        for field in get_protected_doclink_fields()
        if field.protected_references
    }
    if not protected_field_ids:
        return []

    instances = (
        CustomFieldInstance.objects.filter(
            field_id__in=protected_field_ids,
            value_document_ids__isnull=False,
        )
        .exclude(document_id__in=target_ids | get_pending_deletion_ids())
        .select_related("field")
    )
    for instance in instances:
        referenced = [
            doc_id
            for doc_id in (instance.value_document_ids or [])
            if doc_id in target_ids
        ]
        if referenced:
            references.append(
                {
                    "source_document": instance.document_id,
                    "field": instance.field_id,
                    "field_name": instance.field.name,
                    "referenced_documents": referenced,
                },
            )
    return references


def assert_no_protected_references(target_doc_ids: Iterable[int]) -> None:
    """
    Raise :class:`ProtectedDocumentLinkError` with the referencing sources if
    any of the given documents is still referenced through a protected field.
    """
    references = get_protected_references(target_doc_ids)
    if references:
        raise ProtectedDocumentLinkError(references)


@contextmanager
def lock_documents_for_doclink_write(doc_ids: Iterable[int]) -> Iterator[list[int]]:
    """
    Lock the documents participating in a document link write for the duration
    of the surrounding transaction.

    Both the referencing document and every referenced document are locked in
    a deterministic order so that a reference added concurrently with the
    permanent deletion of one of its targets cannot commit after the deletion
    decision was made: deleting transactions take the same row locks before
    their final reference check. Locking is a no-op on databases without
    ``SELECT ... FOR UPDATE`` support (e.g. the SQLite test database).
    """
    from documents.models import Document

    ids = sorted({doc_id for doc_id in doc_ids if doc_id is not None})
    with transaction.atomic():
        locked = list(
            Document.objects.filter(id__in=ids)
            .order_by("id")
            .select_for_update()
            .values_list("id", flat=True),
        )
        yield locked


def validate_doclink_targets_exist(doc_ids: list[int]) -> None:
    """
    Re-validate that every link target still exists, inside the write
    transaction and after the row locks have been acquired. This closes the
    race where a target is hard-deleted between the serializer-level
    validation and the actual write.
    """
    from documents.models import Document

    distinct_ids = set(doc_ids)
    if Document.objects.filter(id__in=distinct_ids).count() != len(distinct_ids):
        from rest_framework import serializers

        raise serializers.ValidationError(
            "Some documents in value don't exist or were specified twice.",
        )
