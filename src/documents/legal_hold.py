"""
Legal hold (litigation preservation) support for documents.

A legal hold is an administrator-controlled per-document status that blocks
permanent destruction while the document is in the trash:

* Normal deletion still soft-deletes the document into the trash.
* The scheduled ``empty_trash`` task and the manual trash "empty" action both
  exclude held documents (and versions whose root document is held) and report
  how many were skipped.
* Releasing a hold clears the active flag but keeps the reason and the
  administrator who released it; the document then becomes eligible for the
  usual expiry-based trash cleanup again.
* Soft deletion and restoration only update the soft-delete bookkeeping fields,
  so a hold is never silently cleared by restoring a document.

The status-changing entry points are intentionally limited to administrators
(see the ``IsAdminUser``-guarded API action and the Django admin actions).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from django.db.models import Exists
from django.db.models import OuterRef
from django.db.models import Q
from django.utils import timezone
from django.utils.translation import gettext_lazy as _

if TYPE_CHECKING:
    from django.contrib.auth.models import User

    from documents.models import Document

# Fields persisted by the hold transition helpers. Keeping this list in one
# place ensures the audit columns are always written together.
HOLD_FIELDS: tuple[str, ...] = (
    "legal_hold",
    "legal_hold_reason",
    "legal_hold_set_by",
    "legal_hold_set_at",
    "legal_hold_released_by",
    "legal_hold_released_at",
)


class LegalHoldError(ValueError):
    """Raised when a legal hold transition is invalid (e.g. missing reason)."""


def legal_hold_protected_q() -> Q:
    """
    Query predicate matching documents that must not be hard-deleted.

    A document is protected when:

    * it carries an active hold itself;
    * it is a version whose root document carries an active hold; or
    * it is a root document with at least one actively held version.

    The group-wide rule matters because versions are soft-deleted and restored
    together with their root and the root-to-version relation cascades on hard
    delete: excluding only an individually held row could otherwise let a
    sibling/root deletion cascade it away.
    """
    # Imported lazily to keep this module import-cycle free.
    from documents.models import Document

    held_version_of_root = Document.global_objects.filter(
        root_document_id=OuterRef("pk"),
        legal_hold=True,
    )
    return (
        Q(legal_hold=True)
        | Q(root_document__legal_hold=True)
        | Q(Exists(held_version_of_root))
    )


def filter_legally_held(documents):
    """Return the subset of ``documents`` (a Document queryset) under hold."""
    return documents.filter(legal_hold_protected_q())


def set_legal_hold(
    document: Document,
    *,
    reason: str,
    user: User | None = None,
) -> Document:
    """
    Place an active legal hold on ``document``.

    The reason is required and the administrator imposing the hold is recorded.
    Re-applying a hold on an already held document renews it with the new
    reason/actor and clears any previous release audit columns.
    """
    cleaned_reason = (reason or "").strip()
    if not cleaned_reason:
        raise LegalHoldError(_("A reason is required to place a legal hold."))

    document.legal_hold = True
    document.legal_hold_reason = cleaned_reason
    document.legal_hold_set_by = user
    document.legal_hold_set_at = timezone.now()
    document.legal_hold_released_by = None
    document.legal_hold_released_at = None
    document.save(update_fields=list(HOLD_FIELDS))
    return document


def release_legal_hold(document: Document, *, user: User | None = None) -> Document:
    """
    Release the active legal hold on ``document``.

    The active flag is cleared and the releasing administrator plus timestamp
    are recorded. The original reason and imposition audit data are retained.
    Releasing a document that is not currently held is a no-op.
    """
    if not document.legal_hold:
        return document

    document.legal_hold = False
    document.legal_hold_released_by = user
    document.legal_hold_released_at = timezone.now()
    document.save(
        update_fields=[
            "legal_hold",
            "legal_hold_released_by",
            "legal_hold_released_at",
        ],
    )
    return document
