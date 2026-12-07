"""
User-confirmed text correction layer for document extracted text.

Paperless stores the machine-produced OCR/extraction text in
``Document.content``. Reprocessing replaces that field with a fresh extraction,
which can move paragraphs or change wording and would otherwise overwrite or
invalidate the key paragraphs a user manually corrected.

This module implements the correction layer on top of the machine text:

* A :class:`~documents.models.TextCorrection` record pins the source extraction
  version (SHA-256 of the machine text), the corrected scopes
  (:class:`~documents.models.TextCorrectionEntry`, each with its exact anchor
  and recorded position) and the author who confirmed it.
* Reprocessing keeps updating ``Document.content`` only; correction rows are
  never rewritten by the machine pipeline.
* Display (the document serializer's ``content``) and the Tantivy index resolve
  the *effective text* via :func:`apply_current_corrections`: the current
  machine text with only the scopes that still match their recorded position
  replaced.
* Reconciliation matches every anchor against the current extraction. An anchor
  found at another paragraph ordinal is ``moved``; one whose wording changed is
  ``changed``; a missing one is ``missing``. Any unresolved scope puts the
  current correction in ``conflict`` and its stale replacement is withheld --
  the old correction is never silently re-applied. Re-confirmation creates a
  new record pinned to the new source version (the old one is superseded but
  retained as history).

The matching is intentionally deterministic and whitespace-exact for the
common case (a paragraph moved verbatim), with a conservative whitespace and
fuzzy fallback that only reports ``changed`` and never auto-applies.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from dataclasses import replace
from typing import TYPE_CHECKING
from typing import Any

from django.db import transaction

from documents.models import Document
from documents.models import TextCorrection
from documents.models import TextCorrectionEntry
from documents.models import TextCorrectionScopeState
from documents.models import TextCorrectionStatus

if TYPE_CHECKING:
    from collections.abc import Iterable

    from django.contrib.auth.models import User

SOURCE_HASH_ALGORITHM = "sha256"

# Non-newline runs are the blocks (lines/paragraphs) used for move detection.
_BLOCK_RE = re.compile(r"[^\r\n]+")
_WHITESPACE_RE = re.compile(r"\s+")

# Minimum difflib similarity for the conservative "changed" fallback match.
_FUZZY_MATCH_THRESHOLD = 0.82


class CorrectionError(ValueError):
    """Base class for correction-layer errors."""


class CorrectionValidationError(CorrectionError):
    """A correction submission is invalid (bad payload or unlocatable scope)."""

    def __init__(self, errors: dict[str, list[str]] | list[str]) -> None:
        self.errors = errors
        super().__init__(errors)


class CorrectionConflictError(CorrectionError):
    """A re-confirmation cannot carry forward scopes that no longer match."""

    def __init__(self, unresolved: list[dict[str, Any]]) -> None:
        self.unresolved = unresolved
        super().__init__(f"{len(unresolved)} correction scope(s) need review")


@dataclass(frozen=True, slots=True)
class TextBlock:
    """A non-empty line/paragraph block of extracted text with its span."""

    index: int
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class ScopeResolution:
    """The result of matching one correction scope against current text."""

    entry_id: int | None
    order: int
    state: TextCorrectionScopeState
    anchor_text: str
    corrected_text: str
    start: int | None = None
    end: int | None = None
    paragraph_index: int | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class CorrectionResolution:
    """Reconciliation result for one correction record against current text."""

    correction_id: int
    source_hash: str
    current_hash: str
    status: TextCorrectionStatus
    entries: tuple[ScopeResolution, ...]

    @property
    def all_matched(self) -> bool:
        return all(
            entry.state == TextCorrectionScopeState.MATCHED for entry in self.entries
        )

    @property
    def conflict_count(self) -> int:
        return sum(
            entry.state != TextCorrectionScopeState.MATCHED for entry in self.entries
        )


def hash_source_text(text: str) -> str:
    """Return the stable extraction-version fingerprint for machine text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def iter_text_blocks(text: str) -> list[TextBlock]:
    """Split text into non-empty line/paragraph blocks with absolute spans."""
    return [
        TextBlock(
            index=index,
            start=match.start(),
            end=match.end(),
            text=match.group(0),
        )
        for index, match in enumerate(_BLOCK_RE.finditer(text))
    ]


def find_occurrences(text: str, needle: str) -> list[tuple[int, int]]:
    """Return all non-overlapping ``(start, end)`` exact occurrences."""
    if not needle:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        index = text.find(needle, start)
        if index < 0:
            break
        spans.append((index, index + len(needle)))
        start = index + len(needle)
    return spans


def paragraph_index_at(blocks: list[TextBlock], offset: int) -> int | None:
    """Ordinal of the block containing ``offset`` (boundary-tolerant)."""
    for block in blocks:
        if block.start <= offset < block.end:
            return block.index
    for block in blocks:
        if offset == block.end:
            return block.index
    if blocks and offset >= blocks[-1].end:
        return blocks[-1].index
    return None


def _best_fuzzy_block(
    blocks: list[TextBlock],
    anchor: str,
) -> tuple[TextBlock, float] | None:
    """Closest block by SequenceMatcher ratio, or None below threshold."""
    from difflib import SequenceMatcher

    normalized_anchor = _WHITESPACE_RE.sub(" ", anchor).strip()
    best: tuple[TextBlock, float] | None = None
    for block in blocks:
        ratio = SequenceMatcher(
            None,
            normalized_anchor,
            _WHITESPACE_RE.sub(" ", block.text).strip(),
        ).ratio()
        if best is None or ratio > best[1]:
            best = (block, ratio)
    if best is not None and best[1] >= _FUZZY_MATCH_THRESHOLD:
        return best
    return None


def locate_anchor(
    source_text: str,
    anchor_text: str,
    *,
    anchor_start: int | None = None,
) -> tuple[int, int, int | None]:
    """
    Locate an exact correction scope in the source extraction.

    Returns ``(start, end, paragraph_index)``. An ambiguous anchor (multiple
    occurrences) requires an explicit ``anchor_start`` hint. Raises
    :class:`CorrectionValidationError` when the anchor cannot be located.
    """
    occurrences = find_occurrences(source_text, anchor_text)
    if not occurrences:
        preview = anchor_text[:80].replace("\n", " ")
        raise CorrectionValidationError(
            {
                "entries": [
                    f"Anchor text was not found in the extracted text: {preview!r}",
                ],
            },
        )

    blocks = iter_text_blocks(source_text)

    if anchor_start is not None:
        for start, end in occurrences:
            if start == anchor_start:
                return start, end, paragraph_index_at(blocks, start)
        raise CorrectionValidationError(
            {
                "entries": [
                    f"anchor_start={anchor_start} does not point at an occurrence of the anchor text",
                ],
            },
        )

    if len(occurrences) > 1:
        raise CorrectionValidationError(
            {
                "entries": [
                    (
                        f"Anchor text occurs {len(occurrences)} times in the "
                        "extracted text; provide anchor_start to identify the "
                        "corrected scope"
                    ),
                ],
            },
        )

    start, end = occurrences[0]
    return start, end, paragraph_index_at(blocks, start)


def _resolve_entry(
    entry: TextCorrectionEntry,
    current_text: str,
    blocks: list[TextBlock],
) -> ScopeResolution:
    """Match one persisted scope against the current machine text."""
    base = ScopeResolution(
        entry_id=entry.pk,
        order=entry.order,
        state=TextCorrectionScopeState.MISSING,
        anchor_text=entry.anchor_text,
        corrected_text=entry.corrected_text,
    )

    occurrences = find_occurrences(current_text, entry.anchor_text)
    if occurrences:
        # Prefer the occurrence at the recorded paragraph ordinal: same text
        # and same structural position means the scope is still valid.
        recorded_paragraph = entry.source_paragraph_index
        for start, end in occurrences:
            paragraph_index = paragraph_index_at(blocks, start)
            if recorded_paragraph is not None and paragraph_index == recorded_paragraph:
                return replace(
                    base,
                    state=TextCorrectionScopeState.MATCHED,
                    start=start,
                    end=end,
                    paragraph_index=paragraph_index,
                )

        # Verbatim text found, but at another position -> the paragraph moved.
        start, end = occurrences[0]
        paragraph_index = paragraph_index_at(blocks, start)
        return replace(
            base,
            state=TextCorrectionScopeState.MOVED,
            start=start,
            end=end,
            paragraph_index=paragraph_index,
            detail="Scope paragraph is at a different position in the new extraction",
        )

    # No exact match: a whitespace-normalized match or a close block means the
    # wording changed. These are never applied automatically.
    normalized_current = _WHITESPACE_RE.sub(" ", current_text)
    normalized_anchor = _WHITESPACE_RE.sub(" ", entry.anchor_text).strip()
    if normalized_anchor and normalized_anchor in normalized_current:
        return replace(
            base,
            state=TextCorrectionScopeState.CHANGED,
            detail="Anchor matches only after whitespace normalization",
        )

    fuzzy = _best_fuzzy_block(blocks, entry.anchor_text)
    if fuzzy is not None:
        block, ratio = fuzzy
        return replace(
            base,
            state=TextCorrectionScopeState.CHANGED,
            start=block.start,
            end=block.end,
            paragraph_index=block.index,
            detail=f"Closest paragraph is similar ({ratio:.2f}) but not identical",
        )

    return replace(
        base,
        state=TextCorrectionScopeState.MISSING,
        detail="Scope text is absent from the new extraction",
    )


def evaluate_correction(
    correction: TextCorrection,
    current_text: str | None = None,
) -> CorrectionResolution:
    """
    Reconcile a correction record against ``current_text`` (defaults to the
    document's current machine content).

    The derived status is ``active`` only when every scope is matched at its
    recorded position; otherwise ``conflict``. Superseded records keep their
    historical status.
    """
    document = correction.document
    if current_text is None:
        current_text = document.content or ""

    ordered_entries = list(correction.entries.all().order_by("order", "id"))
    current_hash = hash_source_text(current_text)

    # Fast path: the machine text is exactly the pinned source version, so the
    # recorded spans are valid without rescanning potentially large content.
    if (
        correction.status != TextCorrectionStatus.SUPERSEDED
        and current_hash == correction.source_hash
    ):
        entries = tuple(
            ScopeResolution(
                entry_id=entry.pk,
                order=entry.order,
                state=TextCorrectionScopeState.MATCHED,
                anchor_text=entry.anchor_text,
                corrected_text=entry.corrected_text,
                start=entry.source_start,
                end=entry.source_end,
                paragraph_index=entry.source_paragraph_index,
            )
            for entry in ordered_entries
        )
        return CorrectionResolution(
            correction_id=correction.pk,
            source_hash=correction.source_hash,
            current_hash=current_hash,
            status=TextCorrectionStatus.ACTIVE,
            entries=entries,
        )

    blocks = iter_text_blocks(current_text)
    entries = tuple(
        _resolve_entry(entry, current_text, blocks) for entry in ordered_entries
    )

    if correction.status == TextCorrectionStatus.SUPERSEDED:
        status = TextCorrectionStatus.SUPERSEDED
    elif all(entry.state == TextCorrectionScopeState.MATCHED for entry in entries):
        status = TextCorrectionStatus.ACTIVE
    else:
        status = TextCorrectionStatus.CONFLICT

    return CorrectionResolution(
        correction_id=correction.pk,
        source_hash=correction.source_hash,
        current_hash=current_hash,
        status=status,
        entries=entries,
    )


def render_effective_text(
    machine_text: str,
    resolution: CorrectionResolution,
) -> str:
    """
    Apply the matched scopes of ``resolution`` to ``machine_text``.

    Only ``matched`` scopes are replaced; moved/changed/missing scopes are
    withheld so a stale correction is never silently applied. Replacements are
    applied back-to-front so recorded offsets stay valid.
    """
    replacements = [
        (entry.start, entry.end, entry.corrected_text)
        for entry in resolution.entries
        if entry.state == TextCorrectionScopeState.MATCHED
        and entry.start is not None
        and entry.end is not None
    ]
    result = machine_text
    for start, end, replacement in sorted(
        replacements,
        key=lambda item: item[0],
        reverse=True,
    ):
        if 0 <= start <= end <= len(result):
            result = result[:start] + replacement + result[end:]
    return result


def get_current_correction(document: Document) -> TextCorrection | None:
    """
    Return the document's current correction record (newest non-superseded).

    Honors a prefetched ``text_corrections`` cache (with nested ``entries``)
    to avoid per-document queries in list/index paths.
    """
    prefetched_cache = getattr(document, "_prefetched_objects_cache", None)
    prefetched = (
        prefetched_cache.get("text_corrections")
        if isinstance(prefetched_cache, dict)
        else None
    )
    if prefetched is not None:
        current = [
            correction
            for correction in prefetched
            if correction.status != TextCorrectionStatus.SUPERSEDED
        ]
        if not current:
            return None
        return sorted(current, key=lambda c: (c.created, c.id), reverse=True)[0]

    return (
        TextCorrection.objects.filter(document=document)
        .exclude(status=TextCorrectionStatus.SUPERSEDED)
        .select_related("author")
        .prefetch_related("entries")
        .order_by("-created", "-id")
        .first()
    )


def apply_current_corrections(document: Document, machine_text: str) -> str:
    """Return ``machine_text`` with the document's valid correction applied."""
    correction = get_current_correction(document)
    if correction is None:
        return machine_text
    resolution = evaluate_correction(correction, machine_text)
    return render_effective_text(machine_text, resolution)


def current_correction_summary(document: Document) -> dict[str, Any] | None:
    """
    Compact, live status of the document's current correction layer for
    embedding in the document serializer. Returns None when no correction
    record exists.
    """
    correction = get_current_correction(document)
    if correction is None:
        return None

    resolution = evaluate_correction(correction, document.content or "")
    return {
        "id": correction.pk,
        "status": resolution.status.value,
        "source_hash": correction.source_hash,
        "source_hash_prefix": correction.source_hash[:12],
        "source_label": correction.source_label,
        "note": correction.note,
        "author_id": correction.author_id,
        "author_username": (
            correction.author.username
            if correction.author_id is not None and correction.author is not None
            else None
        ),
        "created": correction.created,
        "updated": correction.updated,
        "entry_count": len(resolution.entries),
        "conflict_count": resolution.conflict_count,
        "conflict_scopes": [
            {
                "entry_id": scope.entry_id,
                "state": scope.state.value,
                "paragraph_index": scope.paragraph_index,
            }
            for scope in resolution.entries
            if scope.state != TextCorrectionScopeState.MATCHED
        ],
    }


def get_effective_text(document: Document) -> str:
    """
    The full effective text for display/search: the version-effective machine
    text (newest file version, per ``Document.get_effective_content``) with the
    current confirmed correction layer applied.
    """
    machine_text = document.get_effective_content() or ""
    return apply_current_corrections(document, machine_text)


def reconcile_document_corrections(
    document: Document,
    *,
    persist: bool = True,
) -> CorrectionResolution | None:
    """
    Re-evaluate the current correction against the document's current machine
    text and persist the derived status/scope match states.

    Called by the reprocess pipeline after ``Document.content`` has been
    replaced, so the conflict state is durable and visible to admin/API
    consumers. The effective-text path evaluates live regardless.
    """
    correction = get_current_correction(document)
    if correction is None:
        return None

    resolution = evaluate_correction(correction, document.content or "")
    if persist and correction.status != TextCorrectionStatus.SUPERSEDED:
        with transaction.atomic():
            TextCorrection.objects.filter(pk=correction.pk).update(
                status=resolution.status,
            )
            for scope in resolution.entries:
                if scope.entry_id is not None:
                    TextCorrectionEntry.objects.filter(pk=scope.entry_id).update(
                        match_state=scope.state,
                    )
    return resolution


def _prepare_entries(
    source_text: str,
    entries: Iterable[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Validate and locate submission entries against the source text."""
    prepared: list[dict[str, Any]] = []
    errors: list[str] = []

    for index, raw in enumerate(entries):
        anchor = raw.get("anchor_text")
        corrected = raw.get("corrected_text")
        if not isinstance(anchor, str) or not anchor:
            errors.append(
                f"entries[{index}].anchor_text: a non-empty string is required",
            )
            continue
        if not isinstance(corrected, str):
            errors.append(f"entries[{index}].corrected_text: a string is required")
            continue

        hint = raw.get("anchor_start")
        anchor_start = (
            hint if isinstance(hint, int) and not isinstance(hint, bool) else None
        )
        try:
            start, end, paragraph_index = locate_anchor(
                source_text,
                anchor,
                anchor_start=anchor_start,
            )
        except CorrectionValidationError as exc:
            entry_errors = exc.errors.get("entries", [str(exc)])
            errors.extend(f"entries[{index}]: {message}" for message in entry_errors)
            continue

        order = raw.get("order", index)
        if not isinstance(order, int) or isinstance(order, bool):
            order = index
        prepared.append(
            {
                "order": order,
                "anchor_text": anchor,
                "corrected_text": corrected,
                "source_start": start,
                "source_end": end,
                "source_paragraph_index": paragraph_index,
            },
        )

    if errors:
        raise CorrectionValidationError({"entries": errors})
    if not prepared:
        raise CorrectionValidationError(
            {"entries": ["At least one correction scope is required."]},
        )
    return prepared


def create_correction(
    document: Document,
    entries: Iterable[dict[str, Any]],
    *,
    author: User | None = None,
    note: str = "",
    source_label: str = "",
) -> TextCorrection:
    """
    Record a new user-confirmed correction layer revision for ``document``.

    The scopes are anchored to the document's CURRENT machine text, which becomes
    the pinned source extraction version. Any previous current revision is
    marked superseded but retained as history. The caller is responsible for
    reindexing the document so search picks up the new effective text.
    """
    source_text = document.content or ""
    if not source_text.strip():
        raise CorrectionValidationError(
            {"document": ["Document has no extracted text to correct."]},
        )

    prepared = _prepare_entries(source_text, entries)

    with transaction.atomic():
        correction = TextCorrection.objects.create(
            document=document,
            author=author if getattr(author, "pk", None) else None,
            source_hash=hash_source_text(source_text),
            source_label=(source_label or "")[:128],
            note=(note or "")[:255],
            status=TextCorrectionStatus.ACTIVE,
        )
        TextCorrectionEntry.objects.bulk_create(
            [
                TextCorrectionEntry(
                    correction=correction,
                    match_state=TextCorrectionScopeState.MATCHED,
                    **values,
                )
                for values in prepared
            ],
        )
        # The new record is the current layer; older revisions stay readable
        # as history but no longer contribute to effective text.
        TextCorrection.objects.filter(document=document).exclude(
            pk=correction.pk,
        ).filter(
            status__in=[
                TextCorrectionStatus.ACTIVE,
                TextCorrectionStatus.CONFLICT,
            ],
        ).update(status=TextCorrectionStatus.SUPERSEDED)

    return correction


def reconfirm_correction(
    correction: TextCorrection,
    *,
    author: User | None = None,
    entries: Iterable[dict[str, Any]] | None = None,
    note: str | None = None,
) -> TextCorrection:
    """
    Re-confirm a correction against the document's current extraction.

    With explicit ``entries`` they are validated/anchored like a new
    correction. Without them, every carried scope is re-anchored at its current
    position (so a verbatim moved paragraph is accepted at its new location);
    scopes that changed or disappeared make the re-confirmation fail with
    :class:`CorrectionConflictError` until the user supplies revised scopes.

    Always creates a new revision pinned to the current source hash and
    supersedes the old record, preserving the original confirmation history.
    """
    # Re-read the committed machine text: the correction's cached document
    # instance can predate a reprocess that replaced Document.content through
    # a queryset update.
    document = (
        Document.objects.filter(pk=correction.document_id).only("pk", "content").first()
    )
    if document is None:  # pragma: no cover - the FK guarantees the row
        raise CorrectionError("The document for this correction no longer exists.")
    source_text = document.content or ""

    if entries is not None:
        return create_correction(
            document,
            entries,
            author=author,
            note=correction.note if note is None else note,
            source_label=correction.source_label,
        )

    resolution = evaluate_correction(correction, source_text)
    resolutions_by_id = {scope.entry_id: scope for scope in resolution.entries}

    carried: list[dict[str, Any]] = []
    unresolved: list[dict[str, Any]] = []
    for old_entry in correction.entries.all().order_by("order", "id"):
        scope = resolutions_by_id.get(old_entry.pk)
        if scope is None:  # pragma: no cover - defensive
            continue
        if (
            scope.state
            in (
                TextCorrectionScopeState.MATCHED,
                TextCorrectionScopeState.MOVED,
            )
            and scope.start is not None
        ):
            carried.append(
                {
                    "order": old_entry.order,
                    "anchor_text": old_entry.anchor_text,
                    "corrected_text": old_entry.corrected_text,
                    "anchor_start": scope.start,
                },
            )
        else:
            unresolved.append(
                {
                    "entry_id": old_entry.pk,
                    "state": scope.state.value,
                    "detail": scope.detail,
                    "anchor_text": old_entry.anchor_text,
                },
            )

    if unresolved:
        raise CorrectionConflictError(unresolved)

    return create_correction(
        document,
        carried,
        author=author,
        note=correction.note if note is None else note,
        source_label=correction.source_label,
    )


def delete_correction(correction: TextCorrection) -> None:
    """Delete a correction record and its scopes (cascade)."""
    correction.delete()


def reindex_document(document: Document) -> None:
    """
    Rebuild the document's search entry from its current effective text and
    drop cached content. Used after correction mutations and by the reprocess
    pipeline alongside its own indexing call.
    """
    from documents.caching import clear_document_caches
    from documents.search import get_backend

    get_backend().add_or_update(document)
    clear_document_caches(document.pk)
    if document.root_document_id is not None:
        clear_document_caches(document.root_document_id)
