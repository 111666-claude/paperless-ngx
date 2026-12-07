"""
Tests for the user-confirmed text correction layer.

The headline scenario is fixed by the task: two fixed OCR extraction texts
(V1 and V2) where V2 is the next OCR run and differs from V1 by exactly one
paragraph move. A user corrects the key total paragraph against V1; after
reprocessing to V2 the moved scope must be reported as a conflict, the stale
correction must NOT be applied to display or search, and explicit
re-confirmation against V2 must restore corrected display and indexing at the
paragraph's new position.

The module also covers the permission boundary (users without document view
permission cannot read correction history; object grants work) and cleanup
(cascading correction records when the document is permanently deleted).
"""

from __future__ import annotations

from unittest import mock

from django.test import TestCase
from rest_framework import status
from rest_framework.test import APIClient
from rest_framework.test import APITestCase

from documents import tasks
from documents.models import Document
from documents.models import TextCorrection
from documents.models import TextCorrectionEntry
from documents.models import TextCorrectionScopeState
from documents.models import TextCorrectionStatus
from documents.search import get_backend
from documents.search import reset_backend
from documents.text_corrections import CorrectionConflictError
from documents.text_corrections import CorrectionValidationError
from documents.text_corrections import create_correction
from documents.text_corrections import evaluate_correction
from documents.text_corrections import hash_source_text
from documents.text_corrections import reconfirm_correction
from documents.text_corrections import reindex_document
from documents.text_corrections import render_effective_text
from paperless_testing.dirs import DirectoriesMixin
from paperless_testing.factories import UserFactory
from paperless_testing.permissions import grant_object

# ---------------------------------------------------------------------------
# Fixed OCR texts: V1 is the extraction the user corrects against.
# ---------------------------------------------------------------------------

PARAGRAPHS_V1: list[str] = [
    "NORTHWIND SUPPLY CO. — INVOICE 2026-02-03",
    "Invoice No: NW-8841",
    "Billed to: Contoso Logistics GmbH",
    "Line item: widget assembly x1 — 400.00",
    "Line item: calibration service x2 — 400.00",
    "Total amount due: $120.00",
    "Payment terms: Net 30 days",
    "Please remit to Northwind Bank, account 0042-7781",
    "Thank you for your business.",
]

OCR_TEXT_V1 = "\n\n".join(PARAGRAPHS_V1)

# The key paragraph the human corrects. OCR dropped a zero/comma: the real
# total is $1,200.00 ("one thousand two hundred dollars").
TOTAL_PARAGRAPH = "Total amount due: $120.00"
CORRECTED_PARAGRAPH = "Total amount due: $1,200.00 (one thousand two hundred dollars)"
# A word that exists only in the corrected text, used to assert the index
# follows the effective (corrected) text.
CORRECTION_ONLY_TERM = "thousand"
MACHINE_ONLY_TERM = "northwind"

# V2: the same extraction, with the corrected scope's paragraph moved from
# position 5 (0-based in V1) to position 2 (right after the invoice number).
PARAGRAPHS_V2: list[str] = [
    PARAGRAPHS_V1[0],
    PARAGRAPHS_V1[1],
    PARAGRAPHS_V1[5],  # <-- the moved paragraph
    PARAGRAPHS_V1[2],
    PARAGRAPHS_V1[3],
    PARAGRAPHS_V1[4],
    PARAGRAPHS_V1[6],
    PARAGRAPHS_V1[7],
    PARAGRAPHS_V1[8],
]
OCR_TEXT_V2 = "\n\n".join(PARAGRAPHS_V2)

EXPECTED_EFFECTIVE_V1 = OCR_TEXT_V1.replace(TOTAL_PARAGRAPH, CORRECTED_PARAGRAPH)
EXPECTED_EFFECTIVE_V2 = OCR_TEXT_V2.replace(TOTAL_PARAGRAPH, CORRECTED_PARAGRAPH)


def _correction_payload(
    *,
    anchor: str = TOTAL_PARAGRAPH,
    corrected: str = CORRECTED_PARAGRAPH,
):
    return {
        "note": "Correct OCR total before sending invoice",
        "entries": [
            {"order": 0, "anchor_text": anchor, "corrected_text": corrected},
        ],
    }


class FixedTextReprocessParser:
    """Minimal parser stand-in returning the fixed V2 OCR text."""

    text = OCR_TEXT_V2
    thumbnail_path = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False

    def configure(self, context) -> None:
        return None

    def parse(self, source_path, mime_type, *, produce_archive: bool) -> None:
        return None

    def get_text(self) -> str:
        return self.text

    def get_archive_path(self):
        return None

    @property
    def requires_pdf_rendition(self) -> bool:
        return False

    @property
    def can_produce_archive(self) -> bool:
        return False

    def get_thumbnail(self, source_path, mime_type):
        return self.thumbnail_path


class TestTextCorrectionTwoVersionScenario(DirectoriesMixin, APITestCase):
    """
    End-to-end verification of display, indexing and conflict status across
    two fixed OCR versions and one paragraph move.
    """

    def setUp(self) -> None:
        super().setUp()
        reset_backend()
        self.admin = UserFactory(username="correction_admin", superuser=True)
        self.client.force_authenticate(user=self.admin)
        self.document = Document.objects.create(
            title="Northwind invoice NW-8841",
            content=OCR_TEXT_V1,
            checksum="text-correction-scenario-checksum",
            mime_type="application/pdf",
            owner=self.admin,
        )

    def tearDown(self) -> None:
        reset_backend()
        super().tearDown()

    def _search_ids(self, term: str) -> set[int]:
        return set(get_backend().search_ids(term, user=None))

    def test_two_ocr_versions_paragraph_move_display_index_conflict(self) -> None:
        doc_url = f"/api/documents/{self.document.pk}/"
        list_url = f"{doc_url}text_corrections/"

        # --- Step 1: user confirms a correction against fixed OCR V1 -------
        response = self.client.post(list_url, _correction_payload(), format="json")
        self.assertEqual(
            response.status_code,
            status.HTTP_201_CREATED,
            response.content,
        )
        correction_id = response.data["id"]
        self.assertEqual(
            response.data["resolution_status"],
            TextCorrectionStatus.ACTIVE,
        )
        self.assertEqual(response.data["source_hash"], hash_source_text(OCR_TEXT_V1))
        self.assertEqual(response.data["author"]["id"], self.admin.pk)
        scope = response.data["entries"][0]
        self.assertEqual(scope["match_state"], TextCorrectionScopeState.MATCHED)
        self.assertEqual(scope["source_paragraph_index"], 5)

        # Display uses the effective (corrected) text, machine text untouched.
        response = self.client.get(doc_url)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["content"], EXPECTED_EFFECTIVE_V1)
        self.assertIn(CORRECTED_PARAGRAPH, response.data["content"])
        self.assertNotIn(TOTAL_PARAGRAPH, response.data["content"])
        self.assertEqual(response.data["text_correction"]["id"], correction_id)
        self.assertEqual(
            response.data["text_correction"]["status"],
            TextCorrectionStatus.ACTIVE,
        )
        self.assertEqual(
            Document.objects.get(pk=self.document.pk).content,
            OCR_TEXT_V1,
        )

        # Search index uses the effective text: the correction-only term is
        # findable, and the document is indexed under its machine terms too.
        self.assertIn(self.document.pk, self._search_ids(CORRECTION_ONLY_TERM))
        self.assertIn(self.document.pk, self._search_ids(MACHINE_ONLY_TERM))
        response = self.client.get("/api/documents/?query=thousand")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["count"], 1)
        self.assertIn(CORRECTED_PARAGRAPH, response.data["results"][0]["content"])

        # --- Step 2: reprocess produces fixed OCR V2 with one paragraph move -
        thumbnail_file = self.dirs.scratch_dir / "fake-thumbnail.webp"
        thumbnail_file.write_bytes(b"FAKE-WEBP-BYTES")
        FixedTextReprocessParser.thumbnail_path = thumbnail_file

        registry = mock.MagicMock()
        registry.return_value.get_parser_for_file.return_value = (
            FixedTextReprocessParser
        )
        with mock.patch("documents.tasks.get_parser_registry", registry):
            tasks.update_document_content_maybe_archive_file(self.document.pk)

        # The machine text was updated to V2 by the reprocess task.
        self.document.refresh_from_db()
        self.assertEqual(self.document.content, OCR_TEXT_V2)

        # The old correction is now persisted as conflicted, scope moved.
        correction = TextCorrection.objects.get(pk=correction_id)
        self.assertEqual(correction.status, TextCorrectionStatus.CONFLICT)
        entry = correction.entries.get()
        self.assertEqual(entry.match_state, TextCorrectionScopeState.MOVED)
        self.assertEqual(entry.source_paragraph_index, 5)

        # The API reports the live conflict state and the new paragraph slot.
        response = self.client.get(list_url)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        record = next(item for item in response.data if item["id"] == correction_id)
        self.assertEqual(record["resolution_status"], TextCorrectionStatus.CONFLICT)
        self.assertEqual(record["conflict_count"], 1)
        live_scope = record["entries"][0]
        self.assertEqual(live_scope["match_state"], TextCorrectionScopeState.MOVED)
        self.assertEqual(live_scope["current_paragraph_index"], 2)

        # Display falls back to the new machine text: the stale correction is
        # not silently applied, and the moved paragraph is at its new position.
        response = self.client.get(doc_url)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["content"], OCR_TEXT_V2)
        self.assertNotIn(CORRECTED_PARAGRAPH, response.data["content"])
        self.assertLess(
            response.data["content"].index(TOTAL_PARAGRAPH),
            response.data["content"].index("Billed to: Contoso"),
        )
        summary = response.data["text_correction"]
        self.assertEqual(summary["status"], TextCorrectionStatus.CONFLICT)
        self.assertEqual(summary["conflict_scopes"][0]["state"], "moved")

        # The rebuilt index no longer contains the correction-only term, but
        # still contains the document via its machine text.
        self.assertNotIn(self.document.pk, self._search_ids(CORRECTION_ONLY_TERM))
        self.assertIn(self.document.pk, self._search_ids(MACHINE_ONLY_TERM))
        response = self.client.get("/api/documents/?query=thousand")
        self.assertEqual(response.data["count"], 0)

        # --- Step 3: user re-confirms against V2 (same scope, moved anchor) -
        reconfirm_url = f"{list_url}{correction_id}/reconfirm/"
        response = self.client.post(reconfirm_url, data={}, format="json")
        self.assertEqual(
            response.status_code,
            status.HTTP_201_CREATED,
            response.content,
        )
        new_correction_id = response.data["id"]
        self.assertNotEqual(new_correction_id, correction_id)
        self.assertEqual(
            response.data["resolution_status"],
            TextCorrectionStatus.ACTIVE,
        )
        self.assertEqual(response.data["source_hash"], hash_source_text(OCR_TEXT_V2))
        self.assertEqual(
            response.data["entries"][0]["match_state"],
            TextCorrectionScopeState.MATCHED,
        )
        self.assertEqual(
            response.data["entries"][0]["source_paragraph_index"],
            2,
        )

        # Display now uses the correction applied at the moved position.
        response = self.client.get(doc_url)
        self.assertEqual(response.data["content"], EXPECTED_EFFECTIVE_V2)
        content = response.data["content"]
        self.assertIn(CORRECTED_PARAGRAPH, content)
        self.assertNotIn(TOTAL_PARAGRAPH, content)
        self.assertLess(
            content.index(CORRECTED_PARAGRAPH),
            content.index("Billed to: Contoso"),
        )

        # Index is rebuilt with the re-confirmed effective text.
        self.assertIn(self.document.pk, self._search_ids(CORRECTION_ONLY_TERM))
        response = self.client.get("/api/documents/?query=thousand")
        self.assertEqual(response.data["count"], 1)
        self.assertIn(CORRECTED_PARAGRAPH, response.data["results"][0]["content"])

        # History preserves both revisions with their source versions/author;
        # the V1 record is superseded, never deleted.
        response = self.client.get(list_url)
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(
            [item["id"] for item in response.data],
            [new_correction_id, correction_id],
        )
        old_record = next(item for item in response.data if item["id"] == correction_id)
        new_record = response.data[0]
        self.assertEqual(old_record["status"], TextCorrectionStatus.SUPERSEDED)
        self.assertEqual(old_record["source_hash"], hash_source_text(OCR_TEXT_V1))
        self.assertEqual(new_record["source_hash"], hash_source_text(OCR_TEXT_V2))
        self.assertEqual(old_record["author"]["id"], self.admin.pk)
        self.assertEqual(new_record["author"]["id"], self.admin.pk)

        # Machine text remains the current V2 extraction after re-confirmation.
        self.assertEqual(
            Document.objects.get(pk=self.document.pk).content,
            OCR_TEXT_V2,
        )


class TestTextCorrectionPermissions(DirectoriesMixin, APITestCase):
    def setUp(self) -> None:
        super().setUp()
        reset_backend()
        self.owner = UserFactory(username="correction_owner", superuser=True)
        self.client.force_authenticate(user=self.owner)
        self.document = Document.objects.create(
            title="permission document",
            content=OCR_TEXT_V1,
            checksum="text-correction-permission-checksum",
            mime_type="application/pdf",
            owner=self.owner,
        )
        self.correction = create_correction(
            self.document,
            [{"anchor_text": TOTAL_PARAGRAPH, "corrected_text": CORRECTED_PARAGRAPH}],
            author=self.owner,
        )
        self.correction_id = self.correction.pk
        reindex_document(self.document)

        self.list_url = f"/api/documents/{self.document.pk}/text_corrections/"
        self.detail_url = f"{self.list_url}{self.correction_id}/"
        self.reconfirm_url = f"{self.detail_url}reconfirm/"

    def tearDown(self) -> None:
        reset_backend()
        super().tearDown()

    def test_unprivileged_user_cannot_read_history_or_mutate(self) -> None:
        intruder = UserFactory(username="correction_intruder")
        client = APIClient()
        client.force_authenticate(user=intruder)

        # The document itself is not visible to the unprivileged user either.
        response = client.get(f"/api/documents/{self.document.pk}/")
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

        response = client.get(self.list_url)
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
        # Historical scope content must not leak in the error/body.
        self.assertNotIn(TOTAL_PARAGRAPH.encode(), response.content)
        self.assertNotIn(CORRECTED_PARAGRAPH.encode(), response.content)

        response = client.get(self.detail_url)
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

        response = client.post(self.list_url, _correction_payload(), format="json")
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

        response = client.post(self.reconfirm_url, data={}, format="json")
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

        response = client.delete(self.detail_url)
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

        # No correction state changed.
        self.assertTrue(TextCorrection.objects.filter(pk=self.correction_id).exists())

    def test_anonymous_user_is_rejected(self) -> None:
        client = APIClient()
        response = client.get(self.list_url)
        self.assertIn(
            response.status_code,
            (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN),
        )
        response = client.post(self.list_url, _correction_payload(), format="json")
        self.assertIn(
            response.status_code,
            (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN),
        )

    def test_object_grant_allows_read_and_change(self) -> None:
        shared = UserFactory(username="correction_shared")
        grant_object(shared, self.document, "view_document")
        client = APIClient()
        client.force_authenticate(user=shared)

        response = client.get(self.list_url)
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)
        self.assertEqual(response.data[0]["id"], self.correction_id)
        self.assertEqual(response.data[0]["entries"][0]["anchor_text"], TOTAL_PARAGRAPH)

        # View-only object permission cannot create corrections.
        payload = _correction_payload(
            anchor="Invoice No: NW-8841",
            corrected="Invoice No: NW-9999",
        )
        response = client.post(self.list_url, payload, format="json")
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

        # Granting change on the document opens the mutation path.
        grant_object(shared, self.document, "change_document")
        response = client.post(self.list_url, payload, format="json")
        self.assertEqual(
            response.status_code,
            status.HTTP_201_CREATED,
            response.content,
        )
        self.assertEqual(response.data["author"]["id"], shared.pk)

    def test_global_document_permissions_grant_access(self) -> None:
        from paperless_testing.permissions import grant_global

        editor = UserFactory(username="correction_global_editor")
        grant_global(
            editor,
            "documents.view_document",
            "documents.change_document",
        )
        client = APIClient()
        client.force_authenticate(user=editor)

        response = client.get(self.list_url)
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)

        payload = _correction_payload(
            anchor="Invoice No: NW-8841",
            corrected="Invoice No: NW-7777",
        )
        response = client.post(self.list_url, payload, format="json")
        self.assertEqual(
            response.status_code,
            status.HTTP_201_CREATED,
            response.content,
        )
        self.assertEqual(response.data["author"]["id"], editor.pk)


class TestTextCorrectionCleanup(DirectoriesMixin, TestCase):
    def test_permanent_document_deletion_removes_correction_records(self) -> None:
        owner = UserFactory(username="correction_cleanup_owner", superuser=True)
        document = Document.objects.create(
            title="cleanup document",
            content=OCR_TEXT_V1,
            checksum="text-correction-cleanup-checksum",
            mime_type="application/pdf",
            owner=owner,
        )
        correction = create_correction(
            document,
            [{"anchor_text": TOTAL_PARAGRAPH, "corrected_text": CORRECTED_PARAGRAPH}],
            author=owner,
        )
        entry_id = correction.entries.get().pk
        correction_id = correction.pk

        # Ordinary deletion is the Paperless "move to trash" path. The
        # soft-delete cascade removes the correction records (plain related
        # rows with CASCADE), satisfying "deleting a document cleans up its
        # correction records".
        document.delete()
        self.assertFalse(
            TextCorrection.objects.filter(pk=correction_id).exists(),
        )
        self.assertFalse(
            TextCorrectionEntry.objects.filter(pk=entry_id).exists(),
        )
        # The document itself is only soft-deleted at this point.
        self.assertTrue(
            Document.global_objects.filter(
                pk=document.pk,
                deleted_at__isnull=False,
            ).exists(),
        )

        # Permanent cleanup (the empty-trash path) hard-deletes the document.
        tasks.empty_trash([document.pk])

        self.assertFalse(
            Document.global_objects.filter(pk=document.pk).exists(),
        )
        self.assertFalse(
            TextCorrection.objects.filter(document_id=document.pk).exists(),
        )
        self.assertFalse(
            TextCorrectionEntry.objects.filter(pk=entry_id).exists(),
        )


class TestTextCorrectionReconciliationLogic(TestCase):
    def test_active_when_source_matches_and_move_conflicts(self) -> None:
        owner = UserFactory(username="reconcile_owner", superuser=True)
        document = Document.objects.create(
            title="reconcile document",
            content=OCR_TEXT_V1,
            checksum="text-correction-reconcile-checksum",
            mime_type="application/pdf",
            owner=owner,
        )
        correction = create_correction(
            document,
            [{"anchor_text": TOTAL_PARAGRAPH, "corrected_text": CORRECTED_PARAGRAPH}],
            author=owner,
        )

        resolution = evaluate_correction(correction, OCR_TEXT_V1)
        self.assertEqual(resolution.status, TextCorrectionStatus.ACTIVE)
        self.assertTrue(resolution.all_matched)
        self.assertEqual(
            render_effective_text(OCR_TEXT_V1, resolution),
            EXPECTED_EFFECTIVE_V1,
        )

        # Simulate the V2 extraction replacing the machine text.
        Document.objects.filter(pk=document.pk).update(content=OCR_TEXT_V2)
        document.content = OCR_TEXT_V2

        resolution = evaluate_correction(correction, OCR_TEXT_V2)
        self.assertEqual(resolution.status, TextCorrectionStatus.CONFLICT)
        scope = resolution.entries[0]
        self.assertEqual(scope.state, TextCorrectionScopeState.MOVED)
        self.assertEqual(scope.paragraph_index, 2)

        # The moved stale correction is withheld entirely.
        self.assertEqual(render_effective_text(OCR_TEXT_V2, resolution), OCR_TEXT_V2)

        # Re-confirmation carries the scope to the new position and creates a
        # fresh active revision pinned to V2.
        new_correction = reconfirm_correction(correction, author=owner)
        self.assertEqual(new_correction.source_hash, hash_source_text(OCR_TEXT_V2))
        new_resolution = evaluate_correction(new_correction, OCR_TEXT_V2)
        self.assertEqual(new_resolution.status, TextCorrectionStatus.ACTIVE)
        self.assertEqual(
            render_effective_text(OCR_TEXT_V2, new_resolution),
            EXPECTED_EFFECTIVE_V2,
        )
        correction.refresh_from_db()
        self.assertEqual(correction.status, TextCorrectionStatus.SUPERSEDED)

    def test_changed_scope_blocks_blind_reconfirmation(self) -> None:
        owner = UserFactory(username="changed_scope_owner", superuser=True)
        document = Document.objects.create(
            title="changed scope document",
            content=OCR_TEXT_V1,
            checksum="text-correction-changed-checksum",
            mime_type="application/pdf",
            owner=owner,
        )
        correction = create_correction(
            document,
            [{"anchor_text": TOTAL_PARAGRAPH, "corrected_text": CORRECTED_PARAGRAPH}],
            author=owner,
        )

        # The anchored paragraph wording changed in the new extraction.
        changed_v2 = OCR_TEXT_V1.replace(
            TOTAL_PARAGRAPH,
            "Total amount due: $999.99 as revised by OCR",
        )
        # Evaluate directly against the changed text to confirm the scope is
        # not matched; then the service-level reconfirm guard must refuse.
        resolution = evaluate_correction(correction, changed_v2)
        self.assertNotEqual(
            resolution.entries[0].state,
            TextCorrectionScopeState.MATCHED,
        )

        Document.objects.filter(pk=document.pk).update(content=changed_v2)
        with self.assertRaises(CorrectionConflictError):
            reconfirm_correction(correction, author=owner)

        # Supplying revised scopes against the new text succeeds as a new
        # revision (the explicit re-confirmation path).
        revised = reconfirm_correction(
            correction,
            author=owner,
            entries=[
                {
                    "anchor_text": "Total amount due: $999.99 as revised by OCR",
                    "corrected_text": "Total amount due: $999.99 (confirmed)",
                },
            ],
        )
        self.assertEqual(revised.source_hash, hash_source_text(changed_v2))
        self.assertEqual(revised.status, TextCorrectionStatus.ACTIVE)

    def test_invalid_anchor_is_rejected(self) -> None:
        owner = UserFactory(username="invalid_anchor_owner", superuser=True)
        document = Document.objects.create(
            title="invalid anchor document",
            content=OCR_TEXT_V1,
            checksum="text-correction-invalid-checksum",
            mime_type="application/pdf",
            owner=owner,
        )
        with self.assertRaises(CorrectionValidationError):
            create_correction(
                document,
                [{"anchor_text": "this paragraph does not exist in the OCR text"}],
                author=owner,
            )
        self.assertEqual(TextCorrection.objects.filter(document=document).count(), 0)

    def test_only_matched_scopes_are_applied_when_partial_conflict(self) -> None:
        owner = UserFactory(username="partial_owner", superuser=True)
        document = Document.objects.create(
            title="partial conflict document",
            content=OCR_TEXT_V1,
            checksum="text-correction-partial-checksum",
            mime_type="application/pdf",
            owner=owner,
        )
        correction = create_correction(
            document,
            [
                {
                    "order": 0,
                    "anchor_text": TOTAL_PARAGRAPH,
                    "corrected_text": CORRECTED_PARAGRAPH,
                },
                {
                    "order": 1,
                    "anchor_text": "Payment terms: Net 30 days",
                    "corrected_text": "Payment terms: Net 14 days",
                },
            ],
            author=owner,
        )

        # V2 moves only the total paragraph; the payment paragraph stays put.
        resolution = evaluate_correction(correction, OCR_TEXT_V2)
        states = {scope.order: scope.state for scope in resolution.entries}
        self.assertEqual(states[0], TextCorrectionScopeState.MOVED)
        self.assertEqual(states[1], TextCorrectionScopeState.MATCHED)

        effective = render_effective_text(OCR_TEXT_V2, resolution)
        # The moved total correction is withheld...
        self.assertNotIn(CORRECTED_PARAGRAPH, effective)
        self.assertIn(TOTAL_PARAGRAPH, effective)
        # ...while the still-valid payment correction is applied.
        self.assertIn("Payment terms: Net 14 days", effective)
        self.assertNotIn("Payment terms: Net 30 days", effective)
