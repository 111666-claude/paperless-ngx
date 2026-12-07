"""
Tests for the administrator-controlled per-document legal hold.

The headline scenario mirrors the requirement: two contracts are deleted on
the same day, the clock is frozen past the instance-wide trash delay, only
one of them is placed on legal hold, and repeated trash cleanups must destroy
just the unheld document while reporting the skipped count.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC
from datetime import datetime
from datetime import timedelta
from unittest import mock

from django.conf import settings
from django.test import Client
from django.test import TestCase
from django.utils import timezone
from rest_framework import status
from rest_framework.test import APIClient
from rest_framework.test import APITestCase

from documents import tasks
from documents.legal_hold import LegalHoldError
from documents.models import Document
from paperless_testing.dirs import DirectoriesMixin
from paperless_testing.factories import UserFactory
from paperless_testing.permissions import grant_all_global


def make_contract(*, title: str, checksum: str, created: datetime) -> Document:
    return Document.objects.create(
        title=title,
        content=f"Contract content for {title}",
        checksum=checksum,
        mime_type="application/pdf",
        created=created.date(),
    )


class _FrozenClock:
    """A replaceable ``django.utils.timezone.now`` clock."""

    def __init__(self, start: datetime) -> None:
        self.current = start

    def now(self) -> datetime:
        return self.current

    def advance(self, days: float = 0, **kwargs) -> None:
        self.current += timedelta(days=days, **kwargs)


@contextmanager
def frozen_clock(start: datetime):
    clock = _FrozenClock(start)
    with mock.patch("django.utils.timezone.now", side_effect=clock.now):
        yield clock


class TestLegalHoldTrashCleanup(DirectoriesMixin, TestCase):
    def test_two_same_day_documents_repeated_cleanup_only_deletes_unheld(self) -> None:
        """
        GIVEN:
            - Two contracts deleted on the same frozen day
            - One contract under an administrator legal hold with a reason
            - The clock advanced beyond PAPERLESS_EMPTY_TRASH_DELAY
        WHEN:
            - The automatic trash cleanup runs twice
        THEN:
            - Only the unheld contract is permanently destroyed
            - Each run reports the held document as skipped
            - The held contract and its hold metadata survive repeated runs
        """
        admin = UserFactory(username="legal_hold_admin", superuser=True)
        base = datetime(2026, 12, 1, 9, 30, 0, tzinfo=UTC)

        with frozen_clock(base) as clock:
            held = make_contract(
                title="Litigation preservation contract",
                checksum="legal-hold-checksum-0001",
                created=base,
            )
            unheld = make_contract(
                title="Ordinary contract",
                checksum="ordinary-checksum-0002",
                created=base,
            )

            held.delete()
            unheld.delete()

            # Both documents were soft-deleted at the same frozen instant,
            # i.e. they entered the trash on the same day.
            self.assertEqual(held.deleted_at, base)
            self.assertEqual(unheld.deleted_at, base)
            self.assertEqual(Document.deleted_objects.count(), 2)

            reason = "Lawsuit case #469 - litigation preservation order"
            held.set_legal_hold(reason=reason, user=admin)
            held = Document.global_objects.get(pk=held.pk)
            self.assertTrue(held.legal_hold)
            self.assertEqual(held.legal_hold_reason, reason)
            self.assertEqual(held.legal_hold_set_by_id, admin.pk)
            self.assertIsNotNone(held.legal_hold_set_at)
            self.assertIsNone(held.legal_hold_released_by_id)

            # Move the frozen clock past the uniform instance retention delay.
            clock.advance(days=settings.EMPTY_TRASH_DELAY + 1)

            first_run = tasks.empty_trash()

            self.assertEqual(first_run["deleted_count"], 1)
            self.assertEqual(first_run["skipped_count"], 1)
            self.assertEqual(first_run["deleted_ids"], [unheld.pk])
            self.assertEqual(first_run["skipped_ids"], [held.pk])

            self.assertFalse(
                Document.global_objects.filter(pk=unheld.pk).exists(),
                "The unheld contract should have been permanently deleted.",
            )
            self.assertTrue(
                Document.global_objects.filter(pk=held.pk).exists(),
                "The legally held contract must not be destroyed.",
            )
            self.assertEqual(Document.deleted_objects.count(), 1)

            remaining = Document.deleted_objects.get(pk=held.pk)
            self.assertTrue(remaining.legal_hold)
            self.assertEqual(remaining.legal_hold_reason, reason)
            self.assertEqual(remaining.legal_hold_set_by_id, admin.pk)

            # A second, repeated cleanup must still skip the held document and
            # report exactly one skip, rather than deleting it on a later run.
            second_run = tasks.empty_trash()
            self.assertEqual(second_run["deleted_count"], 0)
            self.assertEqual(second_run["skipped_count"], 1)
            self.assertEqual(second_run["skipped_ids"], [held.pk])
            self.assertTrue(Document.global_objects.filter(pk=held.pk).exists())

    def test_released_hold_follows_existing_expiry_rules(self) -> None:
        """
        GIVEN:
            - A held trashed document that is then released by an administrator
        WHEN:
            - Cleanup runs before and after the trash delay elapses
        THEN:
            - Before expiry nothing is deleted (existing delay rule applies)
            - After expiry the released document is cleaned up
            - The release reason/actor audit columns are recorded
        """
        admin = UserFactory(username="release_admin", superuser=True)
        base = datetime(2026, 12, 2, 8, 0, 0, tzinfo=UTC)

        with frozen_clock(base) as clock:
            document = make_contract(
                title="Held then released contract",
                checksum="release-checksum-0003",
                created=base,
            )
            document.delete()
            document.set_legal_hold(reason="Preservation pending review", user=admin)

            document.release_legal_hold(user=admin)
            document = Document.global_objects.get(pk=document.pk)
            self.assertFalse(document.legal_hold)
            self.assertEqual(document.legal_hold_reason, "Preservation pending review")
            self.assertEqual(document.legal_hold_released_by_id, admin.pk)
            self.assertIsNotNone(document.legal_hold_released_at)

            # The retention delay has not elapsed yet: the existing expiry
            # rule still protects the document regardless of the hold release.
            before_expiry = tasks.empty_trash()
            self.assertEqual(before_expiry["deleted_count"], 0)
            self.assertEqual(before_expiry["skipped_count"], 0)
            self.assertTrue(
                Document.deleted_objects.filter(pk=document.pk).exists(),
            )

            clock.advance(days=settings.EMPTY_TRASH_DELAY + 1)

            after_expiry = tasks.empty_trash()
            self.assertEqual(after_expiry["deleted_count"], 1)
            self.assertEqual(after_expiry["skipped_count"], 0)
            self.assertFalse(
                Document.global_objects.filter(pk=document.pk).exists(),
            )

    def test_hold_requires_a_reason(self) -> None:
        admin = UserFactory(username="reason_admin", superuser=True)
        document = make_contract(
            title="No reason",
            checksum="no-reason-checksum-0004",
            created=timezone.now(),
        )
        with self.assertRaises(LegalHoldError):
            document.set_legal_hold(reason="   ", user=admin)
        self.assertFalse(Document.objects.get(pk=document.pk).legal_hold)

    def test_hold_protects_versions_of_a_held_root(self) -> None:
        """A version shares the root's trash lifecycle and must be protected."""
        admin = UserFactory(username="versions_admin", superuser=True)
        base = datetime(2026, 12, 3, 10, 0, 0, tzinfo=UTC)

        with frozen_clock(base) as clock:
            root = make_contract(
                title="Root contract",
                checksum="root-checksum-0005",
                created=base,
            )
            version = Document.objects.create(
                title="Root contract v2",
                content="version content",
                checksum="version-checksum-0006",
                mime_type="application/pdf",
                root_document=root,
                version_index=1,
                created=base.date(),
            )
            root.delete()  # soft-deletes the versions together
            root.set_legal_hold(reason="Preserve whole contract", user=admin)

            clock.advance(days=settings.EMPTY_TRASH_DELAY + 1)
            result = tasks.empty_trash()

            self.assertEqual(result["deleted_count"], 0)
            self.assertEqual(result["skipped_count"], 2)
            self.assertTrue(Document.global_objects.filter(pk=root.pk).exists())
            self.assertTrue(Document.global_objects.filter(pk=version.pk).exists())

    def test_hold_on_a_version_also_protects_its_root_group(self) -> None:
        """
        A hold on one version must keep the root (and thus the CASCADE
        relationship) from being hard-deleted and taking the held version with
        it.
        """
        admin = UserFactory(username="version_hold_admin", superuser=True)
        base = datetime(2026, 12, 4, 11, 0, 0, tzinfo=UTC)

        with frozen_clock(base) as clock:
            root = make_contract(
                title="Root contract group",
                checksum="group-root-checksum-0022",
                created=base,
            )
            version = Document.objects.create(
                title="Root contract group v2",
                content="version content",
                checksum="group-version-checksum-0023",
                mime_type="application/pdf",
                root_document=root,
                version_index=1,
                created=base.date(),
            )
            root.delete()
            version.set_legal_hold(reason="Preserve this version", user=admin)

            clock.advance(days=settings.EMPTY_TRASH_DELAY + 1)
            result = tasks.empty_trash()

            self.assertEqual(result["deleted_count"], 0)
            self.assertSetEqual(set(result["skipped_ids"]), {root.pk, version.pk})
            self.assertTrue(Document.global_objects.filter(pk=root.pk).exists())
            self.assertTrue(Document.global_objects.filter(pk=version.pk).exists())


class TestLegalHoldAPI(DirectoriesMixin, APITestCase):
    def setUp(self) -> None:
        super().setUp()
        self.admin = UserFactory(username="hold_admin", superuser=True)
        self.admin_client = APIClient()
        self.admin_client.force_authenticate(user=self.admin)

        self.regular_user = UserFactory(username="hold_viewer")
        grant_all_global(self.regular_user)
        self.user_client = APIClient()
        self.user_client.force_authenticate(user=self.regular_user)

    def _create_document(
        self,
        *,
        title: str = "API contract",
        checksum: str,
    ) -> Document:
        return Document.objects.create(
            title=title,
            content="contract content",
            checksum=checksum,
            mime_type="application/pdf",
        )

    def test_admin_set_and_release_hold_via_api(self) -> None:
        document = self._create_document(checksum="api-hold-checksum-0010")

        response = self.admin_client.post(
            f"/api/documents/{document.pk}/legal_hold/",
            {"reason": "Litigation preservation order"},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)
        self.assertTrue(response.data["legal_hold"])
        self.assertEqual(
            response.data["legal_hold_reason"],
            "Litigation preservation order",
        )
        self.assertEqual(response.data["legal_hold_set_by"], self.admin.pk)
        self.assertIsNotNone(response.data["legal_hold_set_at"])
        self.assertIsNone(response.data["legal_hold_released_by"])

        stored = Document.global_objects.get(pk=document.pk)
        self.assertTrue(stored.legal_hold)
        self.assertEqual(stored.legal_hold_set_by_id, self.admin.pk)

        # DELETE releases the hold and records the releaser.
        response = self.admin_client.delete(
            f"/api/documents/{document.pk}/legal_hold/",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)
        self.assertFalse(response.data["legal_hold"])
        self.assertEqual(response.data["legal_hold_released_by"], self.admin.pk)
        self.assertIsNotNone(response.data["legal_hold_released_at"])
        # The reason is retained as the recorded basis of the hold.
        self.assertEqual(
            response.data["legal_hold_reason"],
            "Litigation preservation order",
        )

        stored = Document.global_objects.get(pk=document.pk)
        self.assertFalse(stored.legal_hold)
        self.assertEqual(stored.legal_hold_released_by_id, self.admin.pk)

        # The dedicated release action works as well after re-imposing.
        self.admin_client.post(
            f"/api/documents/{document.pk}/legal_hold/",
            {"reason": "Second hold"},
            format="json",
        )
        response = self.admin_client.post(
            f"/api/documents/{document.pk}/legal_hold/release/",
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)
        self.assertFalse(response.data["legal_hold"])
        self.assertEqual(response.data["legal_hold_released_by"], self.admin.pk)

    def test_set_hold_requires_non_empty_reason(self) -> None:
        document = self._create_document(checksum="api-hold-reason-0011")

        response = self.admin_client.post(
            f"/api/documents/{document.pk}/legal_hold/",
            {},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertIn("reason", response.data)

        response = self.admin_client.post(
            f"/api/documents/{document.pk}/legal_hold/",
            {"reason": "   "},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertFalse(Document.objects.get(pk=document.pk).legal_hold)

    def test_non_administrator_cannot_change_hold(self) -> None:
        document = self._create_document(checksum="api-hold-forbidden-0012")

        # A fully permissioned but non-staff user may not set or release holds.
        response = self.user_client.post(
            f"/api/documents/{document.pk}/legal_hold/",
            {"reason": "Should be rejected"},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

        response = self.user_client.delete(
            f"/api/documents/{document.pk}/legal_hold/",
        )
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

        response = self.user_client.post(
            f"/api/documents/{document.pk}/legal_hold/release/",
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

        stored = Document.global_objects.get(pk=document.pk)
        self.assertFalse(stored.legal_hold)
        self.assertIsNone(stored.legal_hold_set_by_id)

        # Anonymous callers are rejected as well.
        anonymous = APIClient()
        response = anonymous.post(
            f"/api/documents/{document.pk}/legal_hold/",
            {"reason": "nope"},
            format="json",
        )
        self.assertIn(
            response.status_code,
            (status.HTTP_401_UNAUTHORIZED, status.HTTP_403_FORBIDDEN),
        )

    def test_hold_fields_are_exposed_in_document_and_trash_serializers(self) -> None:
        active = self._create_document(
            title="Active held",
            checksum="api-serializer-active-0013",
        )
        self.admin_client.post(
            f"/api/documents/{active.pk}/legal_hold/",
            {"reason": "Active document preservation"},
            format="json",
        )

        response = self.admin_client.get(f"/api/documents/{active.pk}/")
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)
        self.assertTrue(response.data["legal_hold"])
        self.assertEqual(
            response.data["legal_hold_reason"],
            "Active document preservation",
        )
        self.assertEqual(response.data["legal_hold_set_by"], self.admin.pk)

        trashed = self._create_document(
            title="Trashed held",
            checksum="api-serializer-trash-0014",
        )
        trashed.delete()
        self.admin_client.post(
            f"/api/documents/{trashed.pk}/legal_hold/",
            {"reason": "Trashed contract preservation"},
            format="json",
        )

        response = self.admin_client.get("/api/trash/")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        by_id = {item["id"]: item for item in response.data["results"]}
        self.assertIn(trashed.pk, by_id)
        self.assertTrue(by_id[trashed.pk]["legal_hold"])
        self.assertEqual(
            by_id[trashed.pk]["legal_hold_reason"],
            "Trashed contract preservation",
        )

        # The legal_hold filter works on the active document list. The standard
        # document list uses the non-deleted manager, so the trashed row is
        # not part of this endpoint's results (it is covered by /api/trash/).
        response = self.admin_client.get("/api/documents/?legal_hold=true")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        ids = {item["id"] for item in response.data["results"]}
        self.assertIn(active.pk, ids)
        self.assertNotIn(trashed.pk, ids)

        response = self.admin_client.get("/api/documents/?legal_hold=false")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertNotIn(active.pk, {item["id"] for item in response.data["results"]})

    def test_manual_empty_trash_skips_held_and_reports_skip_count(self) -> None:
        held = self._create_document(
            title="Held contract",
            checksum="api-empty-held-0015",
        )
        unheld = self._create_document(
            title="Free contract",
            checksum="api-empty-free-0016",
        )
        held.delete()
        unheld.delete()

        response = self.admin_client.post(
            f"/api/documents/{held.pk}/legal_hold/",
            {"reason": "Preservation for manual empty test"},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)

        # Manual permanent deletion of both selected documents.
        response = self.admin_client.post(
            "/api/trash/",
            {"action": "empty", "documents": [held.pk, unheld.pk]},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)
        self.assertEqual(response.data["deleted_count"], 1)
        self.assertEqual(response.data["skipped_count"], 1)
        self.assertSetEqual(set(response.data["skipped_documents"]), {held.pk})

        self.assertTrue(Document.global_objects.filter(pk=held.pk).exists())
        self.assertFalse(Document.global_objects.filter(pk=unheld.pk).exists())

        # A second manual empty targeting only the held document reports the
        # skip and leaves it in the trash.
        response = self.admin_client.post(
            "/api/trash/",
            {"action": "empty", "documents": [held.pk]},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["deleted_count"], 0)
        self.assertEqual(response.data["skipped_count"], 1)
        self.assertTrue(Document.global_objects.filter(pk=held.pk).exists())

    def test_non_admin_empty_trash_cannot_bypass_hold(self) -> None:
        held = self._create_document(
            title="User held",
            checksum="api-user-empty-held-0017",
        )
        unheld = self._create_document(
            title="User free",
            checksum="api-user-empty-free-0018",
        )
        held.delete()
        unheld.delete()
        # Admin places the hold; the permissioned regular user triggers empty.
        self.admin_client.post(
            f"/api/documents/{held.pk}/legal_hold/",
            {"reason": "Court order"},
            format="json",
        )

        response = self.user_client.post(
            "/api/trash/",
            {"action": "empty", "documents": [held.pk, unheld.pk]},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)
        self.assertEqual(response.data["skipped_count"], 1)
        self.assertEqual(response.data["deleted_count"], 1)
        self.assertTrue(Document.global_objects.filter(pk=held.pk).exists())
        self.assertFalse(Document.global_objects.filter(pk=unheld.pk).exists())

    def test_restore_does_not_clear_legal_hold(self) -> None:
        document = self._create_document(
            title="Restore protected",
            checksum="api-restore-0019",
        )

        # Ordinary deletion moves the document to the trash.
        response = self.admin_client.delete(f"/api/documents/{document.pk}/")
        self.assertEqual(response.status_code, status.HTTP_204_NO_CONTENT)
        self.assertEqual(Document.objects.count(), 0)
        self.assertEqual(Document.deleted_objects.count(), 1)

        # The admin places a hold while the document is in the trash.
        response = self.admin_client.post(
            f"/api/documents/{document.pk}/legal_hold/",
            {"reason": "Must survive restore"},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)

        # Restoring through the existing trash action must not clear the hold.
        response = self.admin_client.post(
            "/api/trash/",
            {"action": "restore", "documents": [document.pk]},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)

        restored = Document.objects.get(pk=document.pk)
        self.assertIsNone(restored.deleted_at)
        self.assertTrue(restored.legal_hold)
        self.assertEqual(restored.legal_hold_reason, "Must survive restore")
        self.assertEqual(restored.legal_hold_set_by_id, self.admin.pk)

        response = self.admin_client.get(f"/api/documents/{document.pk}/")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertTrue(response.data["legal_hold"])
        self.assertEqual(response.data["legal_hold_reason"], "Must survive restore")

    def test_held_active_document_still_moves_to_trash_on_normal_delete(self) -> None:
        document = self._create_document(
            title="Held before deletion",
            checksum="api-hold-before-delete-0021",
        )
        response = self.admin_client.post(
            f"/api/documents/{document.pk}/legal_hold/",
            {"reason": "Preserve before the contract is deleted"},
            format="json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)

        # A legal hold must not interfere with the ordinary delete flow: the
        # document is still soft-deleted into the recycle bin.
        response = self.admin_client.delete(f"/api/documents/{document.pk}/")
        self.assertEqual(response.status_code, status.HTTP_204_NO_CONTENT)
        self.assertEqual(Document.objects.count(), 0)
        self.assertEqual(Document.deleted_objects.count(), 1)

        stored = Document.deleted_objects.get(pk=document.pk)
        self.assertTrue(stored.legal_hold)
        self.assertEqual(
            stored.legal_hold_reason,
            "Preserve before the contract is deleted",
        )

        # Permanent deletion is still blocked once it reaches cleanup.
        result = tasks.empty_trash(doc_ids=[document.pk])
        self.assertEqual(result["deleted_count"], 0)
        self.assertEqual(result["skipped_count"], 1)
        self.assertTrue(Document.global_objects.filter(pk=document.pk).exists())


class TestLegalHoldAdmin(DirectoriesMixin, TestCase):
    def test_admin_action_places_and_releases_hold_with_actor(self) -> None:
        admin = UserFactory(username="django_admin", superuser=True)
        admin.set_password("admin-password-123")
        admin.save()

        document = Document.objects.create(
            title="Admin action contract",
            content="content",
            checksum="admin-action-checksum-0020",
            mime_type="application/pdf",
        )
        document.delete()

        client = Client()
        client.force_login(admin)

        response = client.post(
            "/admin/documents/document/",
            {
                "action": "place_legal_hold",
                "_selected_action": [str(document.pk)],
                "index": "0",
            },
        )
        # The action runs and redirects back to the changelist.
        self.assertEqual(response.status_code, 302)

        stored = Document.global_objects.get(pk=document.pk)
        self.assertTrue(stored.legal_hold)
        self.assertEqual(stored.legal_hold_set_by_id, admin.pk)
        self.assertIn("Django admin", stored.legal_hold_reason)

        response = client.post(
            "/admin/documents/document/",
            {
                "action": "release_legal_hold",
                "_selected_action": [str(document.pk)],
                "index": "0",
            },
        )
        self.assertEqual(response.status_code, 302)

        stored = Document.global_objects.get(pk=document.pk)
        self.assertFalse(stored.legal_hold)
        self.assertEqual(stored.legal_hold_released_by_id, admin.pk)
        self.assertIsNotNone(stored.legal_hold_released_at)
