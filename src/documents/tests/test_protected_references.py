from __future__ import annotations

import threading

from django.db import close_old_connections
from django.test import override_settings
from django.test.testcases import skipUnlessDBFeature
from rest_framework import status
from rest_framework.test import APITestCase

from documents.models import CustomField
from documents.models import CustomFieldInstance
from documents.models import Document
from documents.protected_references import ProtectedDocumentLinkError
from documents.protected_references import get_protected_references
from documents.protected_references import pending_document_deletion
from documents.tasks import empty_trash
from paperless_testing.dirs import DirectoriesMixin
from paperless_testing.factories import UserFactory


class ProtectedReferencesTestBase(DirectoriesMixin, APITestCase):
    def setUp(self) -> None:
        super().setUp()
        self.user = UserFactory(username="temp_admin", superuser=True)
        self.client.force_authenticate(user=self.user)

        self.protected_field = CustomField.objects.create(
            name="Protected Links",
            data_type=CustomField.FieldDataType.DOCUMENTLINK,
            extra_data={"protected_references": True},
        )
        self.normal_field = CustomField.objects.create(
            name="Normal Links",
            data_type=CustomField.FieldDataType.DOCUMENTLINK,
        )

        self.doc_a = Document.objects.create(
            title="A",
            content="a",
            checksum="a",
            mime_type="application/pdf",
        )
        self.doc_b = Document.objects.create(
            title="B",
            content="b",
            checksum="b",
            mime_type="application/pdf",
        )
        self.doc_c = Document.objects.create(
            title="C",
            content="c",
            checksum="c",
            mime_type="application/pdf",
        )

    def _set_link(
        self,
        source: Document,
        field: CustomField,
        targets: list[int],
    ) -> None:
        resp = self.client.patch(
            f"/api/documents/{source.pk}/",
            data={
                "custom_fields": [
                    {"field": field.id, "value": targets},
                ],
            },
            format="json",
        )
        self.assertEqual(
            resp.status_code,
            status.HTTP_200_OK,
            resp.content,
        )


class TestProtectedReferenceFieldConfig(ProtectedReferencesTestBase):
    def test_protected_flag_persisted_and_exposed(self) -> None:
        """
        GIVEN: an administrator creates a document link field
        WHEN: the protected_references flag is provided
        THEN: it is persisted in extra_data and readable through the model
        """
        field = CustomField.objects.get(pk=self.protected_field.pk)
        self.assertTrue(field.protected_references)
        self.assertFalse(self.normal_field.protected_references)

        resp = self.client.get(f"/api/custom_fields/{field.pk}/")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertTrue(resp.data["extra_data"]["protected_references"])

    def test_protected_flag_rejected_when_not_boolean(self) -> None:
        """
        GIVEN: a document link field
        WHEN: protected_references is sent with a non-boolean value
        THEN: the API rejects it with a 400
        """
        resp = self.client.post(
            "/api/custom_fields/",
            data={
                "name": "Bad flag",
                "data_type": CustomField.FieldDataType.DOCUMENTLINK,
                "extra_data": {"protected_references": "yes"},
            },
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)

    def test_protected_flag_ignored_on_non_doclink_fields(self) -> None:
        """
        GIVEN: a non-document-link field type
        WHEN: protected_references is included in extra_data
        THEN: the field is created without the flag
        """
        resp = self.client.post(
            "/api/custom_fields/",
            data={
                "name": "Plain string",
                "data_type": CustomField.FieldDataType.STRING,
                "extra_data": {"protected_references": True},
            },
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_201_CREATED)
        field = CustomField.objects.get(pk=resp.data["id"])
        self.assertNotIn("protected_references", field.extra_data or {})

    def test_flag_toggleable_on_existing_doclink_field(self) -> None:
        """
        GIVEN: a normal document link field
        WHEN: it is patched to enable protection
        THEN: subsequent deletions are protected
        """
        self._set_link(self.doc_a, self.normal_field, [self.doc_b.pk])
        # Not protected yet: soft deletion of B is allowed.
        self.doc_b.delete()
        self.doc_b.restore(strict=False)

        resp = self.client.patch(
            f"/api/custom_fields/{self.normal_field.pk}/",
            data={"extra_data": {"protected_references": True}},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertTrue(
            CustomField.objects.get(pk=self.normal_field.pk).protected_references,
        )

        resp = self.client.delete(f"/api/documents/{self.doc_b.pk}/")
        self.assertEqual(resp.status_code, status.HTTP_409_CONFLICT)
        self.assertTrue(
            Document.objects.filter(pk=self.doc_b.pk).exists(),
        )


class TestProtectedReferencesDeletion(ProtectedReferencesTestBase):
    def test_single_delete_blocked_with_reference_list(self) -> None:
        """
        GIVEN: A -> B and C -> B through a protected field
        WHEN: B is deleted through the single-document API
        THEN: deletion is rejected with 409 and both referencing sources
        """
        self._set_link(self.doc_a, self.protected_field, [self.doc_b.pk])
        self._set_link(self.doc_c, self.protected_field, [self.doc_b.pk])

        resp = self.client.delete(f"/api/documents/{self.doc_b.pk}/")
        self.assertEqual(resp.status_code, status.HTTP_409_CONFLICT)
        payload = resp.json()
        self.assertIn("references", payload)

        sources = {entry["source_document"] for entry in payload["references"]}
        self.assertEqual(sources, {self.doc_a.pk, self.doc_c.pk})
        for entry in payload["references"]:
            self.assertEqual(entry["field"], self.protected_field.pk)
            self.assertEqual(entry["referenced_documents"], [self.doc_b.pk])

        # The document was not moved to the trash.
        self.assertTrue(Document.objects.filter(pk=self.doc_b.pk).exists())
        self.assertEqual(Document.deleted_objects.count(), 0)

    def test_normal_link_field_keeps_legacy_behavior(self) -> None:
        """
        GIVEN: A -> B through a normal, non-protected link field
        WHEN: B is soft-deleted and then hard-deleted
        THEN: both deletions succeed and A keeps its (now dangling) link value
        """
        self._set_link(self.doc_a, self.normal_field, [self.doc_b.pk])

        resp = self.client.delete(f"/api/documents/{self.doc_b.pk}/")
        self.assertEqual(resp.status_code, status.HTTP_204_NO_CONTENT)
        self.assertEqual(Document.objects.count(), 2)

        resp = self.client.post(
            "/api/trash/",
            {"action": "empty", "documents": [self.doc_b.pk]},
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertFalse(
            Document.global_objects.filter(pk=self.doc_b.pk).exists(),
        )

        instance = self.doc_a.custom_fields.get(field=self.normal_field)
        self.assertEqual(instance.value, [self.doc_b.pk])

    @override_settings(CELERY_TASK_ALWAYS_EAGER=True)
    def test_bulk_delete_blocked_then_allowed_after_unlink(self) -> None:
        """
        GIVEN: A -> B and C -> B through a protected field
        WHEN: B is bulk-deleted, then the links are removed and it is retried
        THEN: the first request returns 409; after unlinking the delete succeeds
        """
        self._set_link(self.doc_a, self.protected_field, [self.doc_b.pk])
        self._set_link(self.doc_c, self.protected_field, [self.doc_b.pk])

        resp = self.client.post(
            "/api/documents/delete/",
            data={"documents": [self.doc_b.pk]},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_409_CONFLICT)
        self.assertTrue(Document.objects.filter(pk=self.doc_b.pk).exists())

        # Remove both incoming references (removing one side also clears the
        # symmetrical back-link), then re-point C at A instead.
        self._set_link(self.doc_a, self.protected_field, [])
        self._set_link(self.doc_c, self.protected_field, [self.doc_a.pk])

        self.assertEqual(get_protected_references([self.doc_b.pk]), [])

        resp = self.client.post(
            "/api/documents/delete/",
            data={"documents": [self.doc_b.pk]},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertFalse(Document.objects.filter(pk=self.doc_b.pk).exists())
        self.assertTrue(
            Document.deleted_objects.filter(pk=self.doc_b.pk).exists(),
        )

        # C's re-pointed link is intact.
        self.assertEqual(
            self.doc_c.custom_fields.get(field=self.protected_field).value,
            [self.doc_a.pk],
        )

    @override_settings(CELERY_TASK_ALWAYS_EAGER=True)
    def test_bulk_delete_skips_references_within_the_batch(self) -> None:
        """
        GIVEN: A -> B through a protected field
        WHEN: A and B are deleted together in one bulk operation
        THEN: the internal reference does not block the batch
        """
        self._set_link(self.doc_a, self.protected_field, [self.doc_b.pk])

        with pending_document_deletion([self.doc_a.pk, self.doc_b.pk]):
            self.assertEqual(
                get_protected_references([self.doc_a.pk, self.doc_b.pk]),
                [],
            )

        resp = self.client.post(
            "/api/documents/delete/",
            data={"documents": [self.doc_a.pk, self.doc_b.pk]},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(Document.objects.count(), 1)

    @override_settings(CELERY_TASK_ALWAYS_EAGER=True)
    @override_settings(CELERY_TASK_ALWAYS_EAGER=True)
    def test_trash_empty_blocked_with_references_and_succeeds_after_unlink(
        self,
    ) -> None:
        """
        GIVEN: B is in the trash and A still references it via a protected field
        WHEN: the trash is emptied for B, then the link is removed and retried
        THEN: the first attempt returns 409 and B stays; the second hard-deletes B
        """
        self._set_link(self.doc_a, self.protected_field, [self.doc_b.pk])
        # Batch-delete A and B together (mutual links do not block), then
        # restore A so B alone stays in the trash, still referenced.
        resp = self.client.post(
            "/api/documents/delete/",
            data={"documents": [self.doc_a.pk, self.doc_b.pk]},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        # Refresh the in-memory instance so restore() sees the soft-deleted
        # state written by the async task and cascades the restore correctly.
        self.doc_a.refresh_from_db()
        self.doc_a.restore(strict=False)

        resp = self.client.post(
            "/api/trash/",
            {"action": "empty", "documents": [self.doc_b.pk]},
        )
        self.assertEqual(resp.status_code, status.HTTP_409_CONFLICT)
        self.assertTrue(
            Document.global_objects.filter(pk=self.doc_b.pk).exists(),
        )

        # A remains live while B is in the trash; drop the reference.
        self._set_link(self.doc_a, self.protected_field, [])

        resp = self.client.post(
            "/api/trash/",
            {"action": "empty", "documents": [self.doc_b.pk]},
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertFalse(
            Document.global_objects.filter(pk=self.doc_b.pk).exists(),
        )

    @override_settings(CELERY_TASK_ALWAYS_EAGER=True)
    def test_scheduled_empty_trash_skips_protected_documents(self) -> None:
        """
        GIVEN: B in the trash, still referenced by a live A through a
               protected field, alongside an unrelated C also in the trash
        WHEN: the scheduled empty_trash task runs without explicit ids
        THEN: C is hard-deleted but B is retained and the run does not fail

        B reaches the trash through a batch delete together with A (mutual
        references inside one batch do not block); A is then restored while B
        stays, recreating a live protected reference to a trashed document.
        """
        self._set_link(self.doc_a, self.protected_field, [self.doc_b.pk])

        # Delete A and B together: their mutual link does not block the batch.
        resp = self.client.post(
            "/api/documents/delete/",
            data={"documents": [self.doc_a.pk, self.doc_b.pk]},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        # Restore A only; B remains in the trash and is still referenced.
        self.doc_a.refresh_from_db()
        self.doc_a.restore(strict=False)
        self.doc_c.delete()

        # Age the trashed documents past the retention window so the
        # scheduled task selects them.
        from datetime import timedelta

        from django.utils import timezone as dj_timezone

        expired = dj_timezone.now() - timedelta(days=31)
        Document.deleted_objects.filter(
            pk__in=[self.doc_b.pk, self.doc_c.pk],
        ).update(deleted_at=expired)

        empty_trash()

        self.assertTrue(
            Document.global_objects.filter(pk=self.doc_b.pk).exists(),
        )
        self.assertFalse(
            Document.global_objects.filter(pk=self.doc_c.pk).exists(),
        )

    @override_settings(CELERY_TASK_ALWAYS_EAGER=True)
    def test_scheduled_empty_trash_deletes_once_reference_gone(self) -> None:
        """
        GIVEN: B in the trash, previously blocked by a protected reference
        WHEN: the reference is removed and the scheduled task runs again
        THEN: B is hard-deleted
        """
        self._set_link(self.doc_a, self.protected_field, [self.doc_b.pk])
        resp = self.client.post(
            "/api/documents/delete/",
            data={"documents": [self.doc_a.pk, self.doc_b.pk]},
            format="json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.doc_a.refresh_from_db()
        self.doc_a.restore(strict=False)

        from datetime import timedelta

        from django.utils import timezone as dj_timezone

        Document.deleted_objects.filter(pk=self.doc_b.pk).update(
            deleted_at=dj_timezone.now() - timedelta(days=31),
        )

        empty_trash()
        self.assertTrue(
            Document.global_objects.filter(pk=self.doc_b.pk).exists(),
        )

        self._set_link(self.doc_a, self.protected_field, [])
        empty_trash()
        self.assertFalse(
            Document.global_objects.filter(pk=self.doc_b.pk).exists(),
        )

    def test_pre_delete_receiver_blocks_direct_model_delete(self) -> None:
        """
        GIVEN: A -> B through a protected field
        WHEN: B.delete() is invoked directly, bypassing the API
        THEN: the pre_delete receiver raises and nothing is soft-deleted
        """
        self._set_link(self.doc_a, self.protected_field, [self.doc_b.pk])
        with self.assertRaises(ProtectedDocumentLinkError):
            self.doc_b.delete()
        self.assertTrue(Document.objects.filter(pk=self.doc_b.pk).exists())

    def test_workflow_move_to_trash_respects_protection(self) -> None:
        """
        GIVEN: A -> B through a protected field
        WHEN: a workflow move-to-trash action runs on B
        THEN: the same guard blocks it and B stays out of the trash
        """
        from documents.models import WorkflowAction
        from documents.workflows.actions import execute_move_to_trash_action

        self._set_link(self.doc_a, self.protected_field, [self.doc_b.pk])
        action = WorkflowAction()
        with self.assertRaises(ProtectedDocumentLinkError):
            execute_move_to_trash_action(action, self.doc_b, None)
        self.assertTrue(Document.objects.filter(pk=self.doc_b.pk).exists())
        self.assertEqual(Document.deleted_objects.count(), 0)

    def test_queryset_soft_delete_respects_protection(self) -> None:
        """
        GIVEN: A -> B through a protected field
        WHEN: a queryset soft-delete includes B
        THEN: the per-instance pre_delete guard blocks it
        """
        self._set_link(self.doc_a, self.protected_field, [self.doc_b.pk])
        with self.assertRaises(ProtectedDocumentLinkError):
            Document.objects.filter(pk=self.doc_b.pk).delete()
        self.assertTrue(Document.objects.filter(pk=self.doc_b.pk).exists())

    def test_pre_delete_receiver_skipped_under_guarded_batch(self) -> None:
        """
        GIVEN: a batch deletion wrapped in the guarded context, which has
               already validated the whole document set under locks
        WHEN: the per-instance pre_delete receiver fires during the delete
        THEN: it skips its own redundant reference query
        """
        from unittest import mock

        from documents.protected_references import guarded_batch_deletion

        with mock.patch(
            "documents.protected_references.assert_no_protected_references",
        ) as mocked_assert:
            with guarded_batch_deletion([self.doc_a.pk]):
                self.doc_a.delete()
            mocked_assert.assert_not_called()

    def _set_links(
        self,
        source: Document,
        values: list[tuple[CustomField, list[int]]],
    ) -> None:
        """
        Replace all of the source document's custom field values at once.
        A PATCH carries the full desired field set, so every field the
        document should keep has to be included in the same request.
        """
        resp = self.client.patch(
            f"/api/documents/{source.pk}/",
            data={
                "custom_fields": [
                    {"field": field.id, "value": targets} for field, targets in values
                ],
            },
            format="json",
        )
        self.assertEqual(
            resp.status_code,
            status.HTTP_200_OK,
            resp.content,
        )

    def test_reference_collection_contents(self) -> None:
        """
        GIVEN: A -> B via the protected field and A -> B via a normal field
        WHEN: the protected references of B are collected
        THEN: only the protected field contributes an entry
        """
        self._set_links(
            self.doc_a,
            [
                (self.protected_field, [self.doc_b.pk]),
                (self.normal_field, [self.doc_b.pk]),
            ],
        )

        references = get_protected_references([self.doc_b.pk])
        self.assertEqual(len(references), 1)
        self.assertEqual(references[0]["source_document"], self.doc_a.pk)
        self.assertEqual(references[0]["field"], self.protected_field.pk)
        self.assertEqual(
            references[0]["referenced_documents"],
            [self.doc_b.pk],
        )

    def test_multiple_targets_reported_per_source(self) -> None:
        """
        GIVEN: A references both B and C through one protected field
        WHEN: B and C are deleted together
        THEN: one entry reports both referenced documents
        """
        self._set_link(
            self.doc_a,
            self.protected_field,
            [self.doc_b.pk, self.doc_c.pk],
        )
        references = get_protected_references([self.doc_b.pk, self.doc_c.pk])
        self.assertEqual(len(references), 1)
        self.assertEqual(
            references[0]["referenced_documents"],
            [self.doc_b.pk, self.doc_c.pk],
        )


class TestProtectedReferencesConcurrency(ProtectedReferencesTestBase):
    def test_writer_revalidates_target_after_locking(self) -> None:
        """
        GIVEN: a document link write whose target disappears after validation
        WHEN: the target existence is re-checked inside the lock
        THEN: a ValidationError is raised instead of writing a dangling link
        """
        from rest_framework import serializers as drf_serializers

        from documents.protected_references import lock_documents_for_doclink_write
        from documents.protected_references import validate_doclink_targets_exist

        with lock_documents_for_doclink_write([self.doc_a.pk, self.doc_b.pk]):
            self.doc_b.hard_delete()
            with self.assertRaises(drf_serializers.ValidationError):
                validate_doclink_targets_exist([self.doc_b.pk])

    def test_write_lock_returns_only_existing_documents(self) -> None:
        """
        GIVEN: a link write that includes a non-existent target id
        WHEN: the documents are locked for the write
        THEN: only existing ids are returned, sorted deterministically
        """
        from documents.protected_references import lock_documents_for_doclink_write

        missing_id = max(self.doc_a.pk, self.doc_b.pk, self.doc_c.pk) + 999
        with lock_documents_for_doclink_write(
            [self.doc_c.pk, missing_id, self.doc_a.pk, self.doc_b.pk],
        ) as locked:
            self.assertEqual(
                locked,
                sorted([self.doc_a.pk, self.doc_b.pk, self.doc_c.pk]),
            )

    def test_write_through_serializer_blocks_dangling_target(self) -> None:
        """
        GIVEN: a protected link field write targeting B
        WHEN: B is hard-deleted between the serializer's initial validation and
              the locked re-validation
        THEN: the write fails and no instance referencing B is created
        """
        from documents.protected_references import lock_documents_for_doclink_write

        # Hold the write lock and remove the target inside it, exactly the
        # window in which a racing delete would commit.
        with lock_documents_for_doclink_write([self.doc_a.pk, self.doc_b.pk]):
            self.doc_b.hard_delete()
            resp = self.client.patch(
                f"/api/documents/{self.doc_a.pk}/",
                data={
                    "custom_fields": [
                        {"field": self.protected_field.id, "value": [self.doc_b.pk]},
                    ],
                },
                format="json",
            )
            self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)

        self.assertFalse(
            CustomFieldInstance.objects.filter(
                document=self.doc_a,
                field=self.protected_field,
            ).exists(),
        )

    def test_hard_delete_rechecks_inside_lock(self) -> None:
        """
        GIVEN: B is in the trash while A still references it through a
               protected field
        WHEN: the trash is emptied for B
        THEN: the in-transaction re-check aborts the hard delete and B survives
              (empty_trash logs rather than re-raising, like any task error)
        """
        from django.utils import timezone as dj_timezone

        self._set_link(self.doc_a, self.protected_field, [self.doc_b.pk])
        # Place B directly in the trash (bypassing the soft-delete receiver,
        # which would itself block while the live reference exists).
        Document.objects.filter(pk=self.doc_b.pk).update(
            deleted_at=dj_timezone.now(),
        )

        empty_trash(doc_ids=[self.doc_b.pk])
        self.assertTrue(
            Document.global_objects.filter(pk=self.doc_b.pk).exists(),
        )
        self.assertEqual(
            CustomFieldInstance.objects.get(
                document=self.doc_a,
                field=self.protected_field,
            ).value,
            [self.doc_b.pk],
        )

    @skipUnlessDBFeature("has_select_for_update")
    def test_concurrent_reference_cannot_outlive_hard_delete(self) -> None:
        """
        GIVEN: B is about to be hard-deleted from the trash
        WHEN: another thread concurrently adds a protected A -> B link
        THEN: row locking serializes the transactions and no protected
              reference ever points at a hard-deleted document

        Only runs on databases with real row-level locks (PostgreSQL/MySQL);
        SQLite serializes writes with a database-level lock instead.
        """
        self.doc_b.delete()
        barrier = threading.Barrier(2, timeout=15)
        outcomes: dict[str, str] = {}

        def add_reference() -> None:
            close_old_connections()
            try:
                from documents.protected_references import (
                    lock_documents_for_doclink_write,
                )
                from documents.protected_references import (
                    validate_doclink_targets_exist,
                )

                with lock_documents_for_doclink_write(
                    [self.doc_a.pk, self.doc_b.pk],
                ):
                    barrier.wait()
                    try:
                        validate_doclink_targets_exist([self.doc_b.pk])
                        CustomFieldInstance.objects.create(
                            document=self.doc_a,
                            field=self.protected_field,
                            value_document_ids=[self.doc_b.pk],
                        )
                        outcomes["writer"] = "created"
                    except Exception as e:
                        outcomes["writer"] = f"blocked:{type(e).__name__}"
            except Exception as e:
                outcomes["writer"] = f"error:{e!s}"
            finally:
                close_old_connections()

        def hard_delete() -> None:
            close_old_connections()
            try:
                barrier.wait()
                empty_trash(doc_ids=[self.doc_b.pk])
                outcomes["deleter"] = "deleted"
            except Exception as e:
                outcomes["deleter"] = f"error:{e!s}"
            finally:
                close_old_connections()

        writer = threading.Thread(target=add_reference)
        deleter = threading.Thread(target=hard_delete)
        writer.start()
        deleter.start()
        writer.join(timeout=30)
        deleter.join(timeout=30)
        self.assertFalse(writer.is_alive())
        self.assertFalse(deleter.is_alive())

        b_still_exists = Document.global_objects.filter(pk=self.doc_b.pk).exists()
        reference = CustomFieldInstance.objects.filter(
            document=self.doc_a,
            field=self.protected_field,
        ).first()

        if b_still_exists:
            # The writer committed first: the delete was blocked and the
            # reference is valid because B still exists.
            self.assertEqual(outcomes.get("writer"), "created")
            self.assertIsNotNone(reference)
            self.assertEqual(reference.value, [self.doc_b.pk])
        else:
            # The delete committed first: no protected reference may survive.
            self.assertEqual(outcomes.get("deleter"), "deleted")
            if reference is not None:
                self.assertNotIn(self.doc_b.pk, reference.value)
