"""Tests for the atomic preview-and-confirm bulk metadata operation.

The flow under test is ``/api/documents/bulk_metadata_preview/`` followed by
``/api/documents/bulk_metadata_confirm/``. The centerpiece scenario proves
all-or-nothing semantics with three documents: between preview and confirm a
concurrent actor changes the tags of the first document and an administrator
revokes the editor's change permission on the third; the confirm must reject
the whole batch and leave every planned value unapplied.
"""

from __future__ import annotations

import json
import threading
from unittest import mock

from auditlog.models import LogEntry
from guardian.shortcuts import remove_perm
from rest_framework import status
from rest_framework.test import APITestCase
from rest_framework.test import APITransactionTestCase

from documents import bulk_edit
from documents import bulk_metadata
from documents.models import Correspondent
from documents.models import Document
from documents.models import DocumentType
from documents.models import StoragePath
from documents.models import Tag
from paperless_testing.dirs import DirectoriesMixin
from paperless_testing.factories import UserFactory
from paperless_testing.permissions import grant_global
from paperless_testing.permissions import grant_object

PREVIEW_URL = "/api/documents/bulk_metadata_preview/"
CONFIRM_URL = "/api/documents/bulk_metadata_confirm/"


def versions_from_preview(preview_data: dict) -> dict[str, str]:
    return {str(item["id"]): item["version"] for item in preview_data["documents"]}


class TestBulkMetadataPreviewConfirm(DirectoriesMixin, APITestCase):
    def setUp(self) -> None:
        super().setUp()

        self.admin = UserFactory(username="meta_admin", superuser=True)
        self.client.force_authenticate(user=self.admin)

        index_patcher = mock.patch("documents.bulk_metadata.bulk_update_documents")
        self.index_task = index_patcher.start()
        self.index_task.apply_async.return_value.id = "index-task-id"
        self.addCleanup(index_patcher.stop)

        self.dt_old = DocumentType.objects.create(name="Old Classification")
        self.dt_contract = DocumentType.objects.create(name="Contract Type")
        self.tag_legacy = Tag.objects.create(name="legacy")
        self.tag_contract = Tag.objects.create(name="contract")
        self.tag_other = Tag.objects.create(name="other-change")

        self.documents = []
        for index in range(3):
            doc = Document.objects.create(
                checksum=f"meta-contract-{index}",
                title=f"Contract {index + 1}",
                document_type=self.dt_old,
            )
            doc.tags.add(self.tag_legacy)
            self.documents.append(doc)

    def _change_payload(self) -> dict:
        return {
            "documents": [doc.pk for doc in self.documents],
            "changes": {
                "document_type": self.dt_contract.pk,
                "tags": {
                    "add": [self.tag_contract.pk],
                    "remove": [self.tag_legacy.pk],
                },
            },
        }

    def _post_preview(self, payload: dict):
        return self.client.post(
            PREVIEW_URL,
            data=json.dumps(payload),
            content_type="application/json",
        )

    def _post_confirm(self, payload: dict, versions: dict[str, str]):
        return self.client.post(
            CONFIRM_URL,
            data=json.dumps({**payload, "expected_versions": versions}),
            content_type="application/json",
        )

    def _assert_original_state(self, *, concurrent_doc_id: int | None = None) -> None:
        for doc in self.documents:
            doc.refresh_from_db()
            self.assertEqual(doc.document_type_id, self.dt_old.pk)
            tag_ids = set(doc.tags.values_list("id", flat=True))
            expected = {self.tag_legacy.pk}
            if doc.pk == concurrent_doc_id:
                expected.add(self.tag_other.pk)
            self.assertEqual(tag_ids, expected)
        self.assertFalse(
            Document.objects.filter(
                pk__in=[doc.pk for doc in self.documents],
                document_type=self.dt_contract,
            ).exists(),
        )
        self.assertFalse(
            Document.tags.through.objects.filter(
                document_id__in=[doc.pk for doc in self.documents],
                tag=self.tag_contract,
            ).exists(),
        )

    def test_preview_lists_old_new_values_and_permissions_without_writing(self) -> None:
        response = self._post_preview(self._change_payload())
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)

        data = response.json()
        self.assertEqual(
            data["summary"],
            {"document_count": 3, "changed_count": 3, "writable_count": 3},
        )
        self.assertEqual(
            [item["id"] for item in data["documents"]],
            [doc.pk for doc in self.documents],
        )

        versions: set[str] = set()
        for item, doc in zip(data["documents"], self.documents, strict=True):
            self.assertEqual(item["title"], doc.title)
            self.assertEqual(
                item["current"]["document_type"],
                {"id": self.dt_old.pk, "name": "Old Classification"},
            )
            self.assertEqual(
                [tag["id"] for tag in item["current"]["tags"]],
                [self.tag_legacy.pk],
            )
            self.assertEqual(
                item["proposed"]["document_type"],
                {"id": self.dt_contract.pk, "name": "Contract Type"},
            )
            self.assertEqual(
                [tag["id"] for tag in item["proposed"]["tags"]],
                [self.tag_contract.pk],
            )
            self.assertTrue(item["permission"]["can_change"])
            self.assertEqual(item["permission"]["reason"], "superuser")
            self.assertTrue(item["version"])
            versions.add(item["version"])

        # Every document gets its own token even when the planned change is identical.
        self.assertEqual(len(versions), 3)

        # Preview is read-only.
        self._assert_original_state()

    def test_confirm_commits_all_documents_with_audit_and_indexing(self) -> None:
        preview = self._post_preview(self._change_payload())
        self.assertEqual(preview.status_code, status.HTTP_200_OK, preview.content)
        versions = versions_from_preview(preview.json())
        preview_tokens = dict(versions)

        LogEntry.objects.all().delete()

        response = self._post_confirm(self._change_payload(), versions)
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)

        result = response.json()
        self.assertTrue(result["committed"])
        self.assertEqual(
            sorted(result["updated_document_ids"]),
            sorted(doc.pk for doc in self.documents),
        )
        self.assertEqual(result["task_id"], "index-task-id")
        self.assertEqual(len(result["documents"]), 3)

        # Follow-up indexing is scheduled once for the whole batch, after commit.
        self.index_task.apply_async.assert_called_once()
        dispatch_kwargs = self.index_task.apply_async.call_args.kwargs
        self.assertCountEqual(
            dispatch_kwargs["kwargs"]["document_ids"],
            [doc.pk for doc in self.documents],
        )

        for doc in self.documents:
            doc.refresh_from_db()
            self.assertEqual(doc.document_type_id, self.dt_contract.pk)
            self.assertEqual(
                list(doc.tags.values_list("id", flat=True)),
                [self.tag_contract.pk],
            )

            entries = list(LogEntry.objects.get_for_object(doc))
            self.assertEqual(len(entries), 1)
            self.assertEqual(
                entries[0].changes,
                {
                    "document_type": [self.dt_old.pk, self.dt_contract.pk],
                    "tags": [[self.tag_legacy.pk], [self.tag_contract.pk]],
                },
            )

        # The confirm response carries fresh revision tokens for the new state.
        for item in result["documents"]:
            self.assertNotEqual(item["version"], preview_tokens[str(item["id"])])
            self.assertEqual(
                [tag["id"] for tag in item["current"]["tags"]],
                [self.tag_contract.pk],
            )

    def test_confirm_rejects_concurrent_tag_change_and_writes_nothing(self) -> None:
        preview = self._post_preview(self._change_payload())
        versions = versions_from_preview(preview.json())

        # A concurrent actor edits the tags of the first document after preview.
        bulk_edit.modify_tags(
            [self.documents[0].pk],
            add_tags=[self.tag_other.pk],
            remove_tags=[],
            update_callback=lambda document_ids: None,
        )

        response = self._post_confirm(self._change_payload(), versions)
        self.assertEqual(response.status_code, status.HTTP_409_CONFLICT)
        errors = response.json()["errors"]
        version_blockers = [e for e in errors if e["code"] == "version_changed"]
        self.assertEqual(len(version_blockers), 1)
        self.assertEqual(version_blockers[0]["document_id"], self.documents[0].pk)

        # All-or-nothing: the planned classification/tag change landed nowhere,
        # while the external concurrent change on doc 1 is preserved.
        self._assert_original_state(concurrent_doc_id=self.documents[0].pk)
        self.index_task.apply_async.assert_not_called()

    def test_replaying_preview_tokens_after_commit_is_rejected(self) -> None:
        payload = self._change_payload()
        preview = self._post_preview(payload)
        versions = versions_from_preview(preview.json())

        first_confirm = self._post_confirm(payload, versions)
        self.assertEqual(
            first_confirm.status_code,
            status.HTTP_200_OK,
            first_confirm.content,
        )

        # Reusing the stale preview tokens must not apply the plan a second time.
        replay = self._post_confirm(payload, versions)
        self.assertEqual(replay.status_code, status.HTTP_409_CONFLICT)
        self.assertTrue(
            all(e["code"] == "version_changed" for e in replay.json()["errors"]),
        )

        for doc in self.documents:
            doc.refresh_from_db()
            self.assertEqual(doc.document_type_id, self.dt_contract.pk)
            self.assertEqual(
                list(doc.tags.values_list("id", flat=True)),
                [self.tag_contract.pk],
            )

    def test_confirm_supports_clearing_classification_and_setting_storage_path(
        self,
    ) -> None:
        corr_old = Correspondent.objects.create(name="Corr Old")
        path_old = StoragePath.objects.create(name="Path Old", path="old/{checksum}")
        path_new = StoragePath.objects.create(name="Path New", path="new/{checksum}")

        doc = self.documents[0]
        Document.objects.filter(pk=doc.pk).update(
            correspondent=corr_old,
            storage_path=path_old,
        )

        payload = {
            "documents": [doc.pk],
            "changes": {
                "document_type": None,
                "correspondent": None,
                "storage_path": path_new.pk,
            },
        }
        preview = self._post_preview(payload)
        self.assertEqual(preview.status_code, status.HTTP_200_OK, preview.content)
        item = preview.json()["documents"][0]
        self.assertEqual(
            item["current"]["correspondent"],
            {"id": corr_old.pk, "name": "Corr Old"},
        )
        self.assertIsNone(item["proposed"]["document_type"]["id"])
        self.assertIsNone(item["proposed"]["correspondent"]["id"])
        self.assertEqual(
            item["proposed"]["storage_path"],
            {"id": path_new.pk, "name": "Path New"},
        )

        response = self._post_confirm(payload, versions_from_preview(preview.json()))
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)

        doc.refresh_from_db()
        self.assertIsNone(doc.document_type_id)
        self.assertIsNone(doc.correspondent_id)
        self.assertEqual(doc.storage_path_id, path_new.pk)

    def test_tag_hierarchy_expansion_matches_legacy_modify_tags(self) -> None:
        parent = Tag.objects.create(name="Hierarchy Parent")
        child = Tag.objects.create(name="Hierarchy Child", tn_parent=parent)

        payload = {
            "documents": [self.documents[0].pk],
            "changes": {"tags": {"add": [child.pk], "remove": []}},
        }
        preview = self._post_preview(payload)
        self.assertEqual(preview.status_code, status.HTTP_200_OK, preview.content)
        proposed_ids = {
            tag["id"] for tag in preview.json()["documents"][0]["proposed"]["tags"]
        }
        self.assertEqual(proposed_ids, {self.tag_legacy.pk, parent.pk, child.pk})

        response = self._post_confirm(payload, versions_from_preview(preview.json()))
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)

        self.documents[0].refresh_from_db()
        self.assertEqual(
            set(self.documents[0].tags.values_list("id", flat=True)),
            {self.tag_legacy.pk, parent.pk, child.pk},
        )


class TestBulkMetadataValidationAndPermissions(DirectoriesMixin, APITestCase):
    def setUp(self) -> None:
        super().setUp()
        self.admin = UserFactory(username="validation_admin", superuser=True)
        self.client.force_authenticate(user=self.admin)

        self.doc_type = DocumentType.objects.create(name="Type")
        self.tag = Tag.objects.create(name="Tag")
        self.doc = Document.objects.create(checksum="validation-doc", title="V")

    def _preview(self, payload: dict):
        return self.client.post(
            PREVIEW_URL,
            data=json.dumps(payload),
            content_type="application/json",
        )

    def test_empty_changes_are_rejected(self) -> None:
        response = self._preview({"documents": [self.doc.pk], "changes": {}})
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_unknown_taxonomy_ids_are_rejected(self) -> None:
        response = self._preview(
            {
                "documents": [self.doc.pk],
                "changes": {"document_type": 999999},
            },
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

        response = self._preview(
            {
                "documents": [self.doc.pk],
                "changes": {"tags": {"add": [999999], "remove": []}},
            },
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_duplicate_document_ids_are_rejected(self) -> None:
        response = self._preview(
            {
                "documents": [self.doc.pk, self.doc.pk],
                "changes": {"document_type": self.doc_type.pk},
            },
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_confirm_requires_version_map_matching_document_set(self) -> None:
        preview = self._preview(
            {
                "documents": [self.doc.pk],
                "changes": {"document_type": self.doc_type.pk},
            },
        )
        self.assertEqual(preview.status_code, status.HTTP_200_OK, preview.content)
        token = preview.json()["documents"][0]["version"]

        # Missing expected_versions entirely.
        response = self.client.post(
            CONFIRM_URL,
            data=json.dumps(
                {
                    "documents": [self.doc.pk],
                    "changes": {"document_type": self.doc_type.pk},
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

        # Version map covers a different set of ids.
        response = self.client.post(
            CONFIRM_URL,
            data=json.dumps(
                {
                    "documents": [self.doc.pk],
                    "changes": {"document_type": self.doc_type.pk},
                    "expected_versions": {str(self.doc.pk): token, "999999": "x"},
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

        # A tampered token is a stale-version rejection, not a 500.
        response = self.client.post(
            CONFIRM_URL,
            data=json.dumps(
                {
                    "documents": [self.doc.pk],
                    "changes": {"document_type": self.doc_type.pk},
                    "expected_versions": {str(self.doc.pk): f"{token}-tampered"},
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_409_CONFLICT)
        self.doc.refresh_from_db()
        self.assertIsNone(self.doc.document_type_id)

    def test_preview_denies_documents_the_user_cannot_view(self) -> None:
        owner = UserFactory(username="doc_owner")
        outsider = UserFactory(username="outsider")
        private_doc = Document.objects.create(
            checksum="private-doc",
            title="Private",
            owner=owner,
        )
        self.client.force_authenticate(user=outsider)

        response = self._preview(
            {
                "documents": [private_doc.pk],
                "changes": {"document_type": self.doc_type.pk},
            },
        )
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)
        errors = response.json()["errors"]
        self.assertEqual(errors[0]["document_id"], private_doc.pk)
        self.assertEqual(errors[0]["code"], "permission_denied")


class TestBulkMetadataAtomicVerification(DirectoriesMixin, APITransactionTestCase):
    """The required three-document all-or-nothing verification."""

    def setUp(self) -> None:
        super().setUp()

        self.editor = UserFactory(username="contract_editor")
        grant_global(
            self.editor,
            "documents.view_document",
            "documents.change_document",
        )
        self.owner = UserFactory(username="contract_owner")

        self.dt_old = DocumentType.objects.create(name="Contract Template Old")
        self.dt_contract = DocumentType.objects.create(name="All Contracts")
        self.tag_legacy = Tag.objects.create(name="draft")
        self.tag_contract = Tag.objects.create(name="contract")
        self.tag_concurrent = Tag.objects.create(name="concurrent-tag-change")

        self.documents = []
        for index in range(3):
            doc = Document.objects.create(
                checksum=f"batch-contract-{index}",
                title=f"Contract batch item {index + 1}",
                owner=self.owner,
                document_type=self.dt_old,
            )
            doc.tags.add(self.tag_legacy)
            grant_object(self.editor, doc, "view_document", "change_document")
            self.documents.append(doc)

        self.client.force_authenticate(user=self.editor)

        index_patcher = mock.patch("documents.bulk_metadata.bulk_update_documents")
        self.index_task = index_patcher.start()
        self.index_task.apply_async.return_value.id = "index-task-id"
        self.addCleanup(index_patcher.stop)

    def _payload(self) -> dict:
        return {
            "documents": [doc.pk for doc in self.documents],
            "changes": {
                "document_type": self.dt_contract.pk,
                "tags": {
                    "add": [self.tag_contract.pk],
                    "remove": [self.tag_legacy.pk],
                },
            },
        }

    def _preview(self) -> tuple[dict, dict[str, str]]:
        response = self.client.post(
            PREVIEW_URL,
            data=json.dumps(self._payload()),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)
        data = response.json()
        self.assertTrue(
            all(item["permission"]["can_change"] for item in data["documents"]),
        )
        return data, versions_from_preview(data)

    def test_authorized_editor_commits_all_three_documents(self) -> None:
        _, versions = self._preview()

        response = self.client.post(
            CONFIRM_URL,
            data=json.dumps({**self._payload(), "expected_versions": versions}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK, response.content)
        self.assertTrue(response.json()["committed"])

        writable = bulk_metadata._writable_document_ids(self.editor)
        self.assertEqual(set(writable), {doc.pk for doc in self.documents})

        for doc in self.documents:
            doc.refresh_from_db()
            self.assertEqual(doc.document_type_id, self.dt_contract.pk)
            self.assertEqual(
                list(doc.tags.values_list("id", flat=True)),
                [self.tag_contract.pk],
            )

    def test_concurrent_tag_change_and_permission_revocation_roll_back_whole_batch(
        self,
    ) -> None:
        _, versions = self._preview()

        # Simulate a concurrent actor modifying tags on document 1 while the
        # preview confirmation is pending. It runs on its own connection, as
        # a separate worker/request would.
        thread_error: list[Exception] = []

        def concurrent_tag_change() -> None:
            from django.db import connections

            try:
                bulk_edit.modify_tags(
                    [self.documents[0].pk],
                    add_tags=[self.tag_concurrent.pk],
                    remove_tags=[],
                    update_callback=lambda document_ids: None,
                )
            except Exception as exc:  # pragma: no cover - surfaced by the test
                thread_error.append(exc)
            finally:
                # The worker thread owns its own Django connection(s); close
                # them so the SQLite handle is released deterministically.
                connections.close_all()

        worker = threading.Thread(
            target=concurrent_tag_change,
            name="concurrent-bulk-tag-edit",
        )
        worker.start()
        worker.join(timeout=30)
        self.assertFalse(worker.is_alive(), "concurrent tag thread did not finish")
        if thread_error:
            raise thread_error[0]

        # Release the main thread's test connection too; Django reconnects on
        # the next query. The worker closed its own thread-local connections.
        from django.db import connections

        connections.close_all()

        # An administrator revokes the editor's change permission on document 3.
        remove_perm("change_document", self.editor, self.documents[2])

        # The permission gate itself now excludes document 3 but keeps 1 and 2.
        writable = bulk_metadata._writable_document_ids(self.editor)
        self.assertIn(self.documents[0].pk, writable)
        self.assertIn(self.documents[1].pk, writable)
        self.assertNotIn(self.documents[2].pk, writable)

        response = self.client.post(
            CONFIRM_URL,
            data=json.dumps({**self._payload(), "expected_versions": versions}),
            content_type="application/json",
        )

        # Permission failure takes the 403 mapping; the stale-version blocker
        # for document 1 is reported alongside it.
        self.assertEqual(
            response.status_code,
            status.HTTP_403_FORBIDDEN,
            response.content,
        )
        errors = response.json()["errors"]
        blocker_pairs = {(e["document_id"], e["code"]) for e in errors}
        self.assertIn((self.documents[0].pk, "version_changed"), blocker_pairs)
        self.assertIn((self.documents[2].pk, "permission_denied"), blocker_pairs)
        self.assertTrue(
            all(e["code"] != "set_mismatch" for e in errors),
        )

        # --- All-or-nothing verification -----------------------------------
        # Document 1 keeps the concurrent tag change but none of the planned
        # classification/tag changes were applied anywhere.
        doc1 = Document.objects.get(pk=self.documents[0].pk)
        self.assertEqual(doc1.document_type_id, self.dt_old.pk)
        self.assertCountEqual(
            doc1.tags.values_list("id", flat=True),
            [self.tag_legacy.pk, self.tag_concurrent.pk],
        )

        for doc in self.documents[1:]:
            refreshed = Document.objects.get(pk=doc.pk)
            self.assertEqual(refreshed.document_type_id, self.dt_old.pk)
            self.assertCountEqual(
                refreshed.tags.values_list("id", flat=True),
                [self.tag_legacy.pk],
            )

        self.assertFalse(
            Document.objects.filter(
                pk__in=[doc.pk for doc in self.documents],
                document_type=self.dt_contract,
            ).exists(),
        )
        self.assertFalse(
            Document.tags.through.objects.filter(
                document_id__in=[doc.pk for doc in self.documents],
                tag=self.tag_contract,
            ).exists(),
        )
        self.index_task.apply_async.assert_not_called()
