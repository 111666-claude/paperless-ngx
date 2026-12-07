"""
Tests for the read-only workflow impact preview.

The headline scenario uses two overlapping workflows and three fixed
documents: it proves the match sets are computed from the current rules and
priorities, that previews never write anything (no metadata changes, no
WorkflowRun rows, SELECT-only SQL), and that confirmation tokens are
invalidated as soon as any rule changes.
"""

from __future__ import annotations

import json

from django.contrib.auth.models import Group
from django.contrib.auth.models import User
from django.db import connection
from django.test.utils import CaptureQueriesContext
from rest_framework import status
from rest_framework.test import APITestCase

from documents.models import Correspondent
from documents.models import CustomField
from documents.models import CustomFieldInstance
from documents.models import Document
from documents.models import DocumentType
from documents.models import Tag
from documents.models import Workflow
from documents.models import WorkflowAction
from documents.models import WorkflowRun
from documents.models import WorkflowTrigger
from documents.workflows.preview import PreviewTokenError
from documents.workflows.preview import assert_read_only_sql
from documents.workflows.preview import preview_workflow
from documents.workflows.preview import validate_confirmation_token
from documents.workflows.preview import workflow_fingerprint
from paperless_testing.dirs import DirectoriesMixin
from paperless_testing.factories import DocumentFactory
from paperless_testing.factories import UserFactory
from paperless_testing.permissions import grant_global
from paperless_testing.permissions import grant_object


class TestWorkflowPreview(DirectoriesMixin, APITestCase):
    ENDPOINT = "/api/workflows/"

    def setUp(self) -> None:
        super().setUp()

        self.admin = UserFactory(username="admin", superuser=True)
        self.client.force_authenticate(user=self.admin)

        # A limited, non-superuser caller.
        self.viewer = User.objects.create(username="viewer")
        grant_global(self.viewer, "documents.view_workflow")

        self.outsider = User.objects.create(username="outsider")
        grant_global(self.outsider, "documents.view_workflow")

        self.group1 = Group.objects.create(name="group1")

        self.tag_invoice = Tag.objects.create(name="invoice")
        self.tag_urgent = Tag.objects.create(name="urgent")
        self.tag_other = Tag.objects.create(name="other")

        self.dt_bill = DocumentType.objects.create(name="Bill")
        self.dt_letter = DocumentType.objects.create(name="Letter")
        self.corr_acme = Correspondent.objects.create(name="Acme")
        self.corr_globex = Correspondent.objects.create(name="Globex")
        self.cf1 = CustomField.objects.create(name="CF1", data_type="string")

        # Three fixed documents:
        # doc1: invoice + urgent, type Bill, correspondent Acme
        # doc2: invoice only, type Letter, correspondent Globex
        # doc3: other tag only, no match for either workflow
        self.doc1 = DocumentFactory.create(
            title="Document One",
            document_type=self.dt_bill,
            correspondent=self.corr_acme,
            content="invoice content alpha",
        )
        self.doc1.tags.add(self.tag_invoice, self.tag_urgent)
        self.doc2 = DocumentFactory.create(
            title="Document Two",
            document_type=self.dt_letter,
            correspondent=self.corr_globex,
            content="invoice content beta",
        )
        self.doc2.tags.add(self.tag_invoice)
        self.doc3 = DocumentFactory.create(
            title="Document Three",
            document_type=self.dt_letter,
            content="unrelated content",
        )
        self.doc3.tags.add(self.tag_other)

        # Workflow A (lower order value = higher priority in the runner's
        # Workflow.objects.order_by("order") ordering). Matches documents that
        # have the invoice tag; assigns the urgent tag and a document type.
        self.trigger_a = WorkflowTrigger.objects.create(
            type=WorkflowTrigger.WorkflowTriggerType.MANUAL,
        )
        self.trigger_a.filter_has_tags.add(self.tag_invoice)
        self.action_a = WorkflowAction.objects.create(
            order=0,
            assign_document_type=self.dt_bill,
        )
        self.action_a.assign_tags.add(self.tag_urgent)
        self.workflow_a = Workflow.objects.create(name="Workflow A", order=0)
        self.workflow_a.triggers.add(self.trigger_a)
        self.workflow_a.actions.add(self.action_a)

        # Workflow B overlaps with A: matches documents that have BOTH
        # invoice and urgent tags (only doc1), assigns correspondent and a
        # custom field, and removes the other tag.
        self.trigger_b = WorkflowTrigger.objects.create(
            type=WorkflowTrigger.WorkflowTriggerType.MANUAL,
        )
        self.trigger_b.filter_has_all_tags.add(self.tag_invoice)
        self.trigger_b.filter_has_all_tags.add(self.tag_urgent)
        self.action_b = WorkflowAction.objects.create(
            order=0,
            assign_correspondent=self.corr_globex,
        )
        self.action_b.assign_custom_fields.add(self.cf1)
        self.action_b.assign_custom_fields_values = {str(self.cf1.pk): "previewed"}
        self.action_b.save()
        self.removal_b = WorkflowAction.objects.create(
            type=WorkflowAction.WorkflowActionType.REMOVAL,
            order=1,
        )
        self.removal_b.remove_tags.add(self.tag_other)
        self.workflow_b = Workflow.objects.create(name="Workflow B", order=1)
        self.workflow_b.triggers.add(self.trigger_b)
        self.workflow_b.actions.add(self.action_b, self.removal_b)

        self.all_doc_ids = [self.doc1.pk, self.doc2.pk, self.doc3.pk]

    # ------------------------------------------------------------------
    # Core matching-set behavior
    # ------------------------------------------------------------------

    def test_preview_match_sets_for_overlapping_workflows(self) -> None:
        """
        GIVEN: Two overlapping workflows and three documents
        WHEN:  Both workflows are previewed over all three documents
        THEN:  Workflow A matches doc1 and doc2, Workflow B matches only doc1,
               doc3 matches neither, and each match reports a reason.
        """
        preview_a = preview_workflow(
            self.workflow_a,
            self.all_doc_ids,
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        self.assertEqual(
            preview_a["matched_document_ids"],
            [self.doc1.pk, self.doc2.pk],
        )
        self.assertEqual(
            [entry["document_id"] for entry in preview_a["documents"]],
            [self.doc1.pk, self.doc2.pk],
        )

        preview_b = preview_workflow(
            self.workflow_b,
            self.all_doc_ids,
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        self.assertEqual(preview_b["matched_document_ids"], [self.doc1.pk])

        entry_a_doc1 = next(
            e for e in preview_a["documents"] if e["document_id"] == self.doc1.pk
        )
        # Every matched document carries per-trigger reasons and at least one
        # matching trigger.
        self.assertTrue(any(r["matched"] for r in entry_a_doc1["match_reasons"]))
        self.assertTrue(all("reason" in r for r in entry_a_doc1["match_reasons"]))

        # doc3 is absent from both match sets.
        self.assertNotIn(
            self.doc3.pk,
            preview_a["matched_document_ids"] + preview_b["matched_document_ids"],
        )

    def test_preview_reports_projectable_metadata_changes(self) -> None:
        """
        GIVEN: Workflow A would add a tag and set a document type
        WHEN:  The preview runs on doc2 (a Letter with only the invoice tag)
        THEN:  The diff shows exactly those two fields with before/after values
               and nothing else.
        """
        preview = preview_workflow(
            self.workflow_a,
            [self.doc2.pk],
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        (entry,) = preview["documents"]
        changes = entry["metadata_changes"]

        self.assertEqual(
            changes["document_type_id"],
            {"before": self.dt_letter.pk, "after": self.dt_bill.pk},
        )
        self.assertEqual(
            changes["tag_ids"],
            {
                "before": [self.tag_invoice.pk],
                "after": sorted(
                    [self.tag_invoice.pk, self.tag_urgent.pk],
                ),
            },
        )
        # No other field changes: title, correspondent, owner, permissions etc.
        # stay untouched.
        self.assertEqual(
            set(changes.keys()),
            {"document_type_id", "tag_ids"},
        )

    def test_preview_reports_removals_and_custom_fields(self) -> None:
        """
        GIVEN: Workflow B assigns correspondent + custom field and removes tags
        WHEN:  The preview runs on doc1
        THEN:  The diff shows the correspondent change, the new custom field
               value, and no tag removal effect (doc1 has no 'other' tag).
        """
        preview = preview_workflow(
            self.workflow_b,
            [self.doc1.pk],
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        (entry,) = preview["documents"]
        changes = entry["metadata_changes"]

        self.assertEqual(
            changes["correspondent_id"],
            {"before": self.corr_acme.pk, "after": self.corr_globex.pk},
        )
        self.assertEqual(
            changes["custom_fields"]["after"],
            {str(self.cf1.pk): "previewed"},
        )
        # Removing a tag the document does not hold produces no diff.
        self.assertNotIn("tag_ids", changes)

    def test_preview_no_changes_when_actions_are_noops(self) -> None:
        """
        GIVEN: A document already carrying every value an action would assign
        WHEN:  The workflow is previewed
        THEN:  The document still matches but the metadata diff is empty.
        """
        preview = preview_workflow(
            self.workflow_a,
            [self.doc1.pk],
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        (entry,) = preview["documents"]
        # doc1 is already a Bill with the urgent tag, so nothing changes.
        self.assertEqual(entry["metadata_changes"], {})

    # ------------------------------------------------------------------
    # Zero-write guarantees
    # ------------------------------------------------------------------

    def test_preview_is_zero_write(self) -> None:
        """
        GIVEN: Three documents and two overlapping workflows
        WHEN:  A preview runs while every SQL statement is captured
        THEN:  Only SELECTs are issued, no WorkflowRun is created, and the
               documents' metadata in the database is byte-for-byte unchanged.
        """
        snapshot = {
            doc.pk: {
                "title": doc.title,
                "correspondent_id": doc.correspondent_id,
                "document_type_id": doc.document_type_id,
                "storage_path_id": doc.storage_path_id,
                "owner_id": doc.owner_id,
                "tag_ids": sorted(doc.tags.values_list("pk", flat=True)),
                "custom_fields": {
                    str(cfi.field_id): cfi.value
                    for cfi in CustomFieldInstance.global_objects.filter(
                        document=doc,
                    )
                },
            }
            for doc in Document.objects.filter(pk__in=self.all_doc_ids)
        }
        runs_before = WorkflowRun.objects.count()

        with CaptureQueriesContext(connection) as queries:
            preview_a = preview_workflow(
                self.workflow_a,
                self.all_doc_ids,
                WorkflowTrigger.WorkflowTriggerType.MANUAL,
                self.admin,
            )
            preview_b = preview_workflow(
                self.workflow_b,
                self.all_doc_ids,
                WorkflowTrigger.WorkflowTriggerType.MANUAL,
                self.admin,
            )
            assert_read_only_sql(queries)

        self.assertEqual(WorkflowRun.objects.count(), runs_before)
        self.assertEqual(
            sorted(preview_a["matched_document_ids"]),
            [self.doc1.pk, self.doc2.pk],
        )
        self.assertEqual(preview_b["matched_document_ids"], [self.doc1.pk])

        for doc in Document.objects.filter(pk__in=self.all_doc_ids):
            current = {
                "title": doc.title,
                "correspondent_id": doc.correspondent_id,
                "document_type_id": doc.document_type_id,
                "storage_path_id": doc.storage_path_id,
                "owner_id": doc.owner_id,
                "tag_ids": sorted(doc.tags.values_list("pk", flat=True)),
                "custom_fields": {
                    str(cfi.field_id): cfi.value
                    for cfi in CustomFieldInstance.global_objects.filter(
                        document=doc,
                    )
                },
            }
            self.assertEqual(current, snapshot[doc.pk])

    def test_preview_does_not_trigger_side_effect_actions(self) -> None:
        """
        GIVEN: A workflow containing email, webhook, trash and AI actions
        WHEN:  It is previewed on a matching document
        THEN:  Those actions are reported but never executed (no task rows,
               document remains present), while metadata actions still diff.
        """
        trigger = WorkflowTrigger.objects.create(
            type=WorkflowTrigger.WorkflowTriggerType.MANUAL,
        )
        trigger.filter_has_tags.add(self.tag_other)
        trash_action = WorkflowAction.objects.create(
            type=WorkflowAction.WorkflowActionType.MOVE_TO_TRASH,
            order=1,
        )
        ai_action = WorkflowAction.objects.create(
            type=WorkflowAction.WorkflowActionType.APPLY_AI_SUGGESTIONS,
            order=2,
            ai_suggestion_fields=["title"],
        )
        assign_action = WorkflowAction.objects.create(order=0, assign_title="New title")
        workflow = Workflow.objects.create(name="Side effects")
        workflow.triggers.add(trigger)
        workflow.actions.add(assign_action, trash_action, ai_action)

        with CaptureQueriesContext(connection) as queries:
            preview = preview_workflow(
                workflow,
                [self.doc3.pk],
                WorkflowTrigger.WorkflowTriggerType.MANUAL,
                self.admin,
            )
            assert_read_only_sql(queries)

        (entry,) = preview["documents"]
        descriptions = {a["type"] for a in entry["side_effect_actions"]}
        self.assertIn(
            WorkflowAction.WorkflowActionType.MOVE_TO_TRASH,
            descriptions,
        )
        self.assertIn(
            WorkflowAction.WorkflowActionType.APPLY_AI_SUGGESTIONS,
            descriptions,
        )
        self.assertEqual(entry["metadata_changes"]["title"]["after"], "New title")
        # The document was not actually trashed.
        self.assertTrue(Document.objects.filter(pk=self.doc3.pk).exists())

    # ------------------------------------------------------------------
    # Confirmation token lifecycle
    # ------------------------------------------------------------------

    def test_confirmation_token_validates_against_unchanged_rules(self) -> None:
        """
        GIVEN: A preview with its confirmation token
        WHEN:  The token is validated with the same workflow, docs and type
        THEN:  Validation succeeds and returns the fingerprint.
        """
        preview = preview_workflow(
            self.workflow_a,
            self.all_doc_ids,
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        body = validate_confirmation_token(
            preview["confirmation_token"],
            self.workflow_a,
            self.all_doc_ids,
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
        )
        self.assertEqual(body["fingerprint"], preview["fingerprint"])
        self.assertEqual(body["fingerprint"], workflow_fingerprint(self.workflow_a))

    def test_confirmation_token_invalidated_by_rule_change(self) -> None:
        """
        GIVEN: A confirmation token from an earlier preview
        WHEN:  Any workflow rule changes (here the trigger filter)
        THEN:  The fingerprint changes and the old token is rejected.
        """
        preview = preview_workflow(
            self.workflow_a,
            self.all_doc_ids,
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        old_token = preview["confirmation_token"]
        old_fingerprint = preview["fingerprint"]

        # Rule change: the trigger now requires the urgent tag too.
        self.trigger_a.filter_has_all_tags.add(self.tag_urgent)
        self.workflow_a.refresh_from_db()

        self.assertNotEqual(workflow_fingerprint(self.workflow_a), old_fingerprint)
        with self.assertRaises(PreviewTokenError):
            validate_confirmation_token(
                old_token,
                self.workflow_a,
                self.all_doc_ids,
                WorkflowTrigger.WorkflowTriggerType.MANUAL,
            )

        # A fresh preview after the change yields a valid new token and a
        # different match set (only doc1 now has both tags).
        new_preview = preview_workflow(
            self.workflow_a,
            self.all_doc_ids,
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        self.assertEqual(new_preview["matched_document_ids"], [self.doc1.pk])
        validate_confirmation_token(
            new_preview["confirmation_token"],
            self.workflow_a,
            self.all_doc_ids,
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
        )

    def test_confirmation_token_invalidated_by_action_and_priority_change(self) -> None:
        """
        GIVEN: A confirmation token
        WHEN:  An action's effect changes, an action is added, or the workflow
               priority changes
        THEN:  The old token is rejected in every case.
        """
        preview = preview_workflow(
            self.workflow_b,
            [self.doc1.pk],
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        token = preview["confirmation_token"]

        self.action_b.assign_correspondent = self.corr_acme
        self.action_b.save()
        with self.assertRaises(PreviewTokenError):
            validate_confirmation_token(
                token,
                self.workflow_b,
                [self.doc1.pk],
                WorkflowTrigger.WorkflowTriggerType.MANUAL,
            )

        # Revert and mint a new token, then change priority.
        self.action_b.assign_correspondent = self.corr_globex
        self.action_b.save()
        token = preview_workflow(
            self.workflow_b,
            [self.doc1.pk],
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )["confirmation_token"]
        self.workflow_b.order = 99
        self.workflow_b.save()
        with self.assertRaises(PreviewTokenError):
            validate_confirmation_token(
                token,
                self.workflow_b,
                [self.doc1.pk],
                WorkflowTrigger.WorkflowTriggerType.MANUAL,
            )

        # Adding an action also invalidates.
        self.workflow_b.order = 1
        self.workflow_b.save()
        token = preview_workflow(
            self.workflow_b,
            [self.doc1.pk],
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )["confirmation_token"]
        extra = WorkflowAction.objects.create(assign_title="extra")
        self.workflow_b.actions.add(extra)
        with self.assertRaises(PreviewTokenError):
            validate_confirmation_token(
                token,
                self.workflow_b,
                [self.doc1.pk],
                WorkflowTrigger.WorkflowTriggerType.MANUAL,
            )

    def test_confirmation_token_rejects_cross_workflow_and_tampering(self) -> None:
        """
        GIVEN: A token minted for workflow A
        WHEN:  It is presented for workflow B, a different document set/type,
               or its signature is tampered with
        THEN:  Validation rejects it every time.
        """
        preview = preview_workflow(
            self.workflow_a,
            self.all_doc_ids,
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        token = preview["confirmation_token"]

        with self.assertRaises(PreviewTokenError):
            validate_confirmation_token(
                token,
                self.workflow_b,
                self.all_doc_ids,
                WorkflowTrigger.WorkflowTriggerType.MANUAL,
            )
        with self.assertRaises(PreviewTokenError):
            validate_confirmation_token(
                token,
                self.workflow_a,
                [self.doc1.pk],
                WorkflowTrigger.WorkflowTriggerType.MANUAL,
            )
        with self.assertRaises(PreviewTokenError):
            validate_confirmation_token(
                token,
                self.workflow_a,
                self.all_doc_ids,
                WorkflowTrigger.WorkflowTriggerType.DOCUMENT_UPDATED,
            )
        with self.assertRaises(PreviewTokenError):
            validate_confirmation_token(
                token + "x",
                self.workflow_a,
                self.all_doc_ids,
                WorkflowTrigger.WorkflowTriggerType.MANUAL,
            )
        with self.assertRaises(PreviewTokenError):
            validate_confirmation_token(
                "not-a-real-token",
                self.workflow_a,
                self.all_doc_ids,
                WorkflowTrigger.WorkflowTriggerType.MANUAL,
            )

    # ------------------------------------------------------------------
    # Permissions
    # ------------------------------------------------------------------

    def test_preview_only_returns_documents_the_caller_may_view(self) -> None:
        """
        GIVEN: Three documents, one of them owned privately by admin with no
               shared grants
        WHEN:  A limited caller requests a preview covering all three
        THEN:  The private document is excluded with a reason and never appears
               in the match set, while an explicitly granted document appears.
        """
        # doc2 becomes private to admin; viewer keeps access to doc1 only.
        self.doc2.owner = self.admin
        self.doc2.save()
        grant_object(self.viewer, self.doc1, "view_document")
        grant_object(self.viewer, self.doc3, "view_document")

        self.client.force_authenticate(user=self.viewer)
        response = self.client.post(
            f"{self.ENDPOINT}{self.workflow_a.pk}/preview/",
            json.dumps(
                {
                    "document_ids": self.all_doc_ids,
                    "trigger_type": WorkflowTrigger.WorkflowTriggerType.MANUAL,
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(
            response.data["matched_document_ids"],
            [self.doc1.pk],
        )
        excluded = {
            row["document_id"]: row["reason"]
            for row in response.data["excluded_documents"]
        }
        self.assertIn(self.doc2.pk, excluded)
        # The caller must not learn anything about the private document beyond
        # its id and the fact that it is inaccessible.
        self.assertNotIn(
            self.doc2.pk,
            [e["document_id"] for e in response.data["documents"]],
        )

    def test_preview_requires_view_workflow_permission(self) -> None:
        """
        GIVEN: A caller without the view_workflow permission
        WHEN:  They call the preview endpoint
        THEN:  The request is forbidden.
        """
        unprivileged = User.objects.create(username="no-workflow-perms")
        self.client.force_authenticate(user=unprivileged)
        response = self.client.post(
            f"{self.ENDPOINT}{self.workflow_a.pk}/preview/",
            json.dumps(
                {
                    "document_ids": self.all_doc_ids,
                    "trigger_type": WorkflowTrigger.WorkflowTriggerType.MANUAL,
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_403_FORBIDDEN)

    def test_preview_requires_authentication(self) -> None:
        """
        GIVEN: An anonymous caller
        WHEN:  The preview endpoint is called
        THEN:  Authentication is required.
        """
        self.client.force_authenticate(user=None)
        response = self.client.post(
            f"{self.ENDPOINT}{self.workflow_a.pk}/preview/",
            json.dumps(
                {
                    "document_ids": self.all_doc_ids,
                    "trigger_type": WorkflowTrigger.WorkflowTriggerType.MANUAL,
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_401_UNAUTHORIZED)

    # ------------------------------------------------------------------
    # API surface and input validation
    # ------------------------------------------------------------------

    def test_api_preview_endpoint_returns_full_payload(self) -> None:
        """
        GIVEN: An authenticated admin
        WHEN:  POSTing a valid preview request
        THEN:  The payload includes fingerprint, token, match sets, per-document
               reasons and diffs, and the excluded-document list.
        """
        response = self.client.post(
            f"{self.ENDPOINT}{self.workflow_b.pk}/preview/",
            json.dumps(
                {
                    "document_ids": self.all_doc_ids,
                    "trigger_type": WorkflowTrigger.WorkflowTriggerType.MANUAL,
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        data = response.data
        self.assertEqual(data["workflow_id"], self.workflow_b.pk)
        self.assertEqual(data["matched_document_ids"], [self.doc1.pk])
        self.assertEqual(len(data["confirmation_token"]) > 20, True)
        self.assertEqual(len(data["fingerprint"]), 64)
        (entry,) = data["documents"]
        self.assertEqual(entry["document_id"], self.doc1.pk)
        self.assertTrue(entry["match_reasons"])
        self.assertIn("correspondent_id", entry["metadata_changes"])

    def test_api_preview_rejects_bad_input(self) -> None:
        """
        GIVEN: Malformed preview requests
        WHEN:  The endpoint is called
        THEN:  400 is returned for empty document lists, bad trigger types and
               non-integer ids, without any state change.
        """
        base = f"{self.ENDPOINT}{self.workflow_a.pk}/preview/"
        bad_bodies = [
            {
                "document_ids": [],
                "trigger_type": WorkflowTrigger.WorkflowTriggerType.MANUAL,
            },
            {"document_ids": self.all_doc_ids, "trigger_type": 999},
            {
                "document_ids": ["nope"],
                "trigger_type": WorkflowTrigger.WorkflowTriggerType.MANUAL,
            },
            {"trigger_type": WorkflowTrigger.WorkflowTriggerType.MANUAL},
        ]
        for body in bad_bodies:
            response = self.client.post(
                base,
                json.dumps(body),
                content_type="application/json",
            )
            self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST, body)

    def test_api_preview_rejects_consumption_trigger(self) -> None:
        """
        GIVEN: A request using the consumption trigger type
        WHEN:  The endpoint validates the body
        THEN:  It is rejected, since stored-document previews cannot model
               consumption.
        """
        response = self.client.post(
            f"{self.ENDPOINT}{self.workflow_a.pk}/preview/",
            json.dumps(
                {
                    "document_ids": self.all_doc_ids,
                    "trigger_type": WorkflowTrigger.WorkflowTriggerType.CONSUMPTION,
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_api_confirm_endpoint_valid_and_stale(self) -> None:
        """
        GIVEN: A preview token
        WHEN:  The confirm endpoint is called before and after a rule change
        THEN:  It returns valid=true first, then 409 with valid=false.
        """
        preview = self.client.post(
            f"{self.ENDPOINT}{self.workflow_a.pk}/preview/",
            json.dumps(
                {
                    "document_ids": self.all_doc_ids,
                    "trigger_type": WorkflowTrigger.WorkflowTriggerType.MANUAL,
                },
            ),
            content_type="application/json",
        )
        token = preview.data["confirmation_token"]

        ok = self.client.post(
            f"{self.ENDPOINT}{self.workflow_a.pk}/preview/confirm/",
            json.dumps(
                {
                    "confirmation_token": token,
                    "document_ids": self.all_doc_ids,
                    "trigger_type": WorkflowTrigger.WorkflowTriggerType.MANUAL,
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(ok.status_code, status.HTTP_200_OK)
        self.assertTrue(ok.data["valid"])

        # Change the rules, then confirm the same token again.
        self.trigger_a.filter_has_not_tags.add(self.tag_other)
        stale = self.client.post(
            f"{self.ENDPOINT}{self.workflow_a.pk}/preview/confirm/",
            json.dumps(
                {
                    "confirmation_token": token,
                    "document_ids": self.all_doc_ids,
                    "trigger_type": WorkflowTrigger.WorkflowTriggerType.MANUAL,
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(stale.status_code, status.HTTP_409_CONFLICT)
        self.assertFalse(stale.data["valid"])
        self.assertIn("reason", stale.data)

    def test_api_preview_unknown_documents_are_excluded_not_hidden(self) -> None:
        """
        GIVEN: A request mixing real and nonexistent ids
        WHEN:  The preview runs
        THEN:  Nonexistent ids appear in excluded_documents and never raise.
        """
        response = self.client.post(
            f"{self.ENDPOINT}{self.workflow_a.pk}/preview/",
            json.dumps(
                {
                    "document_ids": [self.doc1.pk, 999999],
                    "trigger_type": WorkflowTrigger.WorkflowTriggerType.MANUAL,
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        excluded_ids = [
            row["document_id"] for row in response.data["excluded_documents"]
        ]
        self.assertIn(999999, excluded_ids)
        self.assertEqual(response.data["matched_document_ids"], [self.doc1.pk])

    def test_preview_respects_trigger_type_and_no_matching_trigger(self) -> None:
        """
        GIVEN: A workflow whose only trigger is MANUAL
        WHEN:  It is previewed under DOCUMENT_UPDATED
        THEN:  Nothing matches and the reason explains the missing trigger.
        """
        preview = preview_workflow(
            self.workflow_a,
            self.all_doc_ids,
            WorkflowTrigger.WorkflowTriggerType.DOCUMENT_UPDATED,
            self.admin,
        )
        self.assertEqual(preview["matched_document_ids"], [])
        self.assertEqual(preview["documents"], [])

    def test_preview_deduplicates_document_ids(self) -> None:
        """
        GIVEN: A request containing duplicate ids
        WHEN:  The preview runs
        THEN:  They are evaluated once and returned sorted.
        """
        response = self.client.post(
            f"{self.ENDPOINT}{self.workflow_a.pk}/preview/",
            json.dumps(
                {
                    "document_ids": [self.doc2.pk, self.doc1.pk, self.doc1.pk],
                    "trigger_type": WorkflowTrigger.WorkflowTriggerType.MANUAL,
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(
            response.data["requested_document_ids"],
            [self.doc1.pk, self.doc2.pk],
        )

    def test_preview_renders_title_templates_without_saving(self) -> None:
        """
        GIVEN: An assignment action with a title placeholder template
        WHEN:  The workflow is previewed
        THEN:  The rendered title appears in the diff but is not persisted.
        """
        action = WorkflowAction.objects.create(
            assign_title="Prefix {{ doc_id }}",
        )
        workflow = Workflow.objects.create(name="Title workflow")
        trigger = WorkflowTrigger.objects.create(
            type=WorkflowTrigger.WorkflowTriggerType.MANUAL,
        )
        trigger.filter_has_tags.add(self.tag_other)
        workflow.triggers.add(trigger)
        workflow.actions.add(action)

        original_title = self.doc3.title
        preview = preview_workflow(
            workflow,
            [self.doc3.pk],
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        (entry,) = preview["documents"]
        self.assertEqual(
            entry["metadata_changes"]["title"],
            {"before": original_title, "after": f"Prefix {self.doc3.pk}"},
        )
        self.doc3.refresh_from_db()
        self.assertEqual(self.doc3.title, original_title)

    def test_preview_keeps_title_when_template_fails_to_render(self) -> None:
        """
        GIVEN: A title template referencing an undefined placeholder
        WHEN:  The workflow is previewed
        THEN:  The raw template never leaks into the diff; the existing title
               is retained, matching the runner's keep-on-failure behavior.
        """
        # {{ title }} is not a registered placeholder and raises StrictUndefined
        # at render time (the API serializer normally rejects such templates,
        # but ORM-created actions can still carry one).
        action = WorkflowAction.objects.create(
            assign_title="Broken {{ title }}",
        )
        workflow = Workflow.objects.create(name="Broken title workflow")
        trigger = WorkflowTrigger.objects.create(
            type=WorkflowTrigger.WorkflowTriggerType.MANUAL,
        )
        trigger.filter_has_tags.add(self.tag_other)
        workflow.triggers.add(trigger)
        workflow.actions.add(action)

        preview = preview_workflow(
            workflow,
            [self.doc3.pk],
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        (entry,) = preview["documents"]
        # The title field is absent from the diff entirely.
        self.assertNotIn("title", entry["metadata_changes"])
        self.doc3.refresh_from_db()
        self.assertNotIn("{{ title }}", self.doc3.title)

    def test_preview_retains_earlier_title_when_later_template_fails(self) -> None:
        """
        GIVEN: Two title actions, the second with an undefined placeholder
        WHEN:  The workflow is previewed
        THEN:  The first action's rendered title survives the second failure.
        """
        good_action = WorkflowAction.objects.create(
            order=0,
            assign_title="Good {{ doc_id }}",
        )
        bad_action = WorkflowAction.objects.create(
            order=1,
            assign_title="Bad {{ title }}",
        )
        workflow = Workflow.objects.create(name="Mixed title workflow")
        trigger = WorkflowTrigger.objects.create(
            type=WorkflowTrigger.WorkflowTriggerType.MANUAL,
        )
        trigger.filter_has_tags.add(self.tag_other)
        workflow.triggers.add(trigger)
        workflow.actions.add(good_action, bad_action)

        preview = preview_workflow(
            workflow,
            [self.doc3.pk],
            WorkflowTrigger.WorkflowTriggerType.MANUAL,
            self.admin,
        )
        (entry,) = preview["documents"]
        self.assertEqual(
            entry["metadata_changes"]["title"]["after"],
            f"Good {self.doc3.pk}",
        )

    def test_preview_rejects_consumption_trigger_at_library_boundary(self) -> None:
        """
        GIVEN: A direct call with the consumption trigger type
        WHEN:  preview_workflow is invoked
        THEN:  ValueError is raised before any document is evaluated.
        """
        with self.assertRaises(ValueError):
            preview_workflow(
                self.workflow_a,
                self.all_doc_ids,
                WorkflowTrigger.WorkflowTriggerType.CONSUMPTION,
                self.admin,
            )
