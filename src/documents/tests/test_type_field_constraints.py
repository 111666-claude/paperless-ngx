"""
Tests for administrator-configured document-type field constraints.

The feature lets an admin define, per document type, combinations of custom
fields that must all carry a value. The acceptance scenario exercised here
uses two document types (Invoice / Other), two custom fields (invoice
number, invoice amount) and three documents, and verifies:

* preview of existing non-compliant documents before changing the rules;
* version-conditioned publishing so a stale preview cannot overwrite newer
  rules (409, and concurrent publishes keep exactly one rule set);
* validation at every submission channel: upload/create, single document
  edit, bulk edit and automated workflows;
* legacy documents are retained and only rejected when explicitly modified,
  with an actionable error;
* rejected submissions roll back any partial writes.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from unittest import mock

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import connections
from django.db import transaction
from rest_framework import status
from rest_framework.test import APIClient
from rest_framework.test import APITestCase

from documents.models import CustomField
from documents.models import CustomFieldInstance
from documents.models import Document
from documents.models import DocumentType
from documents.models import TypeFieldConstraint
from documents.models import Workflow
from documents.models import WorkflowAction
from documents.models import WorkflowRun
from documents.models import WorkflowTrigger
from documents.signals.handlers import run_workflows
from documents.tasks import run_workflows_for_documents
from documents.tests.utils import ConsumeTaskMixin
from documents.type_constraints import ConstraintVersionConflictError
from documents.type_constraints import TypeConstraintViolationError
from documents.type_constraints import publish_rules
from paperless_testing.dirs import DirectoriesMixin
from paperless_testing.factories import UserFactory
from paperless_testing.samples import SIMPLE_DIGITAL_PDF


def invoice_rules(number_id: int, amount_id: int) -> list[dict]:
    return [{"fields": [number_id, amount_id]}]


class TwoTypeThreeDocScenario:
    """Two types, two required fields and exactly three documents."""

    def __init__(self) -> None:
        self.invoice_type = DocumentType.objects.create(name="Invoice")
        self.other_type = DocumentType.objects.create(name="Other")

        self.number_field = CustomField.objects.create(
            name="Invoice Number",
            data_type=CustomField.FieldDataType.STRING,
        )
        self.amount_field = CustomField.objects.create(
            name="Invoice Amount",
            data_type=CustomField.FieldDataType.MONETARY,
        )

        # D1: Invoice and fully compliant.
        self.doc_compliant = Document.objects.create(
            checksum="scn-doc-0001",
            title="Compliant invoice",
            document_type=self.invoice_type,
        )
        CustomFieldInstance.objects.create(
            document=self.doc_compliant,
            field=self.number_field,
            value_text="INV-0001",
        )
        CustomFieldInstance.objects.create(
            document=self.doc_compliant,
            field=self.amount_field,
            value_monetary="100.00",
        )

        # D2: legacy Invoice, both required fields empty.
        self.doc_legacy = Document.objects.create(
            checksum="scn-doc-0002",
            title="Legacy invoice without fields",
            document_type=self.invoice_type,
        )

        # D3: a different type, no constraints apply.
        self.doc_other = Document.objects.create(
            checksum="scn-doc-0003",
            title="Other type document",
            document_type=self.other_type,
        )

    @property
    def rules(self) -> list[dict]:
        return invoice_rules(self.number_field.id, self.amount_field.id)


class TestTypeFieldConstraintConfiguration(DirectoriesMixin, APITestCase):
    """Admin configuration API: status, preview, versioned publish, permissions."""

    def setUp(self) -> None:
        super().setUp()
        self.admin = UserFactory(username="constraint-admin", superuser=True)
        self.client.force_authenticate(user=self.admin)
        self.doc_type = DocumentType.objects.create(name="Invoice")
        self.other_type = DocumentType.objects.create(name="Other")
        self.number_field = CustomField.objects.create(
            name="Invoice Number",
            data_type="string",
        )
        self.amount_field = CustomField.objects.create(
            name="Invoice Amount",
            data_type="monetary",
        )
        self.rules = invoice_rules(self.number_field.id, self.amount_field.id)

    def test_empty_status_for_type_without_constraint(self) -> None:
        resp = self.client.get(
            f"/api/document_types/{self.doc_type.id}/field_constraint/",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        data = resp.json()
        self.assertFalse(data["configured"])
        self.assertEqual(data["version"], 0)
        self.assertEqual(data["rules"], [])

        # The top-level collection is empty until the first publish.
        listing = self.client.get("/api/type_field_constraints/")
        self.assertEqual(listing.status_code, status.HTTP_200_OK)
        self.assertEqual(listing.json(), [])

    def test_preview_reports_existing_non_compliant_documents(self) -> None:
        legacy = Document.objects.create(
            checksum="preview-legacy",
            title="Old invoice",
            document_type=self.doc_type,
        )
        compliant = Document.objects.create(
            checksum="preview-ok",
            title="Complete invoice",
            document_type=self.doc_type,
        )
        CustomFieldInstance.objects.create(
            document=compliant,
            field=self.number_field,
            value_text="INV-9",
        )
        CustomFieldInstance.objects.create(
            document=compliant,
            field=self.amount_field,
            value_monetary="9.99",
        )
        # A document of another type is never part of the preview.
        Document.objects.create(
            checksum="preview-other",
            title="Other",
            document_type=self.other_type,
        )

        resp = self.client.post(
            f"/api/document_types/{self.doc_type.id}/field_constraint/preview/",
            data=json.dumps({"rules": self.rules}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content)
        report = resp.json()
        # No constraint is published yet, so the preview's base version is 0.
        self.assertEqual(report["version"], 0)
        self.assertEqual(report["total_documents"], 2)
        self.assertEqual(report["compliant_count"], 1)
        self.assertEqual(report["non_compliant_count"], 1)
        violation = report["violations"][0]
        self.assertEqual(violation["document_id"], legacy.id)
        missing_ids = {f["id"] for f in violation["missing_fields"]}
        self.assertEqual(
            missing_ids,
            {self.number_field.id, self.amount_field.id},
        )
        # The message is actionable and names the fields.
        self.assertIn("Invoice Number", violation["message"])
        self.assertIn("Invoice Amount", violation["message"])

    def test_publish_creates_version_one_and_stale_publish_is_conflict(self) -> None:
        url = f"/api/document_types/{self.doc_type.id}/field_constraint/"

        # First publish based on preview version 0.
        resp = self.client.put(
            url,
            data=json.dumps({"rules": self.rules, "expected_version": 0}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content)
        published = resp.json()
        self.assertEqual(published["version"], 1)
        self.assertEqual(published["document_type"], self.doc_type.id)
        self.assertEqual(published["rules"], self.rules)
        self.assertEqual(published["updated_by"], self.admin.id)

        constraint = TypeFieldConstraint.objects.get(document_type=self.doc_type)
        self.assertEqual(constraint.version, 1)

        # The same stale preview (expected_version=0) cannot overwrite v1.
        stale = self.client.put(
            url,
            data=json.dumps(
                {"rules": [{"fields": [self.number_field.id]}], "expected_version": 0},
            ),
            content_type="application/json",
        )
        self.assertEqual(stale.status_code, status.HTTP_409_CONFLICT)
        # The old rules are intact (rollback of the stale proposal).
        constraint.refresh_from_db()
        self.assertEqual(constraint.version, 1)
        self.assertEqual(constraint.rules, self.rules)

        # A publish based on the current version succeeds and bumps to v2.
        updated_rules = [{"fields": [self.number_field.id]}]
        ok = self.client.put(
            url,
            data=json.dumps(
                {"rules": updated_rules, "expected_version": 1},
            ),
            content_type="application/json",
        )
        self.assertEqual(ok.status_code, status.HTTP_200_OK, ok.content)
        self.assertEqual(ok.json()["version"], 2)
        constraint.refresh_from_db()
        self.assertEqual(constraint.version, 2)
        self.assertEqual(constraint.rules, updated_rules)

    def test_top_level_preview_and_publish_actions(self) -> None:
        preview = self.client.post(
            "/api/type_field_constraints/preview/",
            data=json.dumps(
                {"document_type": self.doc_type.id, "rules": self.rules},
            ),
            content_type="application/json",
        )
        self.assertEqual(preview.status_code, status.HTTP_200_OK, preview.content)
        self.assertEqual(preview.json()["document_type"]["id"], self.doc_type.id)

        publish = self.client.post(
            "/api/type_field_constraints/publish/",
            data=json.dumps(
                {
                    "document_type": self.doc_type.id,
                    "rules": self.rules,
                    "expected_version": 0,
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(publish.status_code, status.HTTP_200_OK, publish.content)
        self.assertEqual(publish.json()["version"], 1)

        detail = self.client.get(
            f"/api/type_field_constraints/{publish.json()['id']}/",
        )
        self.assertEqual(detail.status_code, status.HTTP_200_OK)
        self.assertEqual(detail.json()["rules"], self.rules)

    def test_invalid_rules_are_rejected(self) -> None:
        url = f"/api/document_types/{self.doc_type.id}/field_constraint/"

        # Unknown custom field id.
        resp = self.client.put(
            url,
            data=json.dumps(
                {
                    "rules": [{"fields": [self.number_field.id, 999999]}],
                    "expected_version": 0,
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertFalse(TypeFieldConstraint.objects.exists())

        # Empty group / wrong shape.
        for bad_rules in (
            [{"fields": []}],
            [{"fields": ["not-an-int"]}],
            "not-a-list",
        ):
            resp = self.client.put(
                url,
                data=json.dumps({"rules": bad_rules, "expected_version": 0}),
                content_type="application/json",
            )
            self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST, bad_rules)

    def test_non_admin_cannot_configure_constraints(self) -> None:
        regular = UserFactory(username="regular-user")
        client = APIClient()
        client.force_authenticate(user=regular)

        get_resp = client.get(
            f"/api/document_types/{self.doc_type.id}/field_constraint/",
        )
        self.assertEqual(get_resp.status_code, status.HTTP_403_FORBIDDEN)

        preview = client.post(
            f"/api/document_types/{self.doc_type.id}/field_constraint/preview/",
            data=json.dumps({"rules": self.rules}),
            content_type="application/json",
        )
        self.assertEqual(preview.status_code, status.HTTP_403_FORBIDDEN)

        publish = client.put(
            f"/api/document_types/{self.doc_type.id}/field_constraint/",
            data=json.dumps({"rules": self.rules, "expected_version": 0}),
            content_type="application/json",
        )
        self.assertEqual(publish.status_code, status.HTTP_403_FORBIDDEN)
        self.assertFalse(TypeFieldConstraint.objects.exists())


class TestAcceptanceScenario(DirectoriesMixin, ConsumeTaskMixin, APITestCase):
    """
    The requested end-to-end check: two types, three documents, rule preview
    and versioned publish, then rejection/rollback across all submission
    channels and successful remediation.
    """

    def setUp(self) -> None:
        super().setUp()
        self.admin = UserFactory(username="scenario-admin", superuser=True)
        self.client.force_authenticate(user=self.admin)
        self.scenario = TwoTypeThreeDocScenario()
        self.invoice = self.scenario.invoice_type
        self.other = self.scenario.other_type
        self.number = self.scenario.number_field
        self.amount = self.scenario.amount_field
        self.d1 = self.scenario.doc_compliant
        self.d2 = self.scenario.doc_legacy
        self.d3 = self.scenario.doc_other
        self.rules = self.scenario.rules

    def _publish_invoice_rules(self, expected_version: int = 0) -> dict:
        resp = self.client.put(
            f"/api/document_types/{self.invoice.id}/field_constraint/",
            data=json.dumps(
                {"rules": self.rules, "expected_version": expected_version},
            ),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content)
        return resp.json()

    def test_two_types_three_documents_rejection_and_rollback(self) -> None:
        # ---- Phase 1: preview BEFORE changing the rules ------------------
        preview = self.client.post(
            f"/api/document_types/{self.invoice.id}/field_constraint/preview/",
            data=json.dumps({"rules": self.rules}),
            content_type="application/json",
        )
        self.assertEqual(preview.status_code, status.HTTP_200_OK, preview.content)
        report = preview.json()
        self.assertEqual(report["version"], 0)
        self.assertEqual(report["non_compliant_count"], 1)
        self.assertEqual(report["violations"][0]["document_id"], self.d2.id)

        # ---- Phase 2: publish with the preview's version condition --------
        published = self._publish_invoice_rules(expected_version=0)
        self.assertEqual(published["version"], 1)

        # Legacy documents are retained and untouched by publishing.
        self.d2.refresh_from_db()
        self.assertEqual(self.d2.title, "Legacy invoice without fields")
        self.assertEqual(
            CustomFieldInstance.objects.filter(document=self.d2).count(),
            0,
        )
        # The compliant document and the other type are unaffected.
        self.assertTrue(
            CustomFieldInstance.objects.filter(
                document=self.d1,
                field=self.number,
                value_text="INV-0001",
            ).exists(),
        )

        # ---- Phase 3: single document edit --------------------------------
        # An explicit unrelated edit of the non-compliant legacy doc is
        # rejected with an actionable error; the title is not changed.
        title_patch = self.client.patch(
            f"/api/documents/{self.d2.id}/",
            data=json.dumps({"title": "Renamed legacy invoice"}),
            content_type="application/json",
        )
        self.assertEqual(title_patch.status_code, status.HTTP_400_BAD_REQUEST)
        error_payload = title_patch.json()
        self.assertEqual(error_payload["code"], "type_field_constraint_violation")
        violation = error_payload["type_field_constraints"][0]
        self.assertEqual(violation["document_id"], self.d2.id)
        self.assertIn("Invoice Number", violation["message"])
        self.assertIn("Invoice Amount", violation["message"])
        self.d2.refresh_from_db()
        self.assertEqual(self.d2.title, "Legacy invoice without fields")

        # A partial fix (only the invoice number) is still rejected and does
        # not persist the new value.
        partial_patch = self.client.patch(
            f"/api/documents/{self.d2.id}/",
            data=json.dumps(
                {"custom_fields": [{"field": self.number.id, "value": "INV-002"}]},
            ),
            content_type="application/json",
        )
        self.assertEqual(partial_patch.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertFalse(
            CustomFieldInstance.objects.filter(
                document=self.d2,
                field=self.number,
            ).exists(),
        )

        # An explicit edit of a compliant document is allowed.
        ok_patch = self.client.patch(
            f"/api/documents/{self.d1.id}/",
            data=json.dumps({"title": "Compliant invoice renamed"}),
            content_type="application/json",
        )
        self.assertEqual(ok_patch.status_code, status.HTTP_200_OK, ok_patch.content)

        # ---- Phase 4: batch edit -----------------------------------------
        # Batch changing D3 (Other -> Invoice) without the fields is rejected
        # at submission; D3 keeps its type and no task is queued.
        set_type_resp = self.client.post(
            "/api/documents/bulk_edit/",
            data=json.dumps(
                {
                    "documents": [self.d3.id],
                    "method": "set_document_type",
                    "parameters": {"document_type": self.invoice.id},
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(
            set_type_resp.status_code,
            status.HTTP_400_BAD_REQUEST,
            set_type_resp.content,
        )
        self.assertEqual(
            set_type_resp.json()["code"],
            "type_field_constraint_violation",
        )
        self.d3.refresh_from_db()
        self.assertEqual(self.d3.document_type_id, self.other.id)

        # Batch removing a required field from the compliant D1 is rejected
        # and the existing value survives.
        remove_resp = self.client.post(
            "/api/documents/bulk_edit/",
            data=json.dumps(
                {
                    "documents": [self.d1.id],
                    "method": "modify_custom_fields",
                    "parameters": {
                        "add_custom_fields": {},
                        "remove_custom_fields": [self.number.id],
                    },
                },
            ),
            content_type="application/json",
        )
        self.assertEqual(remove_resp.status_code, status.HTTP_400_BAD_REQUEST)
        self.assertTrue(
            CustomFieldInstance.objects.filter(
                document=self.d1,
                field=self.number,
                value_text="INV-0001",
            ).exists(),
        )

        # A compliant batch update on D3 (still Other, so no constraint)
        # applies the two values, then moving D3 to Invoice succeeds.
        with (
            mock.patch("documents.bulk_operations.bulk_update_documents"),
            mock.patch(
                "documents.views.execute_bulk_operation.apply_async",
                side_effect=lambda *, kwargs, headers: self._run_bulk_operation(kwargs),
            ),
        ):
            add_fields = self.client.post(
                "/api/documents/bulk_edit/",
                data=json.dumps(
                    {
                        "documents": [self.d3.id],
                        "method": "modify_custom_fields",
                        "parameters": {
                            "add_custom_fields": {
                                str(self.number.id): "INV-003",
                                str(self.amount.id): "30.00",
                            },
                            "remove_custom_fields": [],
                        },
                    },
                ),
                content_type="application/json",
            )
            self.assertEqual(
                add_fields.status_code,
                status.HTTP_200_OK,
                add_fields.content,
            )

            set_type_ok = self.client.post(
                "/api/documents/bulk_edit/",
                data=json.dumps(
                    {
                        "documents": [self.d3.id],
                        "method": "set_document_type",
                        "parameters": {"document_type": self.invoice.id},
                    },
                ),
                content_type="application/json",
            )
            self.assertEqual(
                set_type_ok.status_code,
                status.HTTP_200_OK,
                set_type_ok.content,
            )

        self.d3.refresh_from_db()
        self.assertEqual(self.d3.document_type_id, self.invoice.id)
        self.assertEqual(
            CustomFieldInstance.objects.get(
                document=self.d3,
                field=self.number,
            ).value,
            "INV-003",
        )
        self.assertEqual(
            CustomFieldInstance.objects.get(
                document=self.d3,
                field=self.amount,
            ).value,
            "30.00",
        )

        # ---- Phase 5: automated workflow ---------------------------------
        # A workflow that assigns Invoice plus only the number field must be
        # rejected and its writes rolled back for the legacy D2.
        bad_action = WorkflowAction.objects.create(
            type=WorkflowAction.WorkflowActionType.ASSIGNMENT,
            assign_document_type=self.invoice,
        )
        bad_action.assign_custom_fields.add(self.number)
        bad_action.assign_custom_fields_values = {str(self.number.id): "WF-BAD"}
        bad_action.save()
        bad_workflow = Workflow.objects.create(
            name="Bad incomplete invoice workflow",
            order=10,
        )
        bad_workflow.actions.add(bad_action)

        # The check itself raises the structured domain error.
        with pytest.raises(TypeConstraintViolationError):
            with transaction.atomic():
                run_workflows(
                    trigger_type=WorkflowTrigger.WorkflowTriggerType.MANUAL,
                    document=self.d2,
                    workflow_to_run=bad_workflow,
                    skip_matching=True,
                )
        self.assertFalse(
            CustomFieldInstance.objects.filter(document=self.d2).exists(),
        )

        # The production manual-run entry point catches per-document failures
        # and raises after the per-document transaction rolled back.
        with pytest.raises(RuntimeError):
            run_workflows_for_documents(
                [self.d2.id],
                bad_workflow.id,
                filter_documents=False,
            )
        self.d2.refresh_from_db()
        self.assertEqual(self.d2.document_type_id, self.invoice.id)
        self.assertFalse(
            CustomFieldInstance.objects.filter(document=self.d2).exists(),
        )
        self.assertFalse(
            WorkflowRun.objects.filter(
                workflow=bad_workflow,
                document=self.d2,
            ).exists(),
        )

        # A complete workflow assignment satisfies the constraint and lands.
        good_action = WorkflowAction.objects.create(
            type=WorkflowAction.WorkflowActionType.ASSIGNMENT,
            assign_document_type=self.invoice,
        )
        good_action.assign_custom_fields.add(self.number, self.amount)
        good_action.assign_custom_fields_values = {
            str(self.number.id): "WF-INV-002",
            str(self.amount.id): "200.00",
        }
        good_action.save()
        good_workflow = Workflow.objects.create(
            name="Complete invoice workflow",
            order=11,
        )
        good_workflow.actions.add(good_action)

        run_workflows_for_documents(
            [self.d2.id],
            good_workflow.id,
            filter_documents=False,
        )
        self.d2.refresh_from_db()
        self.assertEqual(
            CustomFieldInstance.objects.get(
                document=self.d2,
                field=self.number,
            ).value,
            "WF-INV-002",
        )
        self.assertEqual(
            CustomFieldInstance.objects.get(
                document=self.d2,
                field=self.amount,
            ).value,
            "200.00",
        )
        self.assertTrue(
            WorkflowRun.objects.filter(
                workflow=good_workflow,
                document=self.d2,
            ).exists(),
        )

    @staticmethod
    def _run_bulk_operation(kwargs: dict) -> mock.Mock:
        from documents.bulk_operations import execute_bulk_operation

        execute_bulk_operation(**kwargs)
        return mock.Mock(id="test-bulk-operation")

    def test_upload_create_rejected_at_submission(self) -> None:
        # Rule requires both fields; the upload only supplies the number.
        self._publish_invoice_rules(expected_version=0)

        pdf = SimpleUploadedFile(
            "invoice.pdf",
            SIMPLE_DIGITAL_PDF.read_bytes(),
            content_type="application/pdf",
        )
        resp = self.client.post(
            "/api/documents/post_document/",
            {
                "document": pdf,
                "document_type": str(self.invoice.id),
                "custom_fields": json.dumps({str(self.number.id): "UPLOAD-1"}),
            },
        )
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST, resp.content)
        self.assertEqual(resp.json()["code"], "type_field_constraint_violation")
        # The consumption task must never be queued for a rejected upload.
        self.consume_file_mock.assert_not_called()

    def test_upload_create_accepted_when_required_fields_present(self) -> None:
        self._publish_invoice_rules(expected_version=0)
        import celery.result

        self.consume_file_mock.return_value = celery.result.AsyncResult(
            id="upload-task-1",
        )

        pdf = SimpleUploadedFile(
            "invoice-complete.pdf",
            SIMPLE_DIGITAL_PDF.read_bytes(),
            content_type="application/pdf",
        )
        resp = self.client.post(
            "/api/documents/post_document/",
            {
                "document": pdf,
                "document_type": str(self.invoice.id),
                "custom_fields": json.dumps(
                    {
                        str(self.number.id): "UPLOAD-OK",
                        str(self.amount.id): "42.00",
                    },
                ),
            },
        )
        self.assertEqual(resp.status_code, status.HTTP_200_OK, resp.content)
        self.consume_file_mock.assert_called_once()
        kwargs = self.consume_file_mock.call_args.kwargs["kwargs"]
        overrides = kwargs["overrides"]
        self.assertEqual(overrides.document_type_id, self.invoice.id)
        self.assertEqual(
            overrides.custom_fields[self.number.id],
            "UPLOAD-OK",
        )
        self.assertEqual(
            overrides.custom_fields[self.amount.id],
            "42.00",
        )


@pytest.mark.django_db(transaction=True)
def test_concurrent_rule_publishes_reject_stale_and_never_lose_update() -> None:
    """
    Two administrators publish against the same preview version concurrently.
    Exactly one publish wins; the loser is rejected (version conflict or a
    serialized-write error) and its proposal is rolled back. The stored rule
    set is always the winner's and the version advances exactly once.
    """
    admin = UserFactory(username="concurrent-admin", superuser=True)
    doc_type = DocumentType.objects.create(name="Concurrent Invoice")
    number = CustomField.objects.create(name="Number", data_type="string")
    amount = CustomField.objects.create(name="Amount", data_type="monetary")

    # Start from a published v1 rule requiring only the number field; both
    # concurrent publishers build their preview against this version.
    initial = publish_rules(
        document_type_id=doc_type.id,
        rules=[{"fields": [number.id]}],
        expected_version=0,
        user=admin,
    )
    assert initial.version == 1

    barrier = threading.Barrier(2)
    outcomes: list[tuple[str, Any, list[dict] | None]] = []
    outcomes_lock = threading.Lock()

    def publish_proposal(rules: list[dict]) -> None:
        conn = connections["default"]
        try:
            barrier.wait(timeout=15)
            try:
                constraint = publish_rules(
                    document_type_id=doc_type.id,
                    rules=rules,
                    expected_version=1,
                    user=admin,
                )
                with outcomes_lock:
                    outcomes.append(("ok", constraint.version, rules))
            except ConstraintVersionConflictError as exc:
                with outcomes_lock:
                    outcomes.append(("conflict", exc.current_version, None))
            except Exception as exc:
                with outcomes_lock:
                    outcomes.append(("error", type(exc).__name__, None))
        finally:
            conn.close()

    proposal_a = [{"fields": [number.id, amount.id]}]
    proposal_b = [{"fields": [amount.id]}]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(publish_proposal, proposal_a),
            pool.submit(publish_proposal, proposal_b),
        ]
        for future in futures:
            future.result(timeout=60)

    assert len(outcomes) == 2
    winners = [outcome for outcome in outcomes if outcome[0] == "ok"]
    assert len(winners) == 1, outcomes
    winner_version, winner_rules = winners[0][1], winners[0][2]
    assert winner_version == 2

    losers = [outcome for outcome in outcomes if outcome[0] != "ok"]
    assert len(losers) == 1
    # The preferred outcome is an explicit version conflict; on SQLite the
    # write lock may surface as an error, which is also a rejected rollback.
    assert losers[0][0] in {"conflict", "error"}

    final = TypeFieldConstraint.objects.get(document_type=doc_type)
    assert final.version == 2
    assert final.rules == winner_rules

    # A stale publish against v1 is deterministically rejected now.
    with pytest.raises(ConstraintVersionConflictError) as exc_info:
        publish_rules(
            document_type_id=doc_type.id,
            rules=proposal_a,
            expected_version=1,
            user=admin,
        )
    assert exc_info.value.current_version == 2

    # Publishing against the current version succeeds (v3).
    updated = publish_rules(
        document_type_id=doc_type.id,
        rules=proposal_b,
        expected_version=2,
        user=admin,
    )
    assert updated.version == 3
    assert updated.rules == proposal_b


@pytest.mark.django_db(transaction=True)
def test_concurrent_first_publish_unique_slot_has_one_winner() -> None:
    """Two first-time publishes with expected_version=0 race the OneToOne."""
    admin = UserFactory(username="concurrent-first-admin", superuser=True)
    doc_type = DocumentType.objects.create(name="Concurrent First Invoice")
    field = CustomField.objects.create(name="Code", data_type="string")

    barrier = threading.Barrier(2)
    outcomes: list[str] = []
    lock = threading.Lock()

    def publish() -> None:
        conn = connections["default"]
        try:
            barrier.wait(timeout=15)
            try:
                publish_rules(
                    document_type_id=doc_type.id,
                    rules=[{"fields": [field.id]}],
                    expected_version=0,
                    user=admin,
                )
                result = "ok"
            except ConstraintVersionConflictError:
                result = "conflict"
            except Exception as exc:
                result = f"error:{type(exc).__name__}"
            with lock:
                outcomes.append(result)
        finally:
            conn.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: publish(), range(2)))

    assert sorted(outcomes) == ["conflict", "ok"] or outcomes.count("ok") == 1
    assert TypeFieldConstraint.objects.filter(document_type=doc_type).count() == 1
    constraint = TypeFieldConstraint.objects.get(document_type=doc_type)
    assert constraint.version == 1
    assert constraint.rules == [{"fields": [field.id]}]
