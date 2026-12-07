"""
Tests for the read-only mail rule preview (``paperless_mail.preview`` and the
``POST /api/mail_rules/preview/`` endpoint).

The headline scenario is the one the feature was requested against: **two
overlapping rules and three fixed emails**.  It pins, with deterministic
metadata only:

* the real priority order (rules are visited by ``order`` ascending);
* per-condition match / rejection reasons;
* the effective final action and the documents that would be queued;
* the overlap semantics -- the higher-priority rule claims the shared mail,
  a broader second rule catches a mail the first rejects, and a mail matching
  neither is reported unmatched;
* zero side effects (SELECT-only SQL, no IMAP, no writes, no tasks);
* permission-aware redaction of rules the caller cannot view.

Additional tests cover the finer-grained overlap behaviour the real handler
implements (match-without-consumption does not claim, ``stop_processing``,
already-processed history, disabled rules, invalid action configuration,
filename-filter parity with ``MailAccountHandler``) and the HTTP contract.
"""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING
from unittest import mock

import pytest
from django.contrib.auth.models import User
from django.db import connection
from django.test.utils import CaptureQueriesContext
from django.utils import timezone
from rest_framework import status
from rest_framework.test import APIClient
from rest_framework.test import APITestCase

from documents.models import Correspondent
from documents.models import Document
from documents.models import PaperlessTask
from paperless_mail.models import MailAccount
from paperless_mail.models import MailRule
from paperless_mail.models import ProcessedMail
from paperless_mail.preview import OUTCOME_ALREADY_PROCESSED
from paperless_mail.preview import OUTCOME_CLAIMED_EARLIER
from paperless_mail.preview import OUTCOME_CONFIG_ERROR
from paperless_mail.preview import OUTCOME_DISABLED
from paperless_mail.preview import OUTCOME_MATCH_NO_CONSUMPTION
from paperless_mail.preview import OUTCOME_NO_MATCH
from paperless_mail.preview import OUTCOME_SKIPPED_STOP
from paperless_mail.preview import OUTCOME_WOULD_HANDLE
from paperless_mail.preview import assert_read_only_sql
from paperless_mail.preview import filename_exclude_matches
from paperless_mail.preview import filename_include_matches
from paperless_mail.preview import preview_mail_messages
from paperless_mail.tests.factories import MailAccountFactory
from paperless_mail.tests.factories import MailRuleFactory
from paperless_testing.dirs import DirectoriesMixin
from paperless_testing.factories import CorrespondentFactory
from paperless_testing.factories import DocumentTypeFactory
from paperless_testing.factories import TagFactory
from paperless_testing.factories import UserFactory
from paperless_testing.permissions import grant_global

if TYPE_CHECKING:
    from paperless_mail.mail import MailAccountHandler

FIXED_NOW = dt.datetime(2026, 12, 7, 12, 0, 0, tzinfo=dt.UTC)

# The three fixed mailboxes messages used by the headline scenario.  All dates
# are fixed and both rules set maximum_age=0 so the age gate cannot fluctuate.
FIXED_MESSAGES: list[dict] = [
    {
        "message_id": "fixed-m1",
        "uid": "101",
        "folder": "INBOX",
        "date": "2026-11-20T09:00:00+00:00",
        "headers": {
            "From": "Acme Billing <billing@acme.com>",
            "To": "paperless@example.com",
            "Subject": "Invoice #1001",
        },
        "sender": "billing@acme.com",
        "sender_name": "Acme Billing",
        "to": "paperless@example.com",
        "subject": "Invoice #1001",
        "seen": False,
        "attachments": [
            {
                "filename": "invoice-1001.pdf",
                "content_type": "application/pdf",
                "disposition": "attachment",
                "size": 12345,
            },
        ],
    },
    {
        "message_id": "fixed-m2",
        "uid": "102",
        "folder": "INBOX",
        "date": "2026-11-21T10:30:00+00:00",
        "headers": {
            "From": "Acme Support <support@acme.com>",
            "To": "paperless@example.com",
            "Subject": "Your account statement",
        },
        "sender": "support@acme.com",
        "sender_name": "Acme Support",
        "to": "paperless@example.com",
        "subject": "Your account statement",
        "seen": False,
        "attachments": [
            {
                "filename": "statement-nov.pdf",
                "content_type": "application/pdf",
                "disposition": "attachment",
                "size": 23456,
            },
        ],
    },
    {
        "message_id": "fixed-m3",
        "uid": "103",
        "folder": "INBOX",
        "date": "2026-11-22T11:45:00+00:00",
        "headers": {
            "From": "Globex HR <hr@globex.com>",
            "To": "paperless@example.com",
            "Subject": "Welcome to Globex",
        },
        "sender": "hr@globex.com",
        "sender_name": "Globex HR",
        "to": "paperless@example.com",
        "subject": "Welcome to Globex",
        "seen": False,
        "attachments": [
            {
                "filename": "welcome.pdf",
                "content_type": "application/pdf",
                "disposition": "attachment",
                "size": 34567,
            },
        ],
    },
]


def build_overlapping_rules(*, owner: User | None = None):
    """
    Create the canonical two overlapping rules:

    * R1 (order=0, higher priority): from ``acme.com`` AND subject contains
      ``invoice``, only ``*.pdf`` attachments, MARK_READ, assigns the invoice
      tag / Bill type / Acme correspondent.
    * R2 (order=10, lower priority): from ``acme.com`` (overlap), no subject
      filter, ``*.pdf,*.png`` attachments, MOVE to ``Acme/Statements``, title
      from attachment filename, correspondent from sender email.
    """
    account = MailAccountFactory(name="Preview Demo Account", owner=owner)
    invoice_tag = TagFactory(name="invoice")
    acme_tag = TagFactory(name="acme-mail")
    bill_type = DocumentTypeFactory(name="Bill")
    acme_correspondent = CorrespondentFactory(name="Acme Corp")

    rule_r1 = MailRuleFactory(
        name="R1 Acme invoices",
        account=account,
        owner=owner,
        order=0,
        enabled=True,
        folder="INBOX",
        filter_from="acme.com",
        filter_to=None,
        filter_subject="invoice",
        filter_body=None,
        filter_attachment_filename_include="*.pdf",
        filter_attachment_filename_exclude=None,
        maximum_age=0,
        attachment_type=MailRule.AttachmentProcessing.ATTACHMENTS_ONLY,
        consumption_scope=MailRule.ConsumptionScope.ATTACHMENTS_ONLY,
        action=MailRule.MailAction.MARK_READ,
        action_parameter="",
        assign_title_from=MailRule.TitleSource.FROM_SUBJECT,
        assign_correspondent_from=MailRule.CorrespondentSource.FROM_CUSTOM,
        assign_correspondent=acme_correspondent,
        assign_document_type=bill_type,
        assign_owner_from_rule=True,
        stop_processing=False,
    )
    rule_r1.assign_tags.add(invoice_tag)

    rule_r2 = MailRuleFactory(
        name="R2 Acme all PDFs",
        account=account,
        owner=owner,
        order=10,
        enabled=True,
        folder="INBOX",
        filter_from="acme.com",
        filter_to=None,
        filter_subject=None,
        filter_body=None,
        filter_attachment_filename_include="*.pdf,*.png",
        filter_attachment_filename_exclude=None,
        maximum_age=0,
        attachment_type=MailRule.AttachmentProcessing.ATTACHMENTS_ONLY,
        consumption_scope=MailRule.ConsumptionScope.ATTACHMENTS_ONLY,
        action=MailRule.MailAction.MOVE,
        action_parameter="Acme/Statements",
        assign_title_from=MailRule.TitleSource.FROM_FILENAME,
        assign_correspondent_from=MailRule.CorrespondentSource.FROM_EMAIL,
        assign_correspondent=None,
        assign_document_type=None,
        assign_owner_from_rule=True,
        stop_processing=False,
    )
    rule_r2.assign_tags.add(acme_tag)

    return {
        "account": account,
        "r1": rule_r1,
        "r2": rule_r2,
        "invoice_tag": invoice_tag,
        "acme_tag": acme_tag,
        "bill_type": bill_type,
        "acme_correspondent": acme_correspondent,
    }


def evaluation_by_rule(report: dict, message_index: int) -> dict[int, dict]:
    evaluations = report["messages"][message_index]["evaluations"]
    return {
        evaluation["rule_id"]: evaluation
        for evaluation in evaluations
        if not evaluation.get("hidden")
    }


@pytest.mark.django_db
class TestMailPreviewHeadline:
    """Two overlapping rules x three fixed emails: order, results, safety."""

    def test_order_results_and_zero_side_effects(self) -> None:
        scenario = build_overlapping_rules()
        r1, r2 = scenario["r1"], scenario["r2"]

        counts_before = {
            "rules": MailRule.objects.count(),
            "accounts": MailAccount.objects.count(),
            "processed": ProcessedMail.objects.count(),
            "documents": Document.objects.count(),
            "correspondents": Correspondent.objects.count(),
            "tasks": PaperlessTask.objects.count(),
        }

        with CaptureQueriesContext(connection) as queries:
            report = preview_mail_messages(
                messages=FIXED_MESSAGES,
                rules=[r1, r2],
                now=FIXED_NOW,
            )

        # ---- zero side effects at the SQL level -------------------------
        assert_read_only_sql(queries.captured_queries)

        counts_after = {
            "rules": MailRule.objects.count(),
            "accounts": MailAccount.objects.count(),
            "processed": ProcessedMail.objects.count(),
            "documents": Document.objects.count(),
            "correspondents": Correspondent.objects.count(),
            "tasks": PaperlessTask.objects.count(),
        }
        assert counts_after == counts_before
        # The FROM_EMAIL projection must only look up, never get_or_create.
        assert not Correspondent.objects.filter(name="support@acme.com").exists()

        assert report["read_only"] is True
        assert report["side_effects"]["imap_connections"] == 0
        assert report["side_effects"]["documents_created"] == 0

        # ---- priority order is the rule order in the report -------------
        assert [rule["id"] for rule in report["rules"]] == [r1.pk, r2.pk]
        assert report["summary"] == {
            "messages": 3,
            "rules_in_priority_order": 2,
            "rules_evaluated": 2,
            "rules_hidden": 0,
            "disabled_rule_ids": [],
            "stop_processing_rule_ids": [],
            "messages_handled": 2,
            "messages_unmatched": 1,
            "documents_that_would_be_queued": 2,
        }

        # ---- M1: overlaps both rules; higher-priority R1 wins -----------
        m1 = report["messages"][0]
        assert m1["uid"] == "101"
        m1_eval = evaluation_by_rule(report, 0)
        assert [e["rule_id"] for e in m1["evaluations"]] == [r1.pk, r2.pk]

        r1_m1 = m1_eval[r1.pk]
        assert r1_m1["outcome"] == OUTCOME_WOULD_HANDLE
        assert r1_m1["fetch_matched"] is True
        failed = [c["code"] for c in r1_m1["conditions"] if c["applied"]]
        assert failed  # all conditions are present
        assert all(c["passed"] for c in r1_m1["conditions"] if c["applied"])
        assert r1_m1["failed_condition_codes"] == []
        assert r1_m1["final_action"] == {
            "type": int(MailRule.MailAction.MARK_READ),
            "label": MailRule.MailAction.MARK_READ.label,
            "parameter": None,
            "imap_effect": "set_seen",
        }
        assert r1_m1["queued_document_count"] == 1
        doc_plan = r1_m1["document_plans"][0]
        assert doc_plan["kind"] == "attachment"
        assert doc_plan["title"] == "Invoice #1001"
        assert doc_plan["filename"] == "invoice-1001.pdf"
        assert [tag["id"] for tag in doc_plan["tags"]] == [scenario["invoice_tag"].pk]
        assert doc_plan["document_type"] == {
            "id": scenario["bill_type"].pk,
            "name": scenario["bill_type"].name,
        }
        assert doc_plan["correspondent"] == {
            "id": scenario["acme_correspondent"].pk,
            "name": "Acme Corp",
            "source": "custom",
            "existing": True,
            "would_create": False,
        }
        assert r1_m1["attachment_plan"]["selected_count"] == 1
        assert r1_m1["attachment_plan"]["selected"][0]["filename"] == "invoice-1001.pdf"

        # R2 also matches on its own criteria but is blocked by the shared
        # consumed-messages claim from R1 (the real overlap behaviour).
        r2_m1 = m1_eval[r2.pk]
        assert r2_m1["outcome"] == OUTCOME_CLAIMED_EARLIER
        assert r2_m1["claimed_by_rule_id"] == r1.pk
        assert r2_m1["document_plans"] == []
        assert m1["result"]["status"] == "handled"
        assert m1["result"]["winning_rule_id"] == r1.pk
        assert m1["result"]["winning_rule_name"] == "R1 Acme invoices"
        assert m1["result"]["final_action"]["imap_effect"] == "set_seen"

        # ---- M2: R1 rejects on subject; broader R2 catches it ------------
        m2 = report["messages"][1]
        m2_eval = evaluation_by_rule(report, 1)
        r1_m2 = m2_eval[r1.pk]
        assert r1_m2["outcome"] == OUTCOME_NO_MATCH
        assert r1_m2["fetch_matched"] is False
        assert r1_m2["failed_condition_codes"] == ["filter_subject"]
        assert any("invoice" in reason for reason in r1_m2["rejection_reasons"])
        assert r1_m2["attachment_plan"] is None  # not fetched in the real run

        r2_m2 = m2_eval[r2.pk]
        assert r2_m2["outcome"] == OUTCOME_WOULD_HANDLE
        assert r2_m2["failed_condition_codes"] == []
        assert r2_m2["final_action"]["imap_effect"] == "move_to_folder"
        assert r2_m2["final_action"]["target_folder"] == "Acme/Statements"
        r2_plan = r2_m2["document_plans"][0]
        assert r2_plan["kind"] == "attachment"
        # R2 titles from the attachment filename stem.
        assert r2_plan["title"] == "statement-nov"
        # FROM_EMAIL projects the sender address and would create it on a real run.
        assert r2_plan["correspondent"] == {
            "id": None,
            "name": "support@acme.com",
            "source": "from_email",
            "existing": False,
            "would_create": True,
        }
        assert m2["result"]["status"] == "handled"
        assert m2["result"]["winning_rule_id"] == r2.pk
        assert m2["result"]["queued_document_count"] == 1

        # ---- M3: matches neither rule ----------------------------------
        m3 = report["messages"][2]
        m3_eval = evaluation_by_rule(report, 2)
        assert m3_eval[r1.pk]["outcome"] == OUTCOME_NO_MATCH
        assert set(m3_eval[r1.pk]["failed_condition_codes"]) == {
            "filter_from",
            "filter_subject",
        }
        assert m3_eval[r2.pk]["outcome"] == OUTCOME_NO_MATCH
        assert m3_eval[r2.pk]["failed_condition_codes"] == ["filter_from"]
        assert m3["result"]["status"] == "no_matching_visible_rule"
        assert m3["result"]["winning_rule_id"] is None
        assert m3["result"]["final_action"] is None

    def test_reasons_are_human_readable_and_stable_codes(self) -> None:
        scenario = build_overlapping_rules()
        report = preview_mail_messages(
            messages=FIXED_MESSAGES,
            rules=[scenario["r1"], scenario["r2"]],
            now=FIXED_NOW,
        )
        r1_m3 = evaluation_by_rule(report, 2)[scenario["r1"].pk]
        from_condition = next(
            c for c in r1_m3["conditions"] if c["code"] == "filter_from"
        )
        assert from_condition["applied"] is True
        assert from_condition["passed"] is False
        assert from_condition["match"] == "case_insensitive_substring"
        assert "acme.com" in from_condition["expected"]
        assert "globex.com" in from_condition["actual"]
        assert from_condition["detail"]


@pytest.mark.django_db
class TestMailPreviewOverlapSemantics:
    def test_match_without_consumption_does_not_claim_later_rule(self) -> None:
        """
        GIVEN a higher-priority rule whose headers match a message without
        attachments under ATTACHMENTS_ONLY (zero queued tasks) and a lower
        overlapping rule that would queue the full .eml (EML_ONLY)
        WHEN previewing
        THEN the first rule reports matches_without_consumption and the second
        rule is the effective winner -- mirroring consumed_messages semantics.
        """
        account = MailAccountFactory()
        r1 = MailRuleFactory(
            name="R1 headers only",
            account=account,
            order=0,
            filter_from="overlap@example.com",
            maximum_age=0,
            consumption_scope=MailRule.ConsumptionScope.ATTACHMENTS_ONLY,
            action=MailRule.MailAction.MARK_READ,
        )
        r2 = MailRuleFactory(
            name="R2 eml fallback",
            account=account,
            order=10,
            filter_from="overlap@example.com",
            maximum_age=0,
            consumption_scope=MailRule.ConsumptionScope.EML_ONLY,
            action=MailRule.MailAction.MARK_READ,
        )
        message = [
            {
                "uid": "201",
                "headers": {
                    "From": "Overlap <overlap@example.com>",
                    "Subject": "No files",
                },
                "sender": "overlap@example.com",
                "subject": "No files",
                "seen": False,
                "attachments": [],
            },
        ]

        report = preview_mail_messages(messages=message, rules=[r1, r2], now=FIXED_NOW)
        evaluations = evaluation_by_rule(report, 0)
        assert evaluations[r1.pk]["outcome"] == OUTCOME_MATCH_NO_CONSUMPTION
        assert evaluations[r1.pk]["queued_document_count"] == 0
        assert evaluations[r2.pk]["outcome"] == OUTCOME_WOULD_HANDLE
        assert evaluations[r2.pk]["document_plans"][0]["kind"] == "eml"
        assert report["messages"][0]["result"]["winning_rule_id"] == r2.pk
        assert ProcessedMail.objects.count() == 0

    def test_stop_processing_skips_lower_priority_rules(self) -> None:
        account = MailAccountFactory()
        r1 = MailRuleFactory(
            name="R1 stopper",
            account=account,
            order=0,
            filter_from="stop@example.com",
            maximum_age=0,
            action=MailRule.MailAction.MARK_READ,
            stop_processing=True,
        )
        r2 = MailRuleFactory(
            name="R2 would overlap",
            account=account,
            order=10,
            filter_from="stop@example.com",
            maximum_age=0,
            action=MailRule.MailAction.MOVE,
            action_parameter="Elsewhere",
        )
        message = [
            {
                "uid": "202",
                "headers": {"From": "Stop <stop@example.com>", "Subject": "go"},
                "sender": "stop@example.com",
                "subject": "go",
                "attachments": [
                    {"filename": "a.pdf", "content_type": "application/pdf"},
                ],
            },
        ]

        report = preview_mail_messages(messages=message, rules=[r1, r2], now=FIXED_NOW)
        evaluations = evaluation_by_rule(report, 0)
        assert evaluations[r1.pk]["outcome"] == OUTCOME_WOULD_HANDLE
        assert evaluations[r2.pk]["outcome"] == OUTCOME_SKIPPED_STOP
        assert "stop_processing" in evaluations[r2.pk]["note"]
        assert report["summary"]["stop_processing_rule_ids"] == [r1.pk]
        assert report["messages"][0]["result"]["winning_rule_id"] == r1.pk

    def test_already_processed_rule_reports_reason_and_does_not_claim(self) -> None:
        scenario = build_overlapping_rules()
        r1, r2 = scenario["r1"], scenario["r2"]
        ProcessedMail.objects.create(
            rule=r1,
            folder="INBOX",
            uid="101",
            subject="Invoice #1001",
            received=timezone.now(),
            status="SUCCESS",
        )
        # Reuse fixed M1 (uid 101) which matches both rules.
        report = preview_mail_messages(
            messages=[FIXED_MESSAGES[0]],
            rules=[r1, r2],
            now=FIXED_NOW,
        )
        evaluations = evaluation_by_rule(report, 0)
        assert evaluations[r1.pk]["outcome"] == OUTCOME_ALREADY_PROCESSED
        assert "ProcessedMail" in evaluations[r1.pk]["note"]
        # R1 skipped the message before handling, so it never claims it; R2
        # (without a ProcessedMail row) is the effective winner.
        assert evaluations[r2.pk]["outcome"] == OUTCOME_WOULD_HANDLE
        assert report["messages"][0]["result"]["winning_rule_id"] == r2.pk

    def test_disabled_rule_is_skipped_but_keeps_position(self) -> None:
        account = MailAccountFactory()
        r1 = MailRuleFactory(
            name="R1 disabled",
            account=account,
            order=0,
            enabled=False,
            filter_from="disabled@example.com",
            maximum_age=0,
        )
        r2 = MailRuleFactory(
            name="R2 enabled",
            account=account,
            order=10,
            filter_from="disabled@example.com",
            maximum_age=0,
        )
        message = [
            {
                "uid": "203",
                "headers": {"From": "D <disabled@example.com>", "Subject": "x"},
                "sender": "disabled@example.com",
                "subject": "x",
                "attachments": [{"filename": "a.pdf"}],
            },
        ]
        report = preview_mail_messages(messages=message, rules=[r1, r2], now=FIXED_NOW)
        evaluations = evaluation_by_rule(report, 0)
        assert evaluations[r1.pk]["outcome"] == OUTCOME_DISABLED
        assert evaluations[r2.pk]["outcome"] == OUTCOME_WOULD_HANDLE
        assert report["summary"]["disabled_rule_ids"] == [r1.pk]
        assert [rule["id"] for rule in report["rules"]] == [r1.pk, r2.pk]

    def test_invalid_apple_tag_color_is_a_rule_config_error(self) -> None:
        account = MailAccountFactory()
        bad = MailRuleFactory(
            name="Bad apple tag",
            account=account,
            order=0,
            filter_from="apple@example.com",
            maximum_age=0,
            action=MailRule.MailAction.TAG,
            action_parameter="apple:neon-purple",
        )
        good = MailRuleFactory(
            name="Good fallback",
            account=account,
            order=10,
            filter_from="apple@example.com",
            maximum_age=0,
            action=MailRule.MailAction.MARK_READ,
        )
        message = [
            {
                "uid": "204",
                "headers": {"From": "A <apple@example.com>", "Subject": "x"},
                "sender": "apple@example.com",
                "subject": "x",
                "attachments": [
                    {"filename": "apple.pdf", "content_type": "application/pdf"},
                ],
            },
        ]
        report = preview_mail_messages(
            messages=message,
            rules=[bad, good],
            now=FIXED_NOW,
        )
        evaluations = evaluation_by_rule(report, 0)
        assert evaluations[bad.pk]["outcome"] == OUTCOME_CONFIG_ERROR
        assert "Apple Mail tag color" in evaluations[bad.pk]["rejection_reasons"][0]
        # The account handler would log the rule error and continue to R2.
        assert evaluations[good.pk]["outcome"] == OUTCOME_WOULD_HANDLE
        assert report["messages"][0]["result"]["winning_rule_id"] == good.pk

    @pytest.mark.parametrize(
        ("patterns", "filename", "expected"),
        [
            ("*.pdf", "invoice.PDF", True),  # case insensitive
            ("*.pdf", "invoice.png", False),
            ("*.pdf,*.png", "photo.PNG", True),  # comma list
            ("invoice*,*statement*", "invoice-1001.pdf", True),
            ("invoice*,*statement*", "statement-nov.pdf", True),
            ("", "anything.bin", True),  # no include filter -> all included
            (None, "anything.bin", True),
        ],
    )
    def test_include_filename_matches_handler(
        self,
        mail_account_handler: MailAccountHandler,
        patterns: str | None,
        filename: str,
        expected: bool,  # noqa: FBT001
    ) -> None:
        assert filename_include_matches(patterns, filename) is expected
        assert (
            mail_account_handler.filename_inclusion_matches(patterns, filename)
            is expected
        )

    @pytest.mark.parametrize(
        ("patterns", "filename", "expected"),
        [
            ("*.tmp", "scratch.tmp", True),
            ("*.tmp", "scratch.pdf", False),
            ("*draft*,*.bak", "draft-v2.pdf", True),
            ("*draft*,*.bak", "final.pdf", False),
            ("", "anything.pdf", False),  # no exclude filter -> nothing excluded
            (None, "anything.pdf", False),
        ],
    )
    def test_exclude_filename_matches_handler(
        self,
        mail_account_handler: MailAccountHandler,
        patterns: str | None,
        filename: str,
        expected: bool,  # noqa: FBT001
    ) -> None:
        assert filename_exclude_matches(patterns, filename) is expected
        assert (
            mail_account_handler.filename_exclusion_matches(patterns, filename)
            is expected
        )


class TestMailRulePreviewAPI(DirectoriesMixin, APITestCase):
    ENDPOINT = "/api/mail_rules/preview/"

    def setUp(self) -> None:
        super().setUp()
        self.admin = UserFactory(username="preview-admin", superuser=True)
        self.client.force_authenticate(user=self.admin)

        # The preview must never touch IMAP or queue the real account task.
        self.mailbox_patcher = mock.patch("paperless_mail.views.get_mailbox")
        self.mock_get_mailbox = self.mailbox_patcher.start()
        self.addCleanup(self.mailbox_patcher.stop)
        self.process_patcher = mock.patch(
            "paperless_mail.views.process_mail_accounts",
        )
        self.mock_process = self.process_patcher.start()
        self.addCleanup(self.process_patcher.stop)

        self.scenario = build_overlapping_rules(owner=self.admin)

    def _post(self, payload: dict, client: APIClient | None = None):
        return (client or self.client).post(
            self.ENDPOINT,
            data=payload,
            format="json",
        )

    def test_preview_endpoint_returns_headline_matrix(self) -> None:
        response = self._post(
            {
                "account": self.scenario["account"].pk,
                "messages": FIXED_MESSAGES,
            },
        )
        assert response.status_code == status.HTTP_200_OK, response.content
        data = response.data

        assert data["read_only"] is True
        assert data["summary"]["messages_handled"] == 2
        assert data["summary"]["messages_unmatched"] == 1
        assert [rule["id"] for rule in data["rules"]] == [
            self.scenario["r1"].pk,
            self.scenario["r2"].pk,
        ]

        m1_result = data["messages"][0]["result"]
        assert m1_result["status"] == "handled"
        assert m1_result["winning_rule_id"] == self.scenario["r1"].pk
        m2_result = data["messages"][1]["result"]
        assert m2_result["winning_rule_id"] == self.scenario["r2"].pk
        assert m2_result["final_action"]["target_folder"] == "Acme/Statements"
        assert data["messages"][2]["result"]["status"] == "no_matching_visible_rule"

        # Zero side effects through the HTTP path as well.
        self.mock_get_mailbox.assert_not_called()
        self.mock_process.assert_not_called()
        assert ProcessedMail.objects.count() == 0
        assert Document.objects.count() == 0
        assert PaperlessTask.objects.count() == 0

    def test_preview_without_account_evaluates_all_visible_rules(self) -> None:
        response = self._post({"messages": [FIXED_MESSAGES[0]]})
        assert response.status_code == status.HTTP_200_OK, response.content
        assert response.data["account"] is None
        assert response.data["messages"][0]["result"]["winning_rule_id"] == (
            self.scenario["r1"].pk
        )

    def test_anonymous_is_rejected(self) -> None:
        anon = APIClient()
        response = self._post({"messages": FIXED_MESSAGES}, client=anon)
        assert response.status_code in (
            status.HTTP_401_UNAUTHORIZED,
            status.HTTP_403_FORBIDDEN,
        )

    def test_user_without_view_permission_is_forbidden(self) -> None:
        nobody = User.objects.create(username="preview-noperm")
        client = APIClient()
        client.force_authenticate(user=nobody)
        response = self._post({"messages": FIXED_MESSAGES}, client=client)
        assert response.status_code == status.HTTP_403_FORBIDDEN

    def test_empty_messages_are_rejected(self) -> None:
        response = self._post({"messages": []})
        assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_too_many_messages_are_rejected(self) -> None:
        message = {"subject": "x", "sender": "a@example.com"}
        response = self._post({"messages": [message] * 101})
        assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_invalid_date_is_rejected(self) -> None:
        bad_message = dict(FIXED_MESSAGES[0])
        bad_message["date"] = "not-a-date"
        response = self._post({"messages": [bad_message]})
        assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_unknown_account_is_rejected(self) -> None:
        response = self._post(
            {"account": 999999, "messages": FIXED_MESSAGES},
        )
        assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_rules_without_view_permission_are_redacted(self) -> None:
        """
        GIVEN a viewer who holds the global view_mailrule permission but owns
        neither the secret rule nor its account object permission
        WHEN they call the preview
        THEN the secret rule appears only as a redacted (id, order) placeholder
        and none of its sensitive configuration (filters, action parameter,
        tag/rule names) appears in the response body, while their own rule is
        fully evaluated.
        """
        secret_tag = TagFactory(name="secret-internal-tag")
        secret_account = MailAccountFactory(name="Secret Account", owner=self.admin)
        secret_rule = MailRuleFactory(
            name="SECRET Acme ledger rule",
            account=secret_account,
            owner=self.admin,
            order=0,
            filter_from="secret-sender@hidden-example.com",
            filter_subject="topsecret-subject",
            filter_body="classified-body-token",
            filter_attachment_filename_include="*secret*",
            action=MailRule.MailAction.TAG,
            action_parameter="secret-keyword-xyz",
            maximum_age=0,
        )
        secret_rule.assign_tags.add(secret_tag)

        viewer = User.objects.create(username="preview-viewer")
        grant_global(viewer, "paperless_mail.view_mailrule")

        viewer_account = MailAccountFactory(name="Viewer Account", owner=viewer)
        viewer_rule = MailRuleFactory(
            name="Viewer Own Rule",
            account=viewer_account,
            owner=viewer,
            order=5,
            filter_from="visible@example.com",
            maximum_age=0,
            action=MailRule.MailAction.MARK_READ,
        )

        viewer_client = APIClient()
        viewer_client.force_authenticate(user=viewer)
        visible_message = [
            {
                "uid": "401",
                "headers": {
                    "From": "Visible Sender <visible@example.com>",
                    "Subject": "Hello visible",
                },
                "sender": "visible@example.com",
                "subject": "Hello visible",
                "seen": False,
                "attachments": [
                    {"filename": "visible.pdf", "content_type": "application/pdf"},
                ],
            },
        ]

        response = viewer_client.post(
            self.ENDPOINT,
            data={"messages": visible_message},
            format="json",
        )
        assert response.status_code == status.HTTP_200_OK, response.content
        body = response.content.decode("utf-8")

        for secret_value in (
            "secret-sender@hidden-example.com",
            "topsecret-subject",
            "classified-body-token",
            "*secret*",
            "secret-keyword-xyz",
            "secret-internal-tag",
            "SECRET Acme ledger rule",
            "Secret Account",
        ):
            assert secret_value not in body, f"leaked secret config: {secret_value!r}"

        rules = response.data["rules"]
        assert {"id": secret_rule.pk, "order": 0, "hidden": True} in rules
        visible_snapshot = next(rule for rule in rules if rule["id"] == viewer_rule.pk)
        assert visible_snapshot["name"] == "Viewer Own Rule"
        assert visible_snapshot["filters"]["from"] == "visible@example.com"

        evaluations = response.data["messages"][0]["evaluations"]
        secret_trace = next(
            evaluation
            for evaluation in evaluations
            if evaluation.get("rule_id") == secret_rule.pk
        )
        assert secret_trace == {
            "rule_id": secret_rule.pk,
            "order": 0,
            "hidden": True,
        }
        viewer_trace = next(
            evaluation
            for evaluation in evaluations
            if evaluation["rule_id"] == viewer_rule.pk
        )
        assert viewer_trace["outcome"] == OUTCOME_WOULD_HANDLE
        assert (
            response.data["messages"][0]["result"]["winning_rule_id"] == viewer_rule.pk
        )
        # The viewer sees exactly their own rule; every admin-owned rule (the
        # headline scenario's R1/R2 plus the secret rule) is a redacted slot.
        hidden_ids = {rule["id"] for rule in rules if rule.get("hidden")}
        assert secret_rule.pk in hidden_ids
        assert viewer_rule.pk not in hidden_ids
        assert response.data["summary"]["rules_hidden"] == len(hidden_ids) == 3
        assert response.data["summary"]["rules_evaluated"] == 1

        # The viewer may not scope the preview to the secret account either.
        forbidden = viewer_client.post(
            self.ENDPOINT,
            data={"account": secret_account.pk, "messages": visible_message},
            format="json",
        )
        assert forbidden.status_code == status.HTTP_403_FORBIDDEN
