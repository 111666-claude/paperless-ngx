"""
Tests for the UID-independent, time-limited mail deduplication ledger.

The ledger complements the existing UID-based ProcessedMail skip: when a
provider rebuilds a mailbox's UIDs, the same logical mail presents a new UID
and would otherwise be consumed a second time. These tests cover:

* normalized Message-ID and attachment-content fingerprinting
* same mail / new UID consumed once, including across restarts
* different attachments and different accounts not suppressing each other
* failed or interrupted consumption never marking a mail as consumed
* retention expiry and the periodic purge
"""

from datetime import timedelta
from unittest import mock

import pytest
from django.utils import timezone

from paperless_mail import tasks
from paperless_mail.dedup import MailDedupLedgerStore
from paperless_mail.dedup import MailFingerprint
from paperless_mail.dedup import is_fingerprint_usable
from paperless_mail.dedup import message_fingerprint
from paperless_mail.dedup import normalize_message_id
from paperless_mail.models import MailDedupLedger
from paperless_mail.tests.factories import MailAccountFactory
from paperless_mail.tests.factories import MailRuleFactory
from paperless_mail.tests.helpers import MessageBuilder
from paperless_mail.tests.helpers import _AttachmentDef


class TestNormalizeMessageId:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (None, ""),
            ("", ""),
            ("   ", ""),
            ("<abc@example.com>", "abc@example.com"),
            ("  <abc@example.com>  ", "abc@example.com"),
            ("<ABC@Example.COM>", "abc@example.com"),
            ("<Abc@Example.COM>", "abc@example.com"),
            # A bare Message-ID without angle brackets is also accepted
            ("abc@example.com", "abc@example.com"),
        ],
    )
    def test_normalization(self, raw, expected):
        assert normalize_message_id(raw) == expected


class TestMessageFingerprint:
    def setup_method(self):
        self.builder = MessageBuilder()

    def test_same_message_id_different_uid_same_fingerprint(self):
        first = self.builder.create_message(
            message_id="<stable@example.com>",
            attachments=[_AttachmentDef(content=b"PDF one")],
        )
        second = self.builder.create_message(
            message_id="<stable@example.com>",
            attachments=[_AttachmentDef(content=b"PDF one")],
        )
        # The builder assigns fresh UIDs, simulating a provider rebuild
        assert first.uid != second.uid

        first_fp = message_fingerprint(first)
        second_fp = message_fingerprint(second)
        assert first_fp == second_fp
        assert first_fp.message_id == "stable@example.com"

    def test_different_attachment_content_different_digest(self):
        first = self.builder.create_message(
            message_id="<stable@example.com>",
            attachments=[_AttachmentDef(content=b"PDF one")],
        )
        second = self.builder.create_message(
            message_id="<stable@example.com>",
            attachments=[_AttachmentDef(content=b"PDF two - different bytes")],
        )

        first_fp = message_fingerprint(first)
        second_fp = message_fingerprint(second)
        assert first_fp.message_id_digest == second_fp.message_id_digest
        assert first_fp.attachment_digest != second_fp.attachment_digest

    def test_digest_is_order_sensitive_and_length_prefixed(self):
        # Same payloads in a different order must not collide
        ab = self.builder.create_message(
            message_id="<ordered@example.com>",
            attachments=[
                _AttachmentDef(filename="a.pdf", content=b"aaaa"),
                _AttachmentDef(filename="b.pdf", content=b"bbbb"),
            ],
        )
        ba = self.builder.create_message(
            message_id="<ordered@example.com>",
            attachments=[
                _AttachmentDef(filename="b.pdf", content=b"bbbb"),
                _AttachmentDef(filename="a.pdf", content=b"aaaa"),
            ],
        )
        assert (
            message_fingerprint(ab).attachment_digest
            != message_fingerprint(ba).attachment_digest
        )

        # Concatenation must not collide with a single attachment holding the
        # same joined bytes; length prefixing prevents that.
        joined = self.builder.create_message(
            message_id="<ordered@example.com>",
            attachments=[_AttachmentDef(filename="c.pdf", content=b"aaaabbbb")],
        )
        assert (
            message_fingerprint(ab).attachment_digest
            != message_fingerprint(joined).attachment_digest
        )

    def test_missing_message_id_has_empty_digest(self):
        message = self.builder.create_message(no_message_id=True)
        fingerprint = message_fingerprint(message)
        assert fingerprint.message_id == ""
        assert fingerprint.message_id_digest == ""
        assert fingerprint.attachment_digest

    def test_messages_without_attachments_share_digest(self):
        first = self.builder.create_message(
            message_id="<a@example.com>",
            attachments=[],
        )
        second = self.builder.create_message(
            message_id="<b@example.com>",
            attachments=[],
        )
        assert (
            message_fingerprint(first).attachment_digest
            == message_fingerprint(second).attachment_digest
        )

    def test_fingerprint_usability(self):
        # A Message-ID or any attachment content makes a fingerprint usable
        with_id = self.builder.create_message(message_id="<x@example.com>")
        no_id_with_attachment = self.builder.create_message(
            no_message_id=True,
            attachments=[_AttachmentDef(content=b"bytes")],
        )
        unusable = self.builder.create_message(
            no_message_id=True,
            attachments=[],
        )

        assert is_fingerprint_usable(message_fingerprint(with_id))
        assert is_fingerprint_usable(message_fingerprint(no_id_with_attachment))
        assert not is_fingerprint_usable(message_fingerprint(unusable))

        # A malformed fingerprint (e.g. an old task missing the digest) must
        # never be treated as usable.
        assert not is_fingerprint_usable(
            MailFingerprint(message_id="", message_id_digest="", attachment_digest=""),
        )


@pytest.mark.django_db
class TestMailDedupLedgerStore:
    def setup_method(self):
        self.builder = MessageBuilder()
        self.store = MailDedupLedgerStore()
        self.account = MailAccountFactory()
        self.rule = MailRuleFactory(account=self.account)

    def test_record_then_is_consumed(self):
        message = self.builder.create_message(message_id="<one@example.com>")
        fingerprint = message_fingerprint(message)

        assert not self.store.is_consumed(account=self.account, fingerprint=fingerprint)

        self.store.record(
            account=self.account,
            rule=self.rule,
            message=message,
            fingerprint=fingerprint,
            status="SUCCESS",
        )

        assert self.store.is_consumed(account=self.account, fingerprint=fingerprint)
        entry = MailDedupLedger.objects.get()
        assert entry.status == "SUCCESS"
        assert entry.message_id == "one@example.com"
        assert entry.uid == message.uid
        assert entry.expires_at > timezone.now()

    def test_failed_entry_does_not_suppress(self):
        message = self.builder.create_message(message_id="<fail@example.com>")
        fingerprint = message_fingerprint(message)

        self.store.record(
            account=self.account,
            rule=self.rule,
            message=message,
            fingerprint=fingerprint,
            status="FAILED",
            error="boom",
        )
        assert not self.store.is_consumed(
            account=self.account,
            fingerprint=fingerprint,
        )

        # A later success for the same logical mail replaces the failure
        self.store.record(
            account=self.account,
            rule=self.rule,
            message=message,
            fingerprint=fingerprint,
            status="SUCCESS",
        )
        assert self.store.is_consumed(account=self.account, fingerprint=fingerprint)
        assert MailDedupLedger.objects.count() == 1
        assert MailDedupLedger.objects.get().status == "SUCCESS"

    def test_different_accounts_do_not_suppress_each_other(self):
        other_account = MailAccountFactory()
        message = self.builder.create_message(message_id="<shared@example.com>")
        fingerprint = message_fingerprint(message)

        self.store.record(
            account=self.account,
            rule=self.rule,
            message=message,
            fingerprint=fingerprint,
            status="SUCCESS",
        )

        assert not self.store.is_consumed(
            account=other_account,
            fingerprint=fingerprint,
        )

    def test_same_message_id_different_attachments_not_suppressed(self):
        original = self.builder.create_message(
            message_id="<rev@example.com>",
            attachments=[_AttachmentDef(content=b"original PDF")],
        )
        self.store.record(
            account=self.account,
            rule=self.rule,
            message=original,
            fingerprint=message_fingerprint(original),
            status="SUCCESS",
        )

        revised = self.builder.create_message(
            message_id="<rev@example.com>",
            attachments=[_AttachmentDef(content=b"revised PDF with new content")],
        )
        assert not self.store.is_consumed(
            account=self.account,
            fingerprint=message_fingerprint(revised),
        )

    def test_message_without_message_id_matched_on_attachment_digest(self):
        first = self.builder.create_message(
            no_message_id=True,
            attachments=[_AttachmentDef(content=b"no header here")],
        )
        second = self.builder.create_message(
            no_message_id=True,
            attachments=[_AttachmentDef(content=b"no header here")],
        )
        fingerprint = message_fingerprint(first)
        assert fingerprint.message_id_digest == ""

        self.store.record(
            account=self.account,
            rule=self.rule,
            message=first,
            fingerprint=fingerprint,
            status="SUCCESS",
        )
        assert self.store.is_consumed(
            account=self.account,
            fingerprint=message_fingerprint(second),
        )

    def test_unusable_fingerprint_is_ignored(self):
        # No Message-ID and no attachments: the ledger must not record or
        # suppress these mails, leaving them to the UID-based path.
        first = self.builder.create_message(no_message_id=True, attachments=[])
        second = self.builder.create_message(no_message_id=True, attachments=[])
        fingerprint = message_fingerprint(first)

        assert (
            self.store.record(
                account=self.account,
                rule=self.rule,
                message=first,
                fingerprint=fingerprint,
                status="SUCCESS",
            )
            is None
        )
        assert not self.store.is_consumed(
            account=self.account,
            fingerprint=message_fingerprint(second),
        )
        assert MailDedupLedger.objects.count() == 0

    def test_expired_entry_does_not_suppress(self):
        message = self.builder.create_message(message_id="<old@example.com>")
        fingerprint = message_fingerprint(message)
        entry = self.store.record(
            account=self.account,
            rule=self.rule,
            message=message,
            fingerprint=fingerprint,
            status="SUCCESS",
        )
        entry.expires_at = timezone.now() - timedelta(minutes=1)
        entry.save()

        assert not self.store.is_consumed(
            account=self.account,
            fingerprint=fingerprint,
        )

    def test_purge_expired_removes_only_expired_entries(self):
        fresh = self.builder.create_message(message_id="<fresh@example.com>")
        stale = self.builder.create_message(message_id="<stale@example.com>")
        self.store.record(
            account=self.account,
            rule=self.rule,
            message=fresh,
            fingerprint=message_fingerprint(fresh),
            status="SUCCESS",
        )
        stale_entry = self.store.record(
            account=self.account,
            rule=self.rule,
            message=stale,
            fingerprint=message_fingerprint(stale),
            status="SUCCESS",
        )
        stale_entry.expires_at = timezone.now() - timedelta(days=1)
        stale_entry.save()

        deleted = self.store.purge_expired()

        assert deleted == 1
        assert MailDedupLedger.objects.count() == 1
        assert MailDedupLedger.objects.get().message_id == "fresh@example.com"

    def test_unique_fingerprint_per_account_allows_same_mail_two_accounts(self):
        other_account = MailAccountFactory()
        message = self.builder.create_message(message_id="<dup@example.com>")
        fingerprint = message_fingerprint(message)

        self.store.record(
            account=self.account,
            rule=self.rule,
            message=message,
            fingerprint=fingerprint,
            status="SUCCESS",
        )
        # Same fingerprint on a different account must not violate the
        # account-scoped unique constraint
        self.store.record(
            account=other_account,
            rule=MailRuleFactory(account=other_account),
            message=message,
            fingerprint=fingerprint,
            status="SUCCESS",
        )
        assert MailDedupLedger.objects.count() == 2


@pytest.mark.django_db
class TestPurgeMailDedupLedgerTask:
    def test_purge_task_delegates_to_store(self):
        with mock.patch.object(
            MailDedupLedgerStore,
            "purge_expired",
            return_value=3,
        ) as mocked:
            result = tasks.purge_mail_dedup_ledger()

        mocked.assert_called_once()
        assert result == "Purged 3 expired mail deduplication ledger entr(ies)."
