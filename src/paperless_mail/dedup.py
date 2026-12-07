import hashlib
from dataclasses import dataclass
from datetime import timedelta

from django.conf import settings
from django.db.models import Q
from django.utils import timezone
from imap_tools import MailMessage

from paperless_mail.models import MailAccount
from paperless_mail.models import MailDedupLedger

# Statuses that represent a fully handled mail and therefore suppress another
# consumption of the same logical mail. FAILED entries deliberately do not
# suppress: a failed or interrupted consumption must be retried.
SUPPRESSING_STATUSES = ("SUCCESS", "PROCESSED_WO_CONSUMPTION")

# Digest of a mail carrying no attachments at all.
EMPTY_ATTACHMENT_DIGEST = hashlib.sha256(b"").hexdigest()


@dataclass(frozen=True)
class MailFingerprint:
    """
    The stable identity of a mail, independent of its IMAP UID.

    ``message_id`` is the raw normalized Message-ID (possibly empty),
    ``message_id_digest`` its SHA-256 hex digest (empty when no Message-ID is
    available) and ``attachment_digest`` a SHA-256 hex digest over the mail's
    ordered attachment payloads.
    """

    message_id: str
    message_id_digest: str
    attachment_digest: str


def normalize_message_id(raw_message_id: str | None) -> str:
    """
    Normalizes an RFC 5322 Message-ID for comparison.

    Providers may resend or re-store the same mail with cosmetic header
    differences (surrounding whitespace, casing of the domain part), so the
    value is stripped, angle brackets are removed and it is case-folded.
    """
    if not raw_message_id:
        return ""
    return raw_message_id.strip().strip("<>").strip().casefold()


def message_fingerprint(message: MailMessage) -> MailFingerprint:
    """
    Builds the UID-independent :class:`MailFingerprint` for a fetched mail.

    The attachment digest is computed over every attachment payload, in
    message order, with each payload length-prefixed so two different sets of
    attachments cannot collide. Mails without attachments therefore share a
    single well-known digest, which is only ever compared within one account
    (and, for mails carrying a Message-ID, together with that Message-ID).
    """
    normalized = normalize_message_id(message.obj.get("Message-ID"))
    message_id_digest = (
        hashlib.sha256(normalized.encode("utf-8")).hexdigest() if normalized else ""
    )

    digest = hashlib.sha256()
    for attachment in message.attachments:
        payload = attachment.payload
        digest.update(len(payload).to_bytes(8, byteorder="big"))
        digest.update(payload)
    attachment_digest = digest.hexdigest()

    return MailFingerprint(
        message_id=normalized,
        message_id_digest=message_id_digest,
        attachment_digest=attachment_digest,
    )


def is_fingerprint_usable(fingerprint: MailFingerprint) -> bool:
    """
    Returns whether a fingerprint can distinguish one mail from another.

    A mail without a Message-ID and without attachments has neither a header
    identity nor content to hash: matching on it would conflate unrelated
    mails of the same shape, so such mails rely solely on the existing
    UID-based ProcessedMail path instead of the ledger. A malformed
    fingerprint missing its attachment digest entirely (e.g. a task queued by
    an older version) is treated the same way rather than written as junk.
    """
    return bool(fingerprint.message_id_digest) or (
        bool(fingerprint.attachment_digest)
        and fingerprint.attachment_digest != EMPTY_ATTACHMENT_DIGEST
    )


class MailDedupLedgerStore:
    """
    Reads and writes the per-account, time-limited deduplication ledger.
    """

    def is_consumed(
        self,
        *,
        account: MailAccount,
        fingerprint: MailFingerprint,
    ) -> bool:
        """
        Returns True when a non-expired ledger entry records a successful
        handling of the same logical mail for this account.

        A mail carrying a Message-ID is matched on the full fingerprint
        (Message-ID digest and attachment digest), so the same Message-ID with
        genuinely different attachments is not suppressed. A mail without a
        Message-ID is matched on the attachment digest alone. Matching is
        always scoped to the account, so different mail accounts can never
        suppress each other. Mails whose fingerprint cannot distinguish them
        from any other mail never suppress anything.
        """
        if not is_fingerprint_usable(fingerprint):
            return False

        query = Q(
            account=account,
            status__in=SUPPRESSING_STATUSES,
            expires_at__gt=timezone.now(),
            attachment_digest=fingerprint.attachment_digest,
        )
        if fingerprint.message_id_digest:
            query &= Q(message_id_digest=fingerprint.message_id_digest)
        else:
            query &= Q(message_id_digest="")

        return MailDedupLedger.objects.filter(query).exists()

    def record(
        self,
        *,
        account: MailAccount,
        rule,
        message: MailMessage,
        fingerprint: MailFingerprint,
        status: str,
        error: str | None = None,
    ) -> MailDedupLedger | None:
        """
        Upserts the ledger entry for this logical mail.

        Upserting (rather than blindly inserting) keeps retries consistent:
        an earlier FAILED entry for the same mail is replaced by the outcome
        of the retry instead of colliding on the unique constraint. Every
        entry carries an expiry based on the configured retention; only the
        suppressing statuses are ever considered by :meth:`is_consumed`, so a
        FAILED entry neither blocks the retry nor lingers past the retention
        window.

        Returns None without writing anything when the fingerprint cannot
        distinguish the mail from other mails; such mails are protected by the
        UID-based ProcessedMail path instead.
        """
        if not is_fingerprint_usable(fingerprint):
            return None

        now = timezone.now()
        received = message.date
        if timezone.is_naive(received):
            received = timezone.make_aware(received)

        defaults = {
            "owner": rule.owner,
            "message_id": fingerprint.message_id[:998],
            "uid": message.uid,
            "folder": rule.folder,
            "subject": message.subject[:256],
            "received": received,
            "processed": now,
            "expires_at": now + timedelta(days=settings.EMAIL_DEDUP_RETENTION_DAYS),
            "status": status,
            "error": error,
        }

        entry, _ = MailDedupLedger.objects.update_or_create(
            account=account,
            message_id_digest=fingerprint.message_id_digest,
            attachment_digest=fingerprint.attachment_digest,
            defaults=defaults,
        )
        return entry

    def purge_expired(self) -> int:
        """
        Deletes ledger entries whose retention period has elapsed and returns
        the number of rows removed.
        """
        deleted, _ = MailDedupLedger.objects.filter(
            expires_at__lte=timezone.now(),
        ).delete()
        return deleted
