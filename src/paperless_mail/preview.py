"""
Read-only rule preview (dry run) for Paperless mail rules.

The preview answers the administrator's question -- "which mail rule would
this message hit, and what would happen?" -- using only the message metadata
the caller supplies (headers, sender and attachment metadata).  It mirrors the
real processing pipeline in ``paperless_mail.mail.MailAccountHandler``:

* rules are visited in the runner's priority order (``order`` ascending, with
  ``pk`` as the deterministic tie-break the queryset does not guarantee);
* the header/date filters and the action-derived IMAP preconditions are
  evaluated with the same semantics as the criteria built by
  ``make_criterias`` (case-insensitive IMAP substring search, date-age gate,
  unread/unflagged/keyword preconditions);
* attachment filename include/exclude patterns use the exact comma-separated
  ``fnmatch`` rules of ``MailAccountHandler``;
* the cross-rule overlap behaviour is reproduced: a rule only "claims" a
  message for later rules when it would queue at least one consumption task
  (the real ``consumed_messages`` set), a rule that matches but produces no
  documents records ``PROCESSED_WO_CONSUMPTION`` and lets a later overlapping
  rule proceed, and ``stop_processing`` breaks the rule chain once a rule
  queues documents.

Nothing here connects to IMAP, fetches attachment payloads, sets flags,
writes ``ProcessedMail`` rows, queues Celery tasks or creates documents,
tags or correspondents.  The only database access is read-only (rule relation
data, existing ``ProcessedMail`` history and correspondent lookups).

Rules the caller may not view are not evaluated: the view passes only the
visibility-filtered rule set together with redacted ``(id, order)``
placeholders so the priority sequence stays legible without leaking any
sensitive configuration (filters, action parameters, assignments).
"""

from __future__ import annotations

import datetime as dt
import fnmatch
import unicodedata
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from email.utils import parseaddr
from pathlib import Path
from typing import Any

import pathvalidate
from django.utils import timezone
from django.utils.dateparse import parse_date
from django.utils.dateparse import parse_datetime

from documents.models import Correspondent
from documents.parsers import is_mime_type_supported
from paperless_mail.mail import APPLE_MAIL_TAG_COLORS
from paperless_mail.models import MailAccount
from paperless_mail.models import MailRule
from paperless_mail.models import ProcessedMail

# Outcome codes used in per-rule traces and message results.
OUTCOME_DISABLED = "disabled"
OUTCOME_SKIPPED_STOP = "skipped_stop_processing"
OUTCOME_CONFIG_ERROR = "rule_config_error"
OUTCOME_ALREADY_PROCESSED = "already_processed"
OUTCOME_CLAIMED_EARLIER = "claimed_by_earlier_rule"
OUTCOME_WOULD_HANDLE = "would_handle"
OUTCOME_MATCH_NO_CONSUMPTION = "matches_without_consumption"
OUTCOME_NO_MATCH = "no_match"
OUTCOME_HIDDEN = "hidden_no_view_permission"

# Condition codes (stable for callers/tests).
COND_MAXIMUM_AGE = "maximum_age"
COND_FROM = "filter_from"
COND_TO = "filter_to"
COND_SUBJECT = "filter_subject"
COND_BODY = "filter_body"
COND_ACTION_SEEN = "action_unseen"
COND_ACTION_FLAGGED = "action_unflagged"
COND_ACTION_KEYWORD = "action_no_keyword"

_TEXT_CONDITION_LABELS = {
    COND_FROM: "From filter",
    COND_TO: "To filter",
    COND_SUBJECT: "Subject filter",
    COND_BODY: "Body filter",
}

_MAX_TEXT_ACTUAL = 500


@dataclass
class PreviewAttachment:
    """Metadata for one attachment; no payload is ever supplied or read."""

    filename: str
    content_type: str | None = None
    disposition: str = "attachment"
    size: int | None = None

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> PreviewAttachment:
        return cls(
            filename=str(data.get("filename") or ""),
            content_type=(
                str(data["content_type"]) if data.get("content_type") else None
            ),
            disposition=str(data.get("disposition") or "attachment").lower(),
            size=(int(data["size"]) if data.get("size") is not None else None),
        )


@dataclass
class PreviewMessage:
    """A synthetic mail message described entirely by metadata."""

    message_id: str
    uid: str | None = None
    folder: str = "INBOX"
    date: dt.datetime | None = None
    headers: dict[str, str] = field(default_factory=dict)
    sender: str | None = None
    sender_name: str | None = None
    to: str | None = None
    subject: str = ""
    body: str = ""
    seen: bool = False
    flagged: bool = False
    keywords: list[str] = field(default_factory=list)
    gmail_labels: list[str] = field(default_factory=list)
    attachments: list[PreviewAttachment] = field(default_factory=list)

    @property
    def claim_key(self) -> tuple[str, str]:
        """
        The cross-rule identity used by the real run's
        ``consumed_messages`` set: ``(folder, uid)``.  Synthetic messages
        without a UID fall back to their request-local id.
        """
        return self.folder or "INBOX", self.uid or self.message_id

    def header(self, name: str) -> str | None:
        wanted = name.lower()
        for key, value in self.headers.items():
            if key.lower() == wanted:
                return value
        return None

    def from_text(self) -> str:
        return self.sender or self.header("From") or ""

    def to_text(self) -> str:
        return self.to or self.header("To") or ""


def _coerce_datetime(value: Any) -> dt.datetime | None:
    if value is None or isinstance(value, dt.datetime):
        return value
    if isinstance(value, dt.date):
        return dt.datetime(
            value.year,
            value.month,
            value.day,
            tzinfo=timezone.get_current_timezone(),
        )
    if isinstance(value, str):
        parsed = parse_datetime(value)
        if parsed is None:
            parsed_date = parse_date(value)
            if parsed_date is not None:
                parsed = dt.datetime(
                    parsed_date.year,
                    parsed_date.month,
                    parsed_date.day,
                    tzinfo=timezone.get_current_timezone(),
                )
        if parsed is not None and timezone.is_naive(parsed):
            return timezone.make_aware(parsed)
        return parsed
    return None


def normalize_message(
    data: Mapping[str, Any] | PreviewMessage,
    *,
    index: int,
    now: dt.datetime,
) -> PreviewMessage:
    """
    Normalise a request mapping (or an existing :class:`PreviewMessage`) into
    a :class:`PreviewMessage`.  Missing dates default to ``now`` so the
    ``maximum_age`` gate is evaluable; callers that need a fixed age outcome
    should pass explicit dates or set ``maximum_age=0``.
    """
    if isinstance(data, PreviewMessage):
        return data

    attachments = [
        PreviewAttachment.from_data(item)
        for item in data.get("attachments", []) or []
        if isinstance(item, Mapping)
    ]
    headers = data.get("headers") or {}
    if not isinstance(headers, Mapping):
        headers = {}
    keywords = data.get("keywords") or []
    gmail_labels = data.get("gmail_labels") or []
    date = _coerce_datetime(data.get("date")) or now
    message_id = str(data.get("message_id") or data.get("uid") or f"preview-{index}")
    uid = data.get("uid")
    return PreviewMessage(
        message_id=message_id,
        uid=str(uid) if uid is not None else None,
        folder=str(data.get("folder") or "INBOX"),
        date=date,
        headers={str(k): str(v) for k, v in headers.items()},
        sender=(str(data["sender"]) if data.get("sender") else None),
        sender_name=(str(data["sender_name"]) if data.get("sender_name") else None),
        to=(str(data["to"]) if data.get("to") else None),
        subject=str(data.get("subject") or ""),
        body=str(data.get("body") or ""),
        seen=bool(data.get("seen", False)),
        flagged=bool(data.get("flagged", False)),
        keywords=[str(k) for k in keywords],
        gmail_labels=[str(k) for k in gmail_labels],
        attachments=attachments,
    )


# ---------------------------------------------------------------------------
# Condition evaluation (mirrors imap_tools/IMAP SEARCH semantics used by
# MailAccountHandler.make_criterias)
# ---------------------------------------------------------------------------


def _text_condition(
    *,
    code: str,
    expected: str | None,
    actual: str,
) -> dict[str, Any]:
    label = _TEXT_CONDITION_LABELS.get(code, code)
    if not expected:
        return {
            "code": code,
            "label": label,
            "applied": False,
            "passed": True,
            "expected": None,
            "actual": None,
            "match": None,
            "detail": f"Rule does not restrict {label.lower()}; the IMAP search criterion is omitted.",
        }
    needle = expected
    haystack = actual or ""
    passed = needle.lower() in haystack.lower()
    shown_actual = haystack[:_MAX_TEXT_ACTUAL]
    if passed:
        detail = f"{label}: {shown_actual!r} contains {needle!r} (case-insensitive substring)."
    else:
        detail = (
            f"{label}: {shown_actual!r} does not contain {needle!r} "
            "(case-insensitive substring), so the IMAP search would not return this mail."
        )
    return {
        "code": code,
        "label": label,
        "applied": True,
        "passed": passed,
        "expected": needle,
        "actual": shown_actual,
        "match": "case_insensitive_substring",
        "detail": detail,
    }


def _age_condition(
    rule: MailRule,
    message: PreviewMessage,
    now: dt.datetime,
) -> dict[str, Any]:
    max_age = int(rule.maximum_age or 0)
    if max_age <= 0:
        return {
            "code": COND_MAXIMUM_AGE,
            "label": "Maximum age",
            "applied": False,
            "passed": True,
            "expected": None,
            "actual": None,
            "match": None,
            "detail": "maximum_age is 0; no date restriction is applied.",
        }
    today = timezone.localdate(now)
    threshold = today - dt.timedelta(days=max_age)
    message_date = message.date or now
    local_message_date = timezone.localtime(message_date)
    message_day = local_message_date.date()
    passed = message_day >= threshold
    return {
        "code": COND_MAXIMUM_AGE,
        "label": "Maximum age",
        "applied": True,
        "passed": passed,
        "expected": f"message date >= {threshold.isoformat()} (today {today.isoformat()} minus {max_age} days)",
        "actual": message_day.isoformat(),
        "match": "date_gte",
        "detail": (
            f"Message date {message_day.isoformat()} is within the last {max_age} days."
            if passed
            else f"Message date {message_day.isoformat()} is older than the {max_age}-day window starting {threshold.isoformat()}."
        ),
    }


def _boolean_state_condition(
    *,
    code: str,
    label: str,
    expected_desc: str,
    actual_desc: str,
    passed: bool,
    detail: str,
) -> dict[str, Any]:
    return {
        "code": code,
        "label": label,
        "applied": True,
        "passed": passed,
        "expected": expected_desc,
        "actual": actual_desc,
        "match": "imap_flag_state",
        "detail": detail,
    }


def _action_plan(
    rule: MailRule,
    *,
    supports_gmail_labels: bool,
) -> tuple[dict[str, Any] | None, list[str], str | None]:
    """
    Build the simulated mail action for a rule.

    Returns ``(action_plan, warnings, fatal_error)``.  A fatal error mirrors
    the exception ``make_criterias``/``get_rule_action`` raises while building
    the IMAP criteria, which aborts that rule before any mail is fetched
    (the account handler logs and continues with the next rule).
    """
    action = int(rule.action)
    base: dict[str, Any] = {
        "type": action,
        "label": rule.get_action_display(),
        "parameter": rule.action_parameter or None,
    }
    warnings: list[str] = []

    if action == MailRule.MailAction.DELETE:
        base["imap_effect"] = "delete_message"
        return base, warnings, None

    if action == MailRule.MailAction.MARK_READ:
        base["imap_effect"] = "set_seen"
        return base, warnings, None

    if action == MailRule.MailAction.FLAG:
        base["imap_effect"] = "set_flagged"
        return base, warnings, None

    if action == MailRule.MailAction.MOVE:
        parameter = (rule.action_parameter or "").strip()
        base["imap_effect"] = "move_to_folder"
        base["target_folder"] = parameter or None
        if not parameter:
            # The criteria build tolerates an empty parameter; the failure
            # happens later in the post-consume IMAP move task.
            warnings.append(
                "MOVE action has no action_parameter (destination folder); "
                "the real post-consume action would fail and record FAILED.",
            )
        return base, warnings, None

    if action == MailRule.MailAction.TAG:
        parameter = rule.action_parameter or ""
        if "apple:" in parameter.lower():
            color = parameter.split(":", 1)[1].strip().lower()
            if color not in APPLE_MAIL_TAG_COLORS:
                return (
                    None,
                    warnings,
                    (
                        f"Invalid Apple Mail tag color {color!r}; "
                        "valid colors: "
                        f"{', '.join(sorted(APPLE_MAIL_TAG_COLORS))}."
                    ),
                )
            base["imap_effect"] = "set_apple_mail_color"
            base["apple_color"] = color
            return base, warnings, None

        keyword = parameter
        if not keyword:
            return (
                None,
                warnings,
                "TAG action requires an action_parameter (IMAP keyword / Gmail label).",
            )
        base["imap_effect"] = "add_keyword"
        base["keyword"] = keyword
        base["supports_gmail_labels"] = supports_gmail_labels
        return base, warnings, None

    return (
        None,
        warnings,
        f"Unknown mail action {action!r}; get_rule_action would raise NotImplementedError.",
    )


def _state_conditions(
    rule: MailRule,
    message: PreviewMessage,
    action_plan: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Evaluate the action-derived IMAP preconditions from
    ``BaseMailAction.get_criteria`` (MARK_READ -> unread, FLAG/Apple tag ->
    unflagged, TAG -> keyword/label absent).
    """
    effect = action_plan.get("imap_effect")
    conditions: list[dict[str, Any]] = []

    if effect == "set_seen":
        conditions.append(
            _boolean_state_condition(
                code=COND_ACTION_SEEN,
                label="Action precondition: mark-as-read selects unread mail",
                expected_desc="seen=False (message must be unread)",
                actual_desc=f"seen={message.seen}",
                passed=not message.seen,
                detail=(
                    "Message is unread, so the MARK_READ rule's IMAP criteria include UNSEEN."
                    if not message.seen
                    else "Message is already read; the MARK_READ action's UNSEEN criterion excludes it."
                ),
            ),
        )
    elif effect in {"set_flagged", "set_apple_mail_color"}:
        conditions.append(
            _boolean_state_condition(
                code=COND_ACTION_FLAGGED,
                label="Action precondition: flag/Apple-tag selects unflagged mail",
                expected_desc="flagged=False (message must not already be flagged)",
                actual_desc=f"flagged={message.flagged}",
                passed=not message.flagged,
                detail=(
                    "Message is not flagged, so the action's UNFLAGGED criterion matches."
                    if not message.flagged
                    else "Message is already flagged; the action's UNFLAGGED criterion excludes it."
                ),
            ),
        )
    elif effect == "add_keyword":
        keyword = str(action_plan["keyword"])
        keyword_present = any(
            keyword.lower() == existing.lower() for existing in message.keywords
        )
        label_present = any(
            keyword.lower() == label.lower() for label in message.gmail_labels
        )
        gmail_supported = bool(action_plan.get("supports_gmail_labels"))
        passed = not keyword_present and not (gmail_supported and label_present)
        actual_parts = [f"keywords={list(message.keywords)}"]
        if gmail_supported:
            actual_parts.append(f"gmail_labels={list(message.gmail_labels)}")
        expected = f"no keyword {keyword!r}"
        if gmail_supported:
            expected += f" and no Gmail label {keyword!r}"
        if keyword_present or (gmail_supported and label_present):
            detail = (
                f"Message already carries keyword/label {keyword!r}; the TAG action's "
                "exclusion criteria (no_keyword / NOT gmail_label) exclude it."
            )
        else:
            detail = (
                f"Message does not carry keyword {keyword!r}"
                + (" or the matching Gmail label" if gmail_supported else "")
                + "; the TAG rule's criteria match."
            )
        conditions.append(
            _boolean_state_condition(
                code=COND_ACTION_KEYWORD,
                label="Action precondition: tag action selects mail without the tag",
                expected_desc=expected,
                actual_desc="; ".join(actual_parts),
                passed=passed,
                detail=detail,
            ),
        )
    return conditions


# ---------------------------------------------------------------------------
# Attachment filename filtering (exact port of MailAccountHandler helpers)
# ---------------------------------------------------------------------------


def filename_include_matches(
    filter_value: str | None,
    filename: str,
) -> bool:
    """Mirror ``MailAccountHandler.filename_inclusion_matches``."""
    if filter_value:
        patterns = filter_value.split(",")
        lowered_name = filename.lower()
        for pattern in patterns:
            if pattern and fnmatch.fnmatch(lowered_name, pattern.lower()):
                return True
        return False
    return True


def filename_exclude_matches(
    filter_value: str | None,
    filename: str,
) -> bool:
    """Mirror ``MailAccountHandler.filename_exclusion_matches``."""
    if filter_value:
        patterns = filter_value.split(",")
        lowered_name = filename.lower()
        for pattern in patterns:
            if pattern and fnmatch.fnmatch(lowered_name, pattern.lower()):
                return True
    return False


def _plan_attachments(
    rule: MailRule,
    message: PreviewMessage,
) -> dict[str, Any]:
    """
    Evaluate the per-attachment gates ``_build_attachment_tasks`` applies:
    content disposition (when ATTACHMENTS_ONLY), comma-separated include/exclude
    wildcard patterns and a declared-type MIME advisory.  Payload magic sniffing
    cannot run without downloading the attachment, so it is reported as pending.
    """
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for attachment in message.attachments:
        entry: dict[str, Any] = {
            "filename": attachment.filename,
            "content_type": attachment.content_type,
            "disposition": attachment.disposition,
            "size": attachment.size,
        }

        if (
            attachment.disposition != "attachment"
            and int(rule.attachment_type)
            == MailRule.AttachmentProcessing.ATTACHMENTS_ONLY
        ):
            entry["selected"] = False
            entry["skip_reason"] = (
                "inline disposition ignored because attachment_type=ATTACHMENTS_ONLY"
            )
            skipped.append(entry)
            continue

        if not filename_include_matches(
            rule.filter_attachment_filename_include,
            attachment.filename,
        ):
            entry["selected"] = False
            entry["skip_reason"] = (
                f"filename does not match include pattern(s) "
                f"{rule.filter_attachment_filename_include!r}"
            )
            skipped.append(entry)
            continue

        if filename_exclude_matches(
            rule.filter_attachment_filename_exclude,
            attachment.filename,
        ):
            entry["selected"] = False
            entry["skip_reason"] = (
                f"filename matches exclude pattern(s) "
                f"{rule.filter_attachment_filename_exclude!r}"
            )
            skipped.append(entry)
            continue

        mime_supported: bool | None = None
        if attachment.content_type:
            try:
                mime_supported = is_mime_type_supported(attachment.content_type)
            except Exception:  # pragma: no cover - defensive, registry is stable
                mime_supported = None
        entry["selected"] = True
        entry["mime_declared_supported"] = mime_supported
        entry["mime_check"] = (
            "Real run sniffs the payload with libmagic and only queues supported "
            "MIME types; metadata-only preview cannot perform that check."
        )
        selected.append(entry)

    return {
        "selected": selected,
        "skipped": skipped,
        "selected_count": len(selected),
        "total_count": len(message.attachments),
    }


# ---------------------------------------------------------------------------
# Document projection (metadata the real consumption tasks would receive;
# nothing is constructed or saved)
# ---------------------------------------------------------------------------


def _correspondent_plan(
    rule: MailRule,
    message: PreviewMessage,
) -> dict[str, Any] | None:
    source = int(rule.assign_correspondent_from)
    source_labels: dict[int, str] = {
        int(MailRule.CorrespondentSource.FROM_NOTHING): "from_nothing",
        int(MailRule.CorrespondentSource.FROM_EMAIL): "from_email",
        int(MailRule.CorrespondentSource.FROM_NAME): "from_name",
        int(MailRule.CorrespondentSource.FROM_CUSTOM): "custom",
    }
    if source == MailRule.CorrespondentSource.FROM_NOTHING:
        return None

    if source == MailRule.CorrespondentSource.FROM_CUSTOM:
        correspondent = rule.assign_correspondent
        if correspondent is None:
            return None
        return {
            "id": correspondent.pk,
            "name": correspondent.name,
            "source": source_labels[source],
            "existing": True,
            "would_create": False,
        }

    raw_from = message.header("From") or message.from_text()
    display_name, address = parseaddr(raw_from)
    email_address = message.sender or address or ""
    name = message.sender_name or display_name or ""
    lookup_name = (
        email_address
        if source == MailRule.CorrespondentSource.FROM_EMAIL
        else (name or email_address)
    )
    if not lookup_name:
        return None

    # Read-only analogue of MailAccountHandler._correspondent_from_name's
    # get_or_create: report whether the correspondent already exists instead
    # of creating it.
    existing = Correspondent.objects.filter(name=lookup_name).first()
    return {
        "id": existing.pk if existing is not None else None,
        "name": lookup_name,
        "source": source_labels[source],
        "existing": existing is not None,
        "would_create": existing is None,
    }


def _tag_summaries(rule: MailRule) -> list[dict[str, Any]]:
    return [{"id": tag.pk, "name": tag.name} for tag in rule.assign_tags.all()]


def _document_type_plan(rule: MailRule) -> dict[str, Any] | None:
    document_type = rule.assign_document_type
    if document_type is None:
        return None
    return {"id": document_type.pk, "name": document_type.name}


def _build_document_plans(
    rule: MailRule,
    message: PreviewMessage,
    attachment_plan: dict[str, Any],
    tags: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Project the ``DocumentMetadataOverrides`` the real run would build for each
    queued consumption task (see ``_build_eml_task`` /
    ``_build_attachment_tasks``).
    """
    plans: list[dict[str, Any]] = []
    scope = int(rule.consumption_scope)
    correspondent = _correspondent_plan(rule, message)
    document_type = _document_type_plan(rule)

    if scope in {
        MailRule.ConsumptionScope.EML_ONLY,
        MailRule.ConsumptionScope.EVERYTHING,
    }:
        eml_filename = pathvalidate.sanitize_filename(
            unicodedata.normalize(
                "NFC",
                f"{message.subject or message.message_id}.eml",
            ),
        )
        plans.append(
            {
                "kind": "eml",
                "title": unicodedata.normalize("NFC", message.subject) or None,
                "filename": eml_filename,
                "correspondent": correspondent,
                "document_type": document_type,
                "tags": tags,
                # _build_eml_task always assigns the rule owner, independent
                # of assign_owner_from_rule.
                "owner_id": rule.owner_id if rule.owner_id else None,
                "consumption_source": "DocumentSource.MailFetch",
            },
        )

    if scope in {
        MailRule.ConsumptionScope.ATTACHMENTS_ONLY,
        MailRule.ConsumptionScope.EVERYTHING,
    }:
        title_source = int(rule.assign_title_from)
        for attachment in attachment_plan["selected"]:
            filename = attachment["filename"]
            if title_source == MailRule.TitleSource.FROM_SUBJECT:
                title: str | None = (
                    unicodedata.normalize("NFC", message.subject) or None
                )
            elif title_source == MailRule.TitleSource.FROM_FILENAME:
                title = unicodedata.normalize("NFC", Path(filename).stem)
            else:
                title = None
            safe_filename = pathvalidate.sanitize_filename(
                unicodedata.normalize("NFC", filename),
            )
            plans.append(
                {
                    "kind": "attachment",
                    "filename": safe_filename or filename,
                    "original_filename": filename,
                    "title": title,
                    "correspondent": correspondent,
                    "document_type": document_type,
                    "tags": tags,
                    # _build_attachment_tasks honours assign_owner_from_rule.
                    "owner_id": (
                        rule.owner_id
                        if rule.assign_owner_from_rule and rule.owner_id
                        else None
                    ),
                    "consumption_source": "DocumentSource.MailFetch",
                },
            )

    return plans


def rule_config_snapshot(rule: MailRule) -> dict[str, Any]:
    """Full, JSON-safe configuration of a rule the caller may view."""
    account = getattr(rule, "account", None)
    assigned_correspondent = rule.assign_correspondent
    return {
        "id": rule.pk,
        "name": rule.name,
        "order": rule.order,
        "enabled": rule.enabled,
        "account_id": rule.account_id,
        "account_name": account.name if account is not None else None,
        "folder": rule.folder,
        "filters": {
            "from": rule.filter_from,
            "to": rule.filter_to,
            "subject": rule.filter_subject,
            "body": rule.filter_body,
            "attachment_filename_include": rule.filter_attachment_filename_include,
            "attachment_filename_exclude": rule.filter_attachment_filename_exclude,
            "maximum_age": rule.maximum_age,
        },
        "attachment_type": int(rule.attachment_type),
        "attachment_type_label": rule.get_attachment_type_display(),
        "consumption_scope": int(rule.consumption_scope),
        "consumption_scope_label": rule.get_consumption_scope_display(),
        "pdf_layout": int(rule.pdf_layout),
        "action": int(rule.action),
        "action_label": rule.get_action_display(),
        "action_parameter": rule.action_parameter,
        "assign": {
            "title_from": int(rule.assign_title_from),
            "title_from_label": rule.get_assign_title_from_display(),
            "tags": _tag_summaries(rule),
            "document_type": _document_type_plan(rule),
            "correspondent_from": int(rule.assign_correspondent_from),
            "correspondent_from_label": rule.get_assign_correspondent_from_display(),
            "correspondent": (
                {
                    "id": assigned_correspondent.pk,
                    "name": assigned_correspondent.name,
                }
                if assigned_correspondent is not None
                else None
            ),
            "assign_owner_from_rule": rule.assign_owner_from_rule,
            "owner_id": rule.owner_id,
        },
        "stop_processing": rule.stop_processing,
    }


def hidden_rule_stub(rule_id: int, order: int) -> dict[str, Any]:
    """Redacted placeholder for a rule the caller has no view permission for."""
    return {"id": rule_id, "order": order, "hidden": True}


def _failed_condition_codes(conditions: Sequence[Mapping[str, Any]]) -> list[str]:
    return [c["code"] for c in conditions if c.get("applied") and not c.get("passed")]


def _rejection_reasons(conditions: Sequence[Mapping[str, Any]]) -> list[str]:
    return [c["detail"] for c in conditions if c.get("applied") and not c.get("passed")]


def evaluate_rule_message(
    rule: MailRule,
    message: PreviewMessage,
    *,
    now: dt.datetime,
    action_plan: dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Evaluate a single rule against a single message at the IMAP-criteria level
    and project the attachment/consumption plan.  This does not model the
    cross-rule claim/stop state; :func:`preview_mail_messages` adds that.
    """
    conditions = [
        _age_condition(rule, message, now),
        _text_condition(
            code=COND_FROM,
            expected=rule.filter_from,
            actual=message.from_text(),
        ),
        _text_condition(
            code=COND_TO,
            expected=rule.filter_to,
            actual=message.to_text(),
        ),
        _text_condition(
            code=COND_SUBJECT,
            expected=rule.filter_subject,
            actual=message.subject,
        ),
        _text_condition(code=COND_BODY, expected=rule.filter_body, actual=message.body),
    ]
    if action_plan is not None:
        conditions.extend(_state_conditions(rule, message, action_plan))

    fetch_matched = all(c["passed"] for c in conditions if c["applied"])
    trace: dict[str, Any] = {
        "rule_id": rule.pk,
        "order": rule.order,
        "rule_name": rule.name,
        "hidden": False,
        "conditions": conditions,
        "failed_condition_codes": _failed_condition_codes(conditions),
        "rejection_reasons": _rejection_reasons(conditions),
        "fetch_matched": fetch_matched,
        "attachment_plan": None,
        "document_plans": [],
        "queued_document_count": 0,
        "final_action": action_plan,
        "warnings": [],
        "note": None,
        "claimed_by_rule_id": None,
        "outcome": OUTCOME_NO_MATCH,
    }
    if not fetch_matched:
        trace["note"] = (
            "The rule's IMAP search criteria would not return this message, "
            "so the real run would never fetch or inspect its attachments."
        )
        return trace

    attachment_plan = _plan_attachments(rule, message)
    tags = _tag_summaries(rule)
    document_plans = _build_document_plans(
        rule,
        message,
        attachment_plan,
        tags,
    )
    trace["attachment_plan"] = attachment_plan
    trace["document_plans"] = document_plans
    trace["queued_document_count"] = len(document_plans)

    if (
        message.uid
        and ProcessedMail.objects.filter(
            rule=rule,
            folder=message.folder,
            uid=message.uid,
        ).exists()
    ):
        trace["outcome"] = OUTCOME_ALREADY_PROCESSED
        trace["note"] = (
            "A ProcessedMail row already exists for this rule/folder/UID; the "
            "real run skips the message before handling it."
        )
        trace["document_plans"] = []
        trace["queued_document_count"] = 0
        return trace

    if not document_plans:
        trace["outcome"] = OUTCOME_MATCH_NO_CONSUMPTION
        trace["note"] = (
            "Criteria match but no document would be queued (e.g. "
            "ATTACHMENTS_ONLY with no usable attachments). The real run records "
            "PROCESSED_WO_CONSUMPTION and does not add the message to "
            "consumed_messages, so a later overlapping rule may still process it."
        )
    else:
        trace["outcome"] = OUTCOME_WOULD_HANDLE
        trace["note"] = (
            "The real run would fetch this message, queue the listed consumption "
            "task(s), and after consumption run the mail action."
        )
    return trace


def preview_mail_messages(
    *,
    messages: Sequence[Mapping[str, Any] | PreviewMessage],
    rules: Sequence[MailRule],
    hidden_rules: Sequence[Mapping[str, Any]] = (),
    account: MailAccount | None = None,
    now: dt.datetime | None = None,
    supports_gmail_labels: bool = False,
) -> dict[str, Any]:
    """
    Build the full read-only preview report for ``messages`` against the
    visibility-filtered ``rules`` (already ordered by priority).

    ``hidden_rules`` carries ``{"id", "order"}`` placeholders for rules the
    caller cannot view; they occupy their priority position in the output but
    are never evaluated and expose no configuration.

    Performs read-only ORM queries only and never touches IMAP or the
    consumption pipeline.
    """
    current_now = now or timezone.now()
    normalized = [
        normalize_message(message, index=index, now=current_now)
        for index, message in enumerate(messages)
    ]

    # Merge evaluable rules and redacted placeholders into one priority-ordered
    # slot list.  The runner orders by "order" only; pk/id is the deterministic
    # tie-break.
    slots: list[dict[str, Any]] = []
    for rule in rules:
        slots.append(
            {
                "kind": "rule",
                "order": int(rule.order),
                "sort_id": rule.pk,
                "rule": rule,
            },
        )
    for hidden in hidden_rules:
        slots.append(
            {
                "kind": "hidden",
                "order": int(hidden["order"]),
                "sort_id": int(hidden["id"]),
                "id": int(hidden["id"]),
            },
        )
    slots.sort(key=lambda slot: (slot["order"], slot["sort_id"]))

    prepared: list[dict[str, Any]] = []
    for slot in slots:
        if slot["kind"] == "hidden":
            prepared.append(
                {"slot": slot, "rule": None, "action_plan": None, "fatal": None},
            )
            continue
        rule = slot["rule"]
        action_plan, warnings, fatal = _action_plan(
            rule,
            supports_gmail_labels=supports_gmail_labels,
        )
        prepared.append(
            {
                "slot": slot,
                "rule": rule,
                "action_plan": action_plan,
                "warnings": warnings,
                "fatal": fatal,
            },
        )

    # Matrix traces[message_index][slot_index], built with the rule outer loop
    # so cross-rule claiming and stop_processing reproduce the real run.
    traces: list[list[dict[str, Any] | None]] = [
        [None] * len(prepared) for _ in normalized
    ]
    claim_owner: dict[tuple[str, str], int] = {}
    stop_after_rule_id: int | None = None
    stopping_rule_ids: list[int] = []
    disabled_rule_ids: list[int] = []

    for slot_index, prep in enumerate(prepared):
        slot = prep["slot"]
        if slot["kind"] == "hidden":
            for message_index in range(len(normalized)):
                traces[message_index][slot_index] = {
                    "rule_id": slot["id"],
                    "order": slot["order"],
                    "hidden": True,
                }
            continue

        rule: MailRule = prep["rule"]

        if stop_after_rule_id is not None:
            for message_index in range(len(normalized)):
                traces[message_index][slot_index] = {
                    "rule_id": rule.pk,
                    "order": rule.order,
                    "rule_name": rule.name,
                    "hidden": False,
                    "outcome": OUTCOME_SKIPPED_STOP,
                    "conditions": [],
                    "failed_condition_codes": [],
                    "rejection_reasons": [],
                    "fetch_matched": None,
                    "attachment_plan": None,
                    "document_plans": [],
                    "queued_document_count": 0,
                    "final_action": None,
                    "warnings": [],
                    "note": (
                        f"An earlier rule (id={stop_after_rule_id}) queued documents "
                        "and has stop_processing enabled; the account handler breaks "
                        "the rule loop before this rule runs."
                    ),
                    "claimed_by_rule_id": None,
                }
            continue

        if not rule.enabled:
            disabled_rule_ids.append(rule.pk)
            for message_index in range(len(normalized)):
                traces[message_index][slot_index] = {
                    "rule_id": rule.pk,
                    "order": rule.order,
                    "rule_name": rule.name,
                    "hidden": False,
                    "outcome": OUTCOME_DISABLED,
                    "conditions": [],
                    "failed_condition_codes": [],
                    "rejection_reasons": [],
                    "fetch_matched": None,
                    "attachment_plan": None,
                    "document_plans": [],
                    "queued_document_count": 0,
                    "final_action": None,
                    "warnings": [],
                    "note": "Rule is disabled; the runner logs and skips it.",
                    "claimed_by_rule_id": None,
                }
            continue

        if prep["fatal"] is not None:
            for message_index in range(len(normalized)):
                traces[message_index][slot_index] = {
                    "rule_id": rule.pk,
                    "order": rule.order,
                    "rule_name": rule.name,
                    "hidden": False,
                    "outcome": OUTCOME_CONFIG_ERROR,
                    "conditions": [],
                    "failed_condition_codes": [],
                    "rejection_reasons": [prep["fatal"]],
                    "fetch_matched": None,
                    "attachment_plan": None,
                    "document_plans": [],
                    "queued_document_count": 0,
                    "final_action": None,
                    "warnings": prep["warnings"],
                    "note": (
                        "Building the rule's IMAP criteria raises for this "
                        "configuration; the real account handler catches the error "
                        "for this rule and continues with the next rule."
                    ),
                    "claimed_by_rule_id": None,
                }
            continue

        rule_queued_any = False
        for message_index, message in enumerate(normalized):
            trace = evaluate_rule_message(
                rule,
                message,
                now=current_now,
                action_plan=prep["action_plan"],
            )
            trace["warnings"] = list(prep["warnings"]) + list(trace.get("warnings", []))

            key = message.claim_key
            if trace["outcome"] == OUTCOME_WOULD_HANDLE and key in claim_owner:
                # Defensive: the claim map is populated by earlier slots, and
                # this slot runs after them; evaluate_rule_message does not know
                # about claims, so downgrade here.
                trace["outcome"] = OUTCOME_CLAIMED_EARLIER
                trace["claimed_by_rule_id"] = claim_owner[key]
                trace["document_plans"] = []
                trace["queued_document_count"] = 0
                trace["final_action"] = None
                trace["note"] = (
                    f"Message was already queued by earlier rule id="
                    f"{claim_owner[key]} in this run; the shared consumed_messages "
                    "set makes later rules skip it."
                )
            elif trace["outcome"] == OUTCOME_WOULD_HANDLE:
                claim_owner[key] = rule.pk
                rule_queued_any = True

            traces[message_index][slot_index] = trace

        if rule_queued_any and rule.stop_processing:
            stop_after_rule_id = rule.pk
            stopping_rule_ids.append(rule.pk)

    # Assemble message-centric reports.
    message_reports: list[dict[str, Any]] = []
    handled_count = 0
    total_documents = 0
    for message_index, message in enumerate(normalized):
        evaluations = traces[message_index]
        winner_trace: dict[str, Any] | None = None
        winner_slot: dict[str, Any] | None = None
        for slot_index, trace in enumerate(evaluations):
            if trace is not None and trace.get("outcome") == OUTCOME_WOULD_HANDLE:
                winner_trace = trace
                winner_slot = prepared[slot_index]["slot"]
                break

        notes: list[str] = []
        if hidden_rules:
            notes.append(
                f"{len(hidden_rules)} rule(s) are not viewable by the caller and "
                "were excluded from evaluation; results reflect visible rules only.",
            )

        if (
            winner_trace is not None
            and winner_slot is not None
            and winner_slot["kind"] == "rule"
        ):
            handled_count += 1
            total_documents += int(winner_trace["queued_document_count"])
            result = {
                "status": "handled",
                "winning_rule_id": winner_trace["rule_id"],
                "winning_rule_name": winner_trace["rule_name"],
                "final_action": winner_trace["final_action"],
                "document_plans": winner_trace["document_plans"],
                "queued_document_count": winner_trace["queued_document_count"],
                "notes": notes,
            }
        else:
            result = {
                "status": "no_matching_visible_rule",
                "winning_rule_id": None,
                "winning_rule_name": None,
                "final_action": None,
                "document_plans": [],
                "queued_document_count": 0,
                "notes": [
                    *notes,
                    (
                        "No visible rule would queue a document for this message; "
                        "the real run would leave it unconsumed by the evaluated rules."
                    ),
                ],
            }

        message_reports.append(
            {
                "message_id": message.message_id,
                "uid": message.uid,
                "folder": message.folder,
                "date": message.date.isoformat() if message.date else None,
                "from": message.from_text() or None,
                "to": message.to_text() or None,
                "subject": message.subject or None,
                "body_excerpt": message.body[:200] if message.body else None,
                "attachment_count": len(message.attachments),
                "attachments": [
                    {
                        "filename": attachment.filename,
                        "content_type": attachment.content_type,
                        "disposition": attachment.disposition,
                        "size": attachment.size,
                    }
                    for attachment in message.attachments
                ],
                "evaluations": evaluations,
                "result": result,
            },
        )

    rules_report: list[dict[str, Any]] = []
    for slot in slots:
        if slot["kind"] == "hidden":
            rules_report.append(hidden_rule_stub(slot["id"], slot["order"]))
        else:
            rules_report.append(rule_config_snapshot(slot["rule"]))

    return {
        "read_only": True,
        "generated_at": current_now.isoformat(),
        "now": current_now.isoformat(),
        "account": (
            {"id": account.pk, "name": account.name} if account is not None else None
        ),
        "supports_gmail_labels": bool(supports_gmail_labels),
        "rules": rules_report,
        "messages": message_reports,
        "summary": {
            "messages": len(normalized),
            "rules_in_priority_order": len(slots),
            "rules_evaluated": len(rules),
            "rules_hidden": len(hidden_rules),
            "disabled_rule_ids": disabled_rule_ids,
            "stop_processing_rule_ids": stopping_rule_ids,
            "messages_handled": handled_count,
            "messages_unmatched": len(normalized) - handled_count,
            "documents_that_would_be_queued": total_documents,
        },
        "side_effects": {
            "read_only": True,
            "imap_connections": 0,
            "messages_marked_read": 0,
            "messages_moved_or_deleted": 0,
            "flags_changed": 0,
            "attachments_downloaded": 0,
            "documents_created": 0,
            "tasks_queued": 0,
            "database_writes": 0,
            "note": (
                "Preview used supplied metadata and read-only ORM queries only; "
                "it never connected to IMAP, fetched payloads, altered flags, wrote "
                "ProcessedMail, queued Celery tasks or created documents, tags or "
                "correspondents."
            ),
        },
    }


def assert_read_only_sql(queries: Sequence[Mapping[str, Any]]) -> None:
    """
    Fail if captured queries contain writes.  Used by tests to prove the
    preview path issues SELECTs only (mirrors the workflow preview helper).
    """
    write_prefixes = (
        "INSERT",
        "UPDATE",
        "DELETE",
        "CREATE",
        "ALTER",
        "DROP",
        "REPLACE",
        "MERGE",
        "GRANT",
        "TRUNCATE",
    )
    writers = [
        query["sql"]
        for query in queries
        if query["sql"].lstrip().upper().startswith(write_prefixes)
        and not query["sql"].lstrip().upper().startswith("SAVEPOINT")
    ]
    if writers:
        raise AssertionError(f"Preview issued write queries: {writers}")
