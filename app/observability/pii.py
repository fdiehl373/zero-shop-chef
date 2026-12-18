# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Active PII redaction for logs, receipt intake, and memory pipelines.

Supports Google Cloud Sensitive Data Protection (Cloud DLP) when
``ENABLE_CLOUD_DLP=true`` and always applies a deterministic local scrubber
(covering emails, phone numbers, Luhn-validated payment cards, masked card
last-4 lines on receipts, IBANs, SSNs, loyalty/member IDs, and labeled
customer names/street addresses) as both a fast offline baseline and a
fail-safe fallback if Cloud DLP is unreachable.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from typing import Any

from app.config import get_settings

# Ordered from most specific to broadest to avoid partial-match artifacts.
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IBAN_RE = re.compile(
    r"\b[A-Z]{2}\d{2}(?:[\s-]?[A-Z0-9]{4}){3,7}(?:[\s-]?[A-Z0-9]{1,3})?\b"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_CARD_MASKED_RE = re.compile(
    r"(?i)\b(?:visa|mastercard|amex|maestro|girocard|card|debit|credit)"
    r"[\s:#-]*(?:\*{2,}|x{2,}|ending(?:\s+in)?|last\s*4)[\s*x-]*\d{4}\b"
)
_LOYALTY_RE = re.compile(
    r"(?i)\b(loyalty|member|membership|rewards|clubcard|payback|customer\s*id|acct|account)"
    r"(\s*(?:id|no\.?|num(?:ber)?|card|#)?\s*[:#=-]\s*)([A-Z0-9][A-Z0-9-]{3,24})\b"
)
_CUSTOMER_NAME_LINE_RE = re.compile(
    r"(?im)^(\s*(?:customer|cardholder|member\s+name|shopper|deliver\s+to|recipient)\s*:\s*)(.+?)\s*$"
)
_ADDRESS_LINE_RE = re.compile(
    r"(?im)^(\s*(?:address|delivery\s+address|billing\s+address|street)\s*:\s*)(.+?)\s*$"
)
_STREET_INLINE_RE = re.compile(
    r"\b\d{1,5}\s+(?:[A-Z][a-zA-Z0-9.-]*\s+){1,3}"
    r"(?:Street|St\.?|Avenue|Ave\.?|Road|Rd\.?|Boulevard|Blvd\.?|Lane|Ln\.?|Drive|Dr\.?|Way|Court|Ct\.?)\b"
)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?|\d{3}[\s.-])\d{3,4}[\s.-]\d{3,4}(?!\w)"
)
_SECRET_KEY_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "password",
        "secret",
        "token",
        "webhook_secret",
        "x-webhook-signature",
    }
)

_DLP_INFO_TYPES = (
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD_NUMBER",
    "IBAN_CODE",
    "US_SOCIAL_SECURITY_NUMBER",
    "STREET_ADDRESS",
    "PERSON_NAME",
)


def _passes_luhn(digits: str) -> bool:
    """Return True when ``digits`` satisfies the Luhn checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    for idx, ch in enumerate(reversed(digits)):
        num = int(ch)
        if idx % 2 == 1:
            num *= 2
            if num > 9:
                num -= 9
        total += num
    return total % 10 == 0


@dataclass(frozen=True)
class RedactionResult:
    """Result of scrubbing a string for PII."""

    text: str
    redacted_counts: dict[str, int] = field(default_factory=dict)
    backend: str = "local"

    @property
    def total_redactions(self) -> int:
        """Total count of PII items replaced."""
        return sum(self.redacted_counts.values())


class PiiRedactor:
    """Redacts PII from text and nested JSON-like structures."""

    def __init__(
        self,
        *,
        enable_cloud_dlp: bool | None = None,
        project_id: str | None = None,
        dlp_client: Any | None = None,
    ) -> None:
        settings = get_settings()
        self._enable_dlp = (
            enable_cloud_dlp
            if enable_cloud_dlp is not None
            else settings.enable_cloud_dlp
        )
        self._project_id = (
            project_id if project_id is not None else settings.gcp_project
        )
        self._dlp_client = dlp_client

    def _get_dlp_client(self) -> Any:
        if self._dlp_client is None:
            from google.cloud import dlp_v2

            self._dlp_client = dlp_v2.DlpServiceClient()
        return self._dlp_client

    def _redact_with_cloud_dlp(self, text: str) -> tuple[str, dict[str, int]] | None:
        if not (self._enable_dlp and self._project_id):
            return None
        if self._project_id in {"your-gcp-project-id", "placeholder"}:
            return None
        try:
            parent = f"projects/{self._project_id}/locations/global"
            response = self._get_dlp_client().deidentify_content(
                request={
                    "parent": parent,
                    "deidentify_config": {
                        "info_type_transformations": {
                            "transformations": [
                                {
                                    "primitive_transformation": {
                                        "replace_with_info_type_config": {}
                                    }
                                }
                            ]
                        }
                    },
                    "inspect_config": {
                        "info_types": [{"name": name} for name in _DLP_INFO_TYPES],
                        "min_likelihood": "LIKELY",
                    },
                    "item": {"value": text},
                }
            )
            counts: dict[str, int] = {}
            overview = getattr(response, "overview", None)
            for summary in getattr(overview, "transformation_summaries", []) or []:
                info_type = getattr(getattr(summary, "info_type", None), "name", "PII")
                for result in getattr(summary, "results", []) or []:
                    cnt = int(getattr(result, "count", 0))
                    if cnt:
                        counts[f"DLP_{info_type}"] = (
                            counts.get(f"DLP_{info_type}", 0) + cnt
                        )
            return response.item.value, counts
        except Exception:
            # Never block or leak raw PII when Cloud DLP is unavailable;
            # fall back to the deterministic local scrubber below.
            return None

    def _redact_locally(self, text: str) -> tuple[str, dict[str, int]]:
        counts: dict[str, int] = {}

        def _bump(label: str, n: int = 1) -> None:
            if n > 0:
                counts[label] = counts.get(label, 0) + n

        def _sub(pattern: re.Pattern[str], repl: str, label: str, value: str) -> str:
            updated, n = pattern.subn(repl, value)
            _bump(label, n)
            return updated

        out = text
        out = _sub(_EMAIL_RE, "[REDACTED_EMAIL]", "EMAIL", out)
        out = _sub(_IBAN_RE, "[REDACTED_IBAN]", "IBAN", out)
        out = _sub(_SSN_RE, "[REDACTED_SSN]", "SSN", out)
        out = _sub(_CARD_MASKED_RE, "[REDACTED_CARD]", "CARD_MASKED", out)

        def _replace_card(match: re.Match[str]) -> str:
            raw = match.group(0)
            digits = re.sub(r"\D", "", raw)
            if _passes_luhn(digits):
                _bump("CREDIT_CARD")
                return "[REDACTED_CARD]"
            return raw

        out = _CARD_CANDIDATE_RE.sub(_replace_card, out)
        out = _sub(_LOYALTY_RE, r"\1\2[REDACTED_LOYALTY_ID]", "LOYALTY_ID", out)
        out = _sub(_CUSTOMER_NAME_LINE_RE, r"\1[REDACTED_NAME]", "PERSON_NAME", out)
        out = _sub(_ADDRESS_LINE_RE, r"\1[REDACTED_ADDRESS]", "STREET_ADDRESS", out)
        out = _sub(_STREET_INLINE_RE, "[REDACTED_ADDRESS]", "STREET_ADDRESS", out)
        out = _sub(_PHONE_RE, "[REDACTED_PHONE]", "PHONE", out)
        return out, counts

    def redact_text(self, text: str, *, allow_remote: bool = True) -> RedactionResult:
        """Scrub PII from ``text`` and return both the sanitized text and counts."""
        if not text:
            return RedactionResult(text=text, redacted_counts={}, backend="local")

        backend = "local"
        merged_counts: dict[str, int] = {}
        current = text

        if allow_remote:
            dlp_out = self._redact_with_cloud_dlp(current)
            if dlp_out is not None:
                current, dlp_counts = dlp_out
                merged_counts.update(dlp_counts)
                backend = "cloud_dlp+local"

        # Always run the deterministic pass to catch domain-specific receipt
        # identifiers (loyalty IDs, masked card last-4) and act as fallback.
        current, local_counts = self._redact_locally(current)
        for key, val in local_counts.items():
            merged_counts[key] = merged_counts.get(key, 0) + val

        return RedactionResult(
            text=current, redacted_counts=merged_counts, backend=backend
        )

    def redact_value(
        self, value: Any, *, allow_remote: bool = False, _depth: int = 0
    ) -> Any:
        """Recursively redact strings and sensitive keys in nested structures.

        Defaults to ``allow_remote=False`` so synchronous log processors never
        issue blocking RPCs per log line; callers storing receipts or memories
        pass ``allow_remote=True``.
        """
        if _depth > 8:
            return "[TRUNCATED]"
        if isinstance(value, str):
            return self.redact_text(value, allow_remote=allow_remote).text
        if isinstance(value, dict):
            sanitized: dict[str, Any] = {}
            for k, v in value.items():
                key_str = str(k)
                if key_str.lower() in _SECRET_KEY_NAMES:
                    sanitized[key_str] = "[REDACTED_SECRET]"
                else:
                    sanitized[key_str] = self.redact_value(
                        v, allow_remote=allow_remote, _depth=_depth + 1
                    )
            return sanitized
        if isinstance(value, list):
            return [
                self.redact_value(item, allow_remote=allow_remote, _depth=_depth + 1)
                for item in value
            ]
        if isinstance(value, tuple):
            return tuple(
                self.redact_value(item, allow_remote=allow_remote, _depth=_depth + 1)
                for item in value
            )
        return value


@functools.lru_cache(maxsize=1)
def get_pii_redactor() -> PiiRedactor:
    """Return the process-wide ``PiiRedactor`` instance."""
    return PiiRedactor()


def reset_pii_redactor() -> None:
    """Clear the cached ``PiiRedactor`` (primarily for unit tests)."""
    get_pii_redactor.cache_clear()
