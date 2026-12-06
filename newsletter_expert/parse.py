"""Load raw emails (.txt / .eml files or .mbox) and extract structured metadata."""
from __future__ import annotations

import email
import mailbox
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from email import policy
from email.message import EmailMessage
from email.utils import parseaddr, parsedate_to_datetime
from pathlib import Path
from typing import Iterator


@dataclass
class RawEmail:
    message_id: str
    sender_name: str
    sender_email: str
    subject: str
    date: datetime          # timezone-aware, normalised to UTC
    body_html: str | None
    body_text: str | None
    source_path: str

    @property
    def newsletter(self) -> str:
        """Display name used in citations. Falls back to the sender address."""
        return self.sender_name or self.sender_email


def _parse_date(value: str | None) -> datetime:
    if not value:
        raise ValueError("missing Date header")
    value = re.sub(r"\s*\([^)]*\)\s*$", "", value.strip())  # drop trailing "(PST)" comments
    dt = parsedate_to_datetime(value)
    if dt.tzinfo is None:  # "-0000" or bare dates: treat as UTC
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _bodies(msg: EmailMessage) -> tuple[str | None, str | None]:
    html = text = None
    parts = msg.walk() if msg.is_multipart() else [msg]
    for part in parts:
        if part.is_multipart() or part.get_content_disposition() == "attachment":
            continue
        ctype = part.get_content_type()
        try:
            content = part.get_content()  # handles base64 / quoted-printable / charsets
        except (LookupError, UnicodeDecodeError):
            content = part.get_payload(decode=True).decode("utf-8", errors="replace")
        if ctype == "text/html" and html is None:
            html = content
        elif ctype == "text/plain" and text is None:
            text = content
    return html, text


def parse_message(msg: EmailMessage, source: str) -> RawEmail:
    name, addr = parseaddr(str(msg.get("From", "")))
    subject = str(msg.get("Subject", "")).replace("\n", " ").strip()  # policy.default decodes RFC 2047
    subject = re.sub(r"\s+", " ", subject)
    mid = str(msg.get("Message-ID", "")).strip() or f"<{Path(source).stem}@local>"
    html, text = _bodies(msg)
    return RawEmail(mid, name.strip(), addr.lower(), subject, _parse_date(msg.get("Date")),
                    html, text, source)


def iter_emails(path: Path) -> Iterator[RawEmail]:
    """Yield parsed emails from a directory of .txt/.eml files or from an .mbox file."""
    path = Path(path)
    if path.is_file() and path.suffix == ".mbox":
        for i, m in enumerate(mailbox.mbox(path, factory=lambda f: email.message_from_binary_file(f, policy=policy.default))):
            yield parse_message(m, f"{path}#{i}")
        return
    for f in sorted(p for p in path.iterdir() if p.suffix in {".txt", ".eml"}):
        msg = email.message_from_bytes(f.read_bytes(), policy=policy.default)
        yield parse_message(msg, str(f))
