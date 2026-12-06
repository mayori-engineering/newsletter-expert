"""Sanitise newsletter bodies: HTML, CSS, tracking pixels, links and boilerplate footers.

Anything that survives here gets embedded, so leftover "unsubscribe" or "cancel your
subscription" text would match queries about cancelling things. The rules below are
deliberately aggressive about footers and conservative about editorial prose.
"""
from __future__ import annotations

import re

from bs4 import BeautifulSoup, Comment

URL = re.compile(r"https?://\S+|www\.\S+")
# Lines that are boilerplate in nearly every newsletter. Matched case-insensitively per line.
BOILERPLATE = [
    r"unsubscribe", r"manage (your )?preferences", r"update (your )?preferences",
    r"cancel your subscription", r"you are receiving this", r"you('re| are) receiving this",
    r"view (this email )?in (your )?browser", r"forwarded this email", r"sign up here",
    r"confidential information", r"received (it|this) in error", r"all rights reserved",
    r"\b(llc|inc\.?|ltd)\b.*\b\d{5}\b",            # postal address lines
    r"^\s*read more:?\s*$", r"^\s*(--|__)\s*$",
]
BOILER_RE = re.compile("|".join(BOILERPLATE), re.I)
HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|max-height\s*:\s*0", re.I)


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["style", "script", "head", "noscript", "meta", "link", "title"]):
        tag.decompose()
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    for img in soup.find_all("img"):  # tracking pixels and decorative images carry no prose
        img.decompose()
    for tag in soup.find_all(style=HIDDEN_STYLE):  # hidden preheaders duplicate content
        tag.decompose()
    for tag in soup.find_all(class_=re.compile(r"footer|unsub|social|preheader", re.I)):
        tag.decompose()
    for a in soup.find_all("a"):  # keep anchor text, drop "Read more" style link-only anchors
        if re.fullmatch(r"\s*(read more|click here|view online)\s*", a.get_text(), re.I):
            a.decompose()
        else:
            a.unwrap()
    for br in soup.find_all("br"):
        br.replace_with("\n")
    blocks = []
    for el in soup.find_all(["h1", "h2", "h3", "h4", "p", "li", "td", "blockquote"]):
        if el.find(["p", "h1", "h2", "h3", "li", "td"]):  # skip containers, keep leaves
            continue
        t = el.get_text(" ", strip=True)
        if t:
            blocks.append(("## " + t) if el.name in {"h2", "h3"} else t)
    return "\n\n".join(blocks) if blocks else soup.get_text("\n", strip=True)


def clean_text(text: str) -> str:
    text = re.split(r"\n--\s*\n", text)[0]  # RFC 3676 signature / footer delimiter
    out = []
    for line in text.splitlines():
        if BOILER_RE.search(line):
            continue
        line = URL.sub("", line)
        line = re.sub(r"[ \t\u00a0]+", " ", line).strip()
        if re.fullmatch(r"read more:?", line, re.I):
            continue
        out.append(line)
    text = "\n".join(out)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def sanitize(body_html: str | None, body_text: str | None) -> str:
    """Prefer the text/plain part when the sender provides one; otherwise convert HTML."""
    if body_text and len(body_text.strip()) > 200:
        return clean_text(body_text)
    if body_html:
        return clean_text(html_to_text(body_html))
    return clean_text(body_text or "")
