from datetime import date, timezone
from pathlib import Path

from newsletter_expert.chunk import chunk_text, n_tokens
from newsletter_expert.clean import sanitize
from newsletter_expert.config import SETTINGS
from newsletter_expert.generate import Answer, check_attribution, fit_to_budget
from newsletter_expert.parse import iter_emails
from newsletter_expert.retrieve import Filters, Hit

HTML = """<html><head><style>.x{color:red}</style></head><body>
<p style="display:none">preheader text</p><h2>Big news</h2><p>Acme raised $5M. <a href="https://t.example/r">Read more</a></p>
<img src="https://px.example/open.gif" width="1" height="1">
<table class="footer"><tr><td><a href="https://x/unsub">Unsubscribe</a> Acme LLC, 1 Main St, SF, CA 94104</td></tr></table>
</body></html>"""


def test_sanitize_strips_noise():
    out = sanitize(HTML, None)
    assert "Acme raised $5M." in out and "Big news" in out
    for noise in ["color:red", "preheader", "open.gif", "Unsubscribe", "94104", "http", "Read more"]:
        assert noise.lower() not in out.lower()


def test_plain_text_footer_removed():
    txt = "Story one is long enough. " * 10 + "\n--\nYou are receiving this email. Unsubscribe: https://x"
    out = sanitize(None, txt)
    assert "unsubscribe" not in out.lower() and "receiving" not in out


def test_corpus_metadata_and_no_residual_noise():
    ems = list(iter_emails(SETTINGS.corpus_dir))
    assert len(ems) >= 50
    for e in ems:
        assert e.date.tzinfo == timezone.utc and e.newsletter and e.message_id.startswith("<")
        assert "=?utf-8?" not in e.subject  # RFC 2047 decoded
        body = sanitize(e.body_html, e.body_text).lower()
        assert "unsubscribe" not in body and "cancel your subscription" not in body and "http" not in body


def test_chunking_respects_window_and_overlaps():
    body = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(8))
    chunks = chunk_text(body, "[hdr]", max_tokens=128, overlap=0.15)
    assert len(chunks) > 3
    assert all(c.n_tokens <= 128 for c in chunks)
    assert all(c.text.startswith("[hdr]") for c in chunks)


def test_date_filter_uses_unix_timestamps():
    w = Filters(after=date(2026, 3, 1), newsletter="AI Daily").chroma_where()
    assert w == {"$and": [{"date_ts": {"$gte": 1772323200}}, {"newsletter": {"$eq": "AI Daily"}}]}


def _hit(name="AI Daily", d="2026-01-12T15:00:00+00:00", text="x"):
    return Hit("1", text, {"newsletter": name, "date_iso": d, "subject": "s", "date_ts": 0, "chunk_index": 0}, 1.0, {})


def test_attribution_checker():
    h = [_hit()]
    ok = check_attribution(Answer("q", 'Acme raised $5M [Source: "AI Daily", Jan 12].', h, 0))
    assert ok.grounded_ok
    fake = check_attribution(Answer("q", 'Acme raised $5M [Source: "Made Up", Jan 1].', h, 0))
    assert fake.invalid_citations and not fake.grounded_ok
    bare = check_attribution(Answer("q", "Acme raised five million dollars last week.", h, 0))
    assert bare.uncited_sentences and not bare.grounded_ok
    assert check_attribution(Answer("q", "Information not found", h, 0)).grounded_ok


def test_context_budget_drops_lowest_ranked():
    hits = [_hit(text="token " * 3000) for _ in range(5)]
    kept, used = fit_to_budget("sys", "q", hits)
    assert used <= SETTINGS.num_ctx - SETTINGS.answer_reserve and 0 < len(kept) < 5
