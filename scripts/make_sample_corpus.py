"""Generate a noisy, real-format newsletter corpus for local development.

The course ships assets/sample_newsletters/ (~100 .txt emails). When that folder
is not available, this script produces an equivalent corpus: RFC 5322 headers,
multipart/alternative bodies, HTML with CSS and tracking pixels, quoted-printable
and base64 transfer encodings, RFC 2047 encoded subjects, mixed date formats and
boilerplate footers. All facts are fictional and dated 2026, so the model cannot
answer from training data; it must retrieve.

It also writes eval/golden.jsonl: questions with the Message-ID that holds the
answer and a keyword the answer must contain. That file drives the offline eval.
"""
from __future__ import annotations

import base64
import json
import quopri
import random
from datetime import datetime, timedelta, timezone
from email.header import Header
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "sample_newsletters"
EVAL = ROOT / "eval" / "golden.jsonl"
rng = random.Random(42)

SERIES = {
    "AI Daily": ("editor@aidaily.example", "ai"),
    "Chain Brief": ("news@chainbrief.example", "chain"),
    "Cloud Native Weekly": ("hello@cnweekly.example", "cloud"),
    "Ledger Lines": ("team@ledgerlines.example", "fintech"),
    "The Dev Loop": ("digest@devloop.example", "dev"),
}

COMPANIES = ["Arvexa", "Brightquill", "Corvane", "Dunemark", "Eltrix", "Fennwick", "Glimmera",
             "Halcyra", "Ivorline", "Jentaro", "Kestrova", "Lumivo", "Moravent", "Nexquill",
             "Orbisant", "Pellucid Labs", "Quintara", "Rivenhold", "Sablecrest", "Tavrin",
             "Umbrel Ops", "Veltrix", "Wyncrest", "Xandro", "Yarrowbit", "Zephira"]
PEOPLE = ["Priya Natarajan", "Tomasz Wiel", "Amara Okafor", "Lucia Ferraz", "Kenji Arai",
          "Sofia Lindqvist", "Diego Salvatierra", "Hannah Brecht", "Omar Haddad", "Mei Chen"]
CITIES = ["Lisbon", "Austin", "Singapore", "Toronto", "Berlin", "Nairobi", "Seoul", "Bogota"]

TEMPLATES = {
    "ai": [
        ("{co} released {model}, an open-weight model with a {ctx}K-token context window. "
         "The team reports {score}% on their internal reasoning benchmark and says it runs on a single 24 GB GPU.",
         "What context window does {model} have?", "{ctx}K"),
        ("{co} raised a ${amt}M Series {rnd} led by {person} to build retrieval tooling for regulated industries. "
         "The company plans to open an office in {city} by the end of the quarter.",
         "How much did {co} raise and who led the round?", "{amt}M"),
        ("A new evaluation suite called {acr} landed this week. {acr} scores RAG pipelines on faithfulness, "
         "citation precision and refusal correctness without human graders. {person} maintains it.",
         "What does the {acr} evaluation suite measure?", "faithfulness"),
    ],
    "chain": [
        ("{co} launched a {chain} indexer that cuts reorg detection time to {n} seconds. "
         "The indexer exposes a webhook for confirmed deposits and a separate one for reversals.",
         "How fast is reorg detection in the {co} {chain} indexer?", "{n} seconds"),
        ("Validators on {chain} approved proposal {acr}-{n}, which raises the block gas limit by {pct}%. "
         "{person} argued the change mostly benefits stablecoin settlement volume.",
         "What did proposal {acr}-{n} change on {chain}?", "{pct}%"),
        ("{co} disclosed an exploit that drained ${amt}M from a bridge contract. Funds were frozen "
         "within {n} hours after {person} coordinated with three exchanges.",
         "How much was drained in the {co} bridge exploit?", "{amt}M"),
    ],
    "cloud": [
        ("Kubernetes SIG {acr} shipped a proposal for topology-aware autoscaling. Early adopters at {co} "
         "saw a {pct}% drop in cross-zone egress costs over {n} weeks.",
         "What cost reduction did {co} see from topology-aware autoscaling?", "{pct}%"),
        ("{co} open-sourced {model}, an event-driven sidecar that replaces polling with change-data-capture. "
         "{person} said it handled {n}K events per second in their {city} region.",
         "What throughput did {model} handle?", "{n}K"),
        ("{co} moved {pct}% of its workloads off a managed queue onto self-hosted NATS. The postmortem "
         "credits idempotent consumers and a dead-letter budget for the zero-downtime cutover.",
         "What did {co} credit for its zero-downtime queue migration?", "idempotent"),
    ],
    "fintech": [
        ("{co} received a payments license in {city} and will offer instant payouts to {n} markets. "
         "{person}, its head of compliance, said KYC tiers will be enforced at the ledger level.",
         "Where did {co} get its payments license?", "{city}"),
        ("{co} rebuilt its ledger on double-entry with two-phase transfers. Settlement breaks fell "
         "{pct}% and month-end close went from {n} days to one.",
         "How much did settlement breaks fall after {co} rebuilt its ledger?", "{pct}%"),
        ("Regulators published the {acr} framework for stablecoin reserves. Issuers must attest "
         "reserves every {n} days, and {co} was the first to file.",
         "How often must issuers attest reserves under the {acr} framework?", "{n} days"),
    ],
    "dev": [
        ("{co} published DORA numbers after adopting trunk-based development: deploy frequency rose "
         "to {n} per day and change failure rate fell to {pct}%.",
         "What change failure rate did {co} report after trunk-based development?", "{pct}%"),
        ("{person} released {model}, a CLI that turns architecture decision records into Jira epics. "
         "It reached {n}K GitHub stars in its first month.",
         "What does the {model} CLI do?", "Jira"),
        ("A survey of {n} engineering teams by {co} found that teams with written RFCs shipped "
         "{pct}% fewer rollbacks. The full report covers review latency and on-call load.",
         "What did the {co} survey find about teams with written RFCs?", "{pct}%"),
    ],
}
FILLER = [
    "Thanks for reading. Reply to this email if you have a tip for next week.",
    "We read every reply, even the angry ones.",
    "Quick housekeeping: we moved our send time to 7am Pacific.",
]
FOOTER_TXT = (
    "\n--\nYou are receiving this email because you subscribed to {name}.\n"
    "Unsubscribe: https://{dom}/unsubscribe?u={uid} | Manage preferences: https://{dom}/prefs?u={uid}\n"
    "To cancel your subscription at any time, click unsubscribe. {name} Media LLC, 548 Market St, San Francisco, CA 94104.\n"
    "This message may contain confidential information. If you received it in error, please delete it.\n"
)
CSS = ("<style>body{{font-family:Helvetica,Arial;color:#222}}.hdr{{background:#0b5}} "
       "@media (max-width:600px){{.col{{width:100%!important}}}}</style>")


def word(n=2):
    return "".join(rng.choice("BCDFGHKLMNPRSTVZ") + rng.choice("aeiou") for _ in range(n)).capitalize()


def fill(tpl, slots):
    return tpl.format(**slots)


USED_Q: set[str] = set()


def make_story(topic, tpl=None):
    body, q, kw = tpl or rng.choice(TEMPLATES[topic])
    slots = dict(
        co=rng.choice(COMPANIES), model=word(2) + "-" + str(rng.randint(2, 9)),
        ctx=rng.choice([64, 128, 256, 512]), score=rng.randint(61, 94), amt=rng.randint(4, 180),
        rnd=rng.choice("ABC"), person=rng.choice(PEOPLE), city=rng.choice(CITIES),
        acr="".join(rng.choice("ABCDEFGHKLMNPRSTVXZ") for _ in range(rng.choice([3, 4]))),
        chain=rng.choice(["Solana", "Ethereum", "Tron", "Base", "Arbitrum"]),
        n=rng.randint(2, 60), pct=rng.randint(9, 72),
    )
    if fill(q, slots) in USED_Q:  # keep every eval question unambiguous across the corpus
        return make_story(topic, (body, q, kw))
    USED_Q.add(fill(q, slots))
    headline = fill(body, slots).split(".")[0][:70]
    return headline, fill(body, slots), fill(q, slots), fill(kw, slots)


def fmt_date(dt, i):
    # Mix of header date styles seen in the wild.
    styles = [
        lambda d: d.strftime("%a, %d %b %Y %H:%M:%S %z"),
        lambda d: d.strftime("%d %b %Y %H:%M:%S %z"),
        lambda d: d.strftime("%a, %d %b %Y %H:%M:%S") + " GMT",
        lambda d: d.strftime("%a, %-d %b %Y %H:%M:%S %z (%Z)"),
    ]
    return styles[i % len(styles)](dt)


def html_body(name, dom, uid, stories):
    parts = [f"<html><head>{CSS.format()}</head><body>",
             f'<div class="hdr"><h1>{name}</h1></div>',
             f'<p style="display:none">Preview: {stories[0][0]}</p>']
    for h, s, *_ in stories:
        parts.append(f'<h2>{h}</h2><p class="col">{s} <a href="https://{dom}/r?u={uid}&l={rng.randint(1,999)}">Read more</a></p>')
    parts.append(f"<p>{rng.choice(FILLER)}</p>")
    parts.append(f'<img src="https://{dom}/open.gif?u={uid}" width="1" height="1" alt="" style="display:none">')
    parts.append(f'<img src="https://px.mailtrack.example/t/{uid}.png" width="1" height="1">')
    parts.append(f'<table class="footer"><tr><td><a href="https://{dom}/unsubscribe?u={uid}">Unsubscribe</a> · '
                 f'<a href="https://{dom}/prefs">Manage preferences</a><br>{name} Media LLC, 548 Market St, '
                 "San Francisco, CA 94104. You can cancel your subscription at any time.</td></tr></table>")
    parts.append("</body></html>")
    return "\n".join(parts)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    EVAL.parent.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.txt"):
        f.unlink()
    start = datetime(2026, 1, 5, 7, 0, tzinfo=timezone(timedelta(hours=-8)))
    golden, i = [], 0
    names = list(SERIES)
    for week in range(20):
        for name in names:
            i += 1
            dom = SERIES[name][0].split("@")[1]
            topic = SERIES[name][1]
            dt = start + timedelta(days=7 * week + names.index(name), minutes=rng.randint(0, 90))
            uid = f"{rng.getrandbits(48):012x}"
            mid = f"<{uid}.{i}@{dom}>"
            stories = [make_story(topic, t) for t in rng.sample(TEMPLATES[topic], rng.choice([2, 3, 3]))]
            issue = f"{name} #{100 + week}: {stories[0][0][:48]}"
            subj = Header(issue, "utf-8").encode() if i % 5 == 0 else issue  # some RFC 2047 subjects
            plain = f"{name} - Issue {100 + week}\n\n" + "\n\n".join(
                f"## {h}\n{s}\nRead more: https://{dom}/r?u={uid}" for h, s, *_ in stories)
            plain += "\n\n" + rng.choice(FILLER) + FOOTER_TXT.format(name=name, dom=dom, uid=uid)
            html = html_body(name, dom, uid, stories)
            boundary = f"==b{uid}=="
            if i % 3 == 0:
                enc, html_enc = "base64", base64.encodebytes(html.encode()).decode()
            else:
                enc, html_enc = "quoted-printable", quopri.encodestring(html.encode()).decode()
            headers = [
                f'From: "{name}" <{SERIES[name][0]}>',
                "To: miguel@example.com",
                f"Subject: {subj}",
                f"Date: {fmt_date(dt, i)}",
                f"Message-ID: {mid}",
                "MIME-Version: 1.0",
                f"List-Unsubscribe: <https://{dom}/unsubscribe?u={uid}>",
            ]
            if i % 4 == 0:  # some senders are HTML-only
                headers.append(f"Content-Type: text/html; charset=utf-8\nContent-Transfer-Encoding: {enc}")
                raw = "\n".join(headers) + "\n\n" + html_enc
            else:
                headers.append(f'Content-Type: multipart/alternative; boundary="{boundary}"')
                raw = "\n".join(headers) + "\n\n" + "\n".join([
                    f"--{boundary}", "Content-Type: text/plain; charset=utf-8", "", plain,
                    f"--{boundary}", "Content-Type: text/html; charset=utf-8",
                    f"Content-Transfer-Encoding: {enc}", "", html_enc, f"--{boundary}--", ""])
            (OUT / f"{i:03d}_{topic}_{dt:%Y%m%d}.txt").write_text(raw)
            for _h, _s, q, kw in stories[:1]:  # one golden question per email
                golden.append({"question": q, "message_id": mid, "newsletter": name,
                               "date": dt.date().isoformat(), "expect": kw})
    # Unanswerable questions: the system must say "Information not found".
    for q in ["What was the closing price of Bitcoin on March 3, 2026?",
              "Who won the 2026 World Cup final?",
              "What is the recipe for the AI Daily team's sourdough bread?",
              "How do I cancel my gym membership?",
              "What salary does Arvexa pay senior engineers?"]:
        golden.append({"question": q, "message_id": None, "newsletter": None, "date": None,
                       "expect": "Information not found"})
    EVAL.write_text("\n".join(json.dumps(g) for g in golden) + "\n")
    print(f"wrote {i} emails to {OUT} and {len(golden)} eval items to {EVAL}")


if __name__ == "__main__":
    main()
