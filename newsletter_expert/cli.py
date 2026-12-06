"""Command line: ingest, ask, recap, search, stats."""
from __future__ import annotations

import argparse
import json
from datetime import date

from .config import SETTINGS
from .generate import answer, label, recap
from .index import collection, ingest
from .retrieve import Filters, retrieve


def _filters(a) -> Filters:
    return Filters(date.fromisoformat(a.after) if a.after else None,
                   date.fromisoformat(a.before) if a.before else None, a.newsletter)


def _print_answer(ans, show_sources: bool):
    print(ans.text)
    print(f"\n[prompt tokens: {ans.prompt_tokens}/{SETTINGS.num_ctx - SETTINGS.answer_reserve} budget, "
          f"chunks: {len(ans.hits)}, attribution ok: {ans.grounded_ok}]")
    if ans.invalid_citations:
        print("  invalid citations:", ans.invalid_citations)
    if ans.uncited_sentences:
        print("  uncited sentences:", ans.uncited_sentences)
    if show_sources:
        for h in ans.hits:
            print(f"  - {label(h.meta)} {h.meta['subject'][:60]!r} ranks={h.ranks}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="nx", description="Newsletter Expert (RAG)")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("ingest", help="parse, clean, chunk, embed and index the corpus")
    i.add_argument("--corpus", default=None, help="directory of .txt/.eml or an .mbox file")
    for name in ("ask", "search", "recap"):
        sp = sub.add_parser(name)
        if name != "recap":
            sp.add_argument("question")
            sp.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
            sp.add_argument("-k", type=int, default=None)
        sp.add_argument("--after", help="YYYY-MM-DD, inclusive")
        sp.add_argument("--before", help="YYYY-MM-DD, exclusive")
        sp.add_argument("--newsletter", help='exact sender name, e.g. "AI Daily"')
        sp.add_argument("--sources", action="store_true", help="print retrieved chunks and ranks")
    sub.add_parser("stats")
    a = p.parse_args(argv)

    if a.cmd == "ingest":
        from pathlib import Path
        print(json.dumps(ingest(Path(a.corpus) if a.corpus else None), indent=2))
    elif a.cmd == "search":
        for h in retrieve(a.question, a.k, _filters(a), a.mode):
            print(f"{h.score:.4f} {label(h.meta)} ranks={h.ranks}\n    {h.text[:160]!r}")
    elif a.cmd == "ask":
        _print_answer(answer(a.question, _filters(a), a.mode, a.k), a.sources)
    elif a.cmd == "recap":
        _print_answer(recap(_filters(a)), a.sources)
    elif a.cmd == "stats":
        col = collection()
        metas = col.get(include=["metadatas"])["metadatas"]
        by = {}
        for m in metas:
            by[m["newsletter"]] = by.get(m["newsletter"], 0) + 1
        print(json.dumps({"chunks": col.count(), "by_newsletter": by}, indent=2))


if __name__ == "__main__":
    main()
