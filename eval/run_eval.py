"""Offline evaluation without human graders.

Retrieval (no LLM, runs on all golden questions):
  hit@1, hit@k, MRR of the gold Message-ID, for dense, BM25 and hybrid.
Generation (LLM, on a sample):
  answer_correct   expected keyword appears in the answer
  cites_gold       the citation label of the gold email is among the citations
  attribution_ok   every citation matches a provided source and every factual sentence is cited
  refusal_correct  unanswerable questions return "Information not found"
Each wrong answer is labelled as a retrieval failure (gold chunk not in context) or a
generation failure (gold chunk was in context but the model still got it wrong).

Usage: uv run python eval/run_eval.py [--n 20] [--skip-generation]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from newsletter_expert.config import SETTINGS  # noqa: E402
from newsletter_expert.generate import answer, label  # noqa: E402
from newsletter_expert.retrieve import retrieve  # noqa: E402

HERE = Path(__file__).parent


def gold_rank(hits, mid):
    return next((i for i, h in enumerate(hits, 1) if h.meta["message_id"] == mid), None)


def retrieval_eval(items, k):
    out = {}
    for mode in ("dense", "bm25", "hybrid"):
        ranks = [gold_rank(retrieve(g["question"], SETTINGS.candidates, mode=mode), g["message_id"]) for g in items]
        out[mode] = {
            "hit@1": round(sum(r == 1 for r in ranks) / len(ranks), 3),
            f"hit@{k}": round(sum(bool(r and r <= k) for r in ranks) / len(ranks), 3),
            "mrr": round(sum(1 / r for r in ranks if r) / len(ranks), 3),
        }
    return out


def generation_eval(answerable, unanswerable, n, seed=7):
    sample = random.Random(seed).sample(answerable, min(n, len(answerable))) + unanswerable
    rows = []
    for g in sample:
        t0 = time.time()
        a = answer(g["question"])
        row = {"question": g["question"], "answer": a.text, "seconds": round(time.time() - t0, 1),
               "prompt_tokens": a.prompt_tokens, "attribution_ok": a.grounded_ok,
               "invalid_citations": a.invalid_citations, "uncited_sentences": a.uncited_sentences}
        if g["message_id"] is None:
            row.update(kind="unanswerable", refusal_correct=a.not_found)
        else:
            in_ctx = gold_rank(a.hits, g["message_id"]) is not None
            gold_label = next((label(h.meta) for h in a.hits if h.meta["message_id"] == g["message_id"]), None)
            correct = g["expect"].lower() in a.text.lower()
            row.update(kind="answerable", expect=g["expect"], gold_in_context=in_ctx,
                       answer_correct=correct, cites_gold=bool(gold_label and gold_label in a.citations),
                       false_refusal=a.not_found,
                       failure=None if correct else ("retrieval" if not in_ctx else "generation"))
        rows.append(row)
        print(f"  [{row['kind'][:3]}] {row['seconds']:>5}s ok={row.get('answer_correct', row.get('refusal_correct'))} "
              f"{g['question'][:70]}", flush=True)
    ans = [r for r in rows if r["kind"] == "answerable"]
    una = [r for r in rows if r["kind"] == "unanswerable"]
    pct = lambda xs, key: round(sum(bool(x[key]) for x in xs) / max(len(xs), 1), 3)  # noqa: E731
    summary = {
        "n_answerable": len(ans), "n_unanswerable": len(una),
        "answer_correct": pct(ans, "answer_correct"), "cites_gold": pct(ans, "cites_gold"),
        "attribution_ok": pct(rows, "attribution_ok"), "false_refusal": pct(ans, "false_refusal"),
        "refusal_correct": pct(una, "refusal_correct"),
        "retrieval_failures": sum(r["failure"] == "retrieval" for r in ans),
        "generation_failures": sum(r["failure"] == "generation" for r in ans),
        "avg_seconds": round(sum(r["seconds"] for r in rows) / len(rows), 1),
        "max_prompt_tokens": max(r["prompt_tokens"] for r in rows),
    }
    return summary, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--skip-generation", action="store_true")
    a = p.parse_args()
    golden = [json.loads(l) for l in open(HERE / "golden.jsonl")]
    answerable = [g for g in golden if g["message_id"]]
    unanswerable = [g for g in golden if not g["message_id"]]
    k = SETTINGS.top_k
    print(f"Retrieval eval on {len(answerable)} questions (k={k}) ...")
    report = {"config": {"chat_model": SETTINGS.chat_model, "embed_model": SETTINGS.embed_model,
                         "chunk_tokens": SETTINGS.chunk_tokens, "overlap": SETTINGS.chunk_overlap,
                         "top_k": k, "num_ctx": SETTINGS.num_ctx},
              "retrieval": retrieval_eval(answerable, k)}
    print(json.dumps(report["retrieval"], indent=2))
    if not a.skip_generation:
        print(f"Generation eval on {a.n} answerable + {len(unanswerable)} unanswerable ...")
        report["generation"], report["rows"] = generation_eval(answerable, unanswerable, a.n)
        print(json.dumps(report["generation"], indent=2))
    (HERE / "results.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {HERE / 'results.json'}")


if __name__ == "__main__":
    main()
