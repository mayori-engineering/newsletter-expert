"""Dense, sparse (BM25) and hybrid retrieval with metadata pre-filtering."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date, datetime, timezone
from functools import lru_cache

from rank_bm25 import BM25Okapi

from .config import SETTINGS, Settings
from .index import QUERY_PREFIX, collection, embed


@dataclass
class Hit:
    id: str
    text: str
    meta: dict
    score: float
    ranks: dict  # retriever name -> 1-based rank, for debugging retrieval vs generation


@dataclass
class Filters:
    after: date | None = None      # inclusive
    before: date | None = None     # exclusive
    newsletter: str | None = None

    def chroma_where(self) -> dict | None:
        conds = []
        if self.after:
            conds.append({"date_ts": {"$gte": _ts(self.after)}})
        if self.before:
            conds.append({"date_ts": {"$lt": _ts(self.before)}})
        if self.newsletter:
            conds.append({"newsletter": {"$eq": self.newsletter}})
        if not conds:
            return None
        return conds[0] if len(conds) == 1 else {"$and": conds}

    def accepts(self, meta: dict) -> bool:
        ts = meta["date_ts"]
        return ((not self.after or ts >= _ts(self.after)) and (not self.before or ts < _ts(self.before))
                and (not self.newsletter or meta["newsletter"] == self.newsletter))


def _ts(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())


def tokenize(text: str, stop=SETTINGS.stopwords) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower()) if t not in stop]


@lru_cache(maxsize=1)
def _bm25(path: str):
    rows = [json.loads(l) for l in open(path)]
    return BM25Okapi([tokenize(r["text"]) for r in rows]), rows


def _meta(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in {"id", "text"}}


def dense(query: str, k: int, f: Filters, s: Settings = SETTINGS) -> list[Hit]:
    res = collection(s).query(query_embeddings=embed([query], QUERY_PREFIX, s), n_results=k,
                              where=f.chroma_where(), include=["documents", "metadatas", "distances"])
    return [Hit(i, d, m, 1 - dist, {"dense": r + 1})
            for r, (i, d, m, dist) in enumerate(zip(res["ids"][0], res["documents"][0],
                                                    res["metadatas"][0], res["distances"][0]))]


def sparse(query: str, k: int, f: Filters, s: Settings = SETTINGS) -> list[Hit]:
    bm, rows = _bm25(str(s.chunks_file))
    scores = bm.get_scores(tokenize(query))
    order = [i for i in sorted(range(len(rows)), key=lambda i: -scores[i]) if scores[i] > 0 and f.accepts(rows[i])][:k]
    return [Hit(rows[i]["id"], rows[i]["text"], _meta(rows[i]), float(scores[i]), {"bm25": r + 1})
            for r, i in enumerate(order)]


def hybrid(query: str, k: int, f: Filters, s: Settings = SETTINGS) -> list[Hit]:
    """Reciprocal Rank Fusion of dense and BM25 candidate lists."""
    fused: dict[str, Hit] = {}
    for hits in (dense(query, s.candidates, f, s), sparse(query, s.candidates, f, s)):
        for rank, h in enumerate(hits, 1):
            cur = fused.setdefault(h.id, Hit(h.id, h.text, h.meta, 0.0, {}))
            cur.score += 1 / (s.rrf_k + rank)
            cur.ranks.update(h.ranks)
    return sorted(fused.values(), key=lambda h: -h.score)[:k]


def retrieve(query: str, k: int | None = None, f: Filters | None = None, mode: str = "hybrid",
             s: Settings = SETTINGS) -> list[Hit]:
    fn = {"dense": dense, "bm25": sparse, "hybrid": hybrid}[mode]
    return fn(query, k or s.top_k, f or Filters(), s)
