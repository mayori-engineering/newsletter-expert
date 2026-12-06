"""Token-based chunking with overlap, aligned to paragraph boundaries where possible.

Strategy: pack whole paragraphs into a window of `max_tokens`; when a paragraph would
overflow, start a new chunk that repeats the last ~overlap tokens of the previous one.
Paragraphs longer than the window are split on a sliding token window. Each chunk is
prefixed with a one-line header (newsletter, date, subject) so a chunk read in isolation
still says where it came from; this helps both embedding and BM25 on name-heavy queries.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import tiktoken

ENC = tiktoken.get_encoding("cl100k_base")


def n_tokens(text: str) -> int:
    return len(ENC.encode(text))


@dataclass
class Chunk:
    text: str
    index: int
    n_tokens: int


def _window(tokens: list[int], size: int, step: int) -> list[str]:
    return [ENC.decode(tokens[i:i + size]) for i in range(0, max(len(tokens) - size, 0) + 1, step)] or [ENC.decode(tokens)]


def _snap(tail: str) -> str:
    """Start the overlap at a sentence boundary when one exists, so chunks don't open mid-word."""
    m = re.search(r"(?<=[.!?])\s+(?=[A-Z#])", tail)
    return tail[m.end():] if m and m.end() < len(tail) else tail.lstrip()


def chunk_text(body: str, header: str, max_tokens: int = 256, overlap: float = 0.15) -> list[Chunk]:
    assert 0 <= overlap < 0.5
    budget = max_tokens - n_tokens(header) - 2
    ov = int(budget * overlap)
    paras = [p.strip() for p in body.split("\n\n") if p.strip()]
    pieces: list[str] = []
    for p in paras:  # explode oversize paragraphs first
        toks = ENC.encode(p)
        pieces.extend(_window(toks, budget, budget - ov) if len(toks) > budget else [p])
    chunks, cur, cur_tok = [], [], 0
    for p in pieces:
        t = n_tokens(p)
        if cur and cur_tok + t > budget:
            chunks.append("\n\n".join(cur))
            tail = _snap(ENC.decode(ENC.encode(chunks[-1])[-ov:])) if ov else ""
            cur, cur_tok = ([tail] if tail else []), n_tokens(tail)
        cur.append(p)
        cur_tok += t
    if cur:
        chunks.append("\n\n".join(cur))
    out = []
    for i, c in enumerate(chunks):
        text = f"{header}\n\n{c}"
        out.append(Chunk(text, i, n_tokens(text)))
    return out
