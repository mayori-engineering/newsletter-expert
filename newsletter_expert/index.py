"""Build the Chroma index: parse -> clean -> chunk -> embed -> upsert.

Payload per chunk: raw chunk text as the document, plus metadata for filtering and
citation. Dates are stored twice: ISO string for display, Unix timestamp (int) for
Chroma `where` range filters, which only compare numbers.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import chromadb
import ollama

from .chunk import chunk_text
from .clean import sanitize
from .config import SETTINGS, Settings
from .parse import iter_emails

DOC_PREFIX, QUERY_PREFIX = "search_document: ", "search_query: "  # nomic-embed-text task prefixes


@dataclass
class ChunkRecord:
    id: str
    text: str
    newsletter: str
    sender: str
    subject: str
    date_iso: str
    date_ts: int
    message_id: str
    chunk_index: int
    n_tokens: int
    source_path: str

    def metadata(self) -> dict:
        d = asdict(self)
        d.pop("id"), d.pop("text")
        return d


def embed(texts: list[str], prefix: str, s: Settings = SETTINGS) -> list[list[float]]:
    client = ollama.Client(host=s.ollama_host)
    return client.embed(model=s.embed_model, input=[prefix + t for t in texts]).embeddings


def collection(s: Settings = SETTINGS):
    client = chromadb.PersistentClient(path=str(s.db_dir))
    return client.get_or_create_collection(s.collection, metadata={"hnsw:space": "cosine"})


def build_records(corpus: Path, s: Settings = SETTINGS) -> tuple[list[ChunkRecord], dict]:
    records, stats, seen = [], {"emails": 0, "skipped_duplicates": 0, "empty": 0}, set()
    for em in iter_emails(corpus):
        if em.message_id in seen:
            stats["skipped_duplicates"] += 1
            continue
        seen.add(em.message_id)
        body = sanitize(em.body_html, em.body_text)
        if not body:
            stats["empty"] += 1
            continue
        stats["emails"] += 1
        header = f"[{em.newsletter} | {em.date:%Y-%m-%d} | {em.subject}]"
        for c in chunk_text(body, header, s.chunk_tokens, s.chunk_overlap):
            cid = hashlib.sha1(f"{em.message_id}:{c.index}".encode()).hexdigest()[:16]
            records.append(ChunkRecord(cid, c.text, em.newsletter, em.sender_email, em.subject,
                                       em.date.isoformat(), int(em.date.timestamp()), em.message_id,
                                       c.index, c.n_tokens, em.source_path))
    stats["chunks"] = len(records)
    return records, stats


def ingest(corpus: Path | None = None, s: Settings = SETTINGS, batch: int = 32, reset: bool = True) -> dict:
    corpus = corpus or s.corpus_dir
    records, stats = build_records(corpus, s)
    s.db_dir.mkdir(parents=True, exist_ok=True)
    if reset:
        chromadb.PersistentClient(path=str(s.db_dir)).delete_collection(s.collection) \
            if s.collection in [c.name for c in chromadb.PersistentClient(path=str(s.db_dir)).list_collections()] else None
    col = collection(s)
    for i in range(0, len(records), batch):
        b = records[i:i + batch]
        col.upsert(ids=[r.id for r in b], documents=[r.text for r in b],
                   metadatas=[r.metadata() for r in b], embeddings=embed([r.text for r in b], DOC_PREFIX, s))
    # Sparse side (BM25) reads the same chunks from a JSONL snapshot.
    with open(s.chunks_file, "w") as f:
        for r in records:
            f.write(json.dumps(asdict(r)) + "\n")
    stats["max_chunk_tokens"] = max((r.n_tokens for r in records), default=0)
    return stats
