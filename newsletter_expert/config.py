"""Settings, overridable through environment variables or a .env file."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parents[1]


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


@dataclass(frozen=True)
class Settings:
    corpus_dir: Path = Path(_env("NX_CORPUS", str(ROOT / "assets" / "sample_newsletters")))
    db_dir: Path = Path(_env("NX_DB", str(ROOT / ".chroma")))
    chunks_file: Path = Path(_env("NX_CHUNKS", str(ROOT / ".chroma" / "chunks.jsonl")))
    collection: str = _env("NX_COLLECTION", "newsletters")
    # Models. Course default is gemma4:26b-a4b-it-qat; use a smaller one on <24 GB machines.
    chat_model: str = _env("NX_CHAT_MODEL", "gemma4:e2b")
    embed_model: str = _env("NX_EMBED_MODEL", "nomic-embed-text")
    ollama_host: str = _env("OLLAMA_HOST", "http://127.0.0.1:11434")
    # Chunking: token window with overlap (tiktoken cl100k as the counting tokenizer).
    chunk_tokens: int = int(_env("NX_CHUNK_TOKENS", "128"))
    chunk_overlap: float = float(_env("NX_CHUNK_OVERLAP", "0.15"))
    # Retrieval and context budget.
    top_k: int = int(_env("NX_TOP_K", "6"))
    candidates: int = int(_env("NX_CANDIDATES", "20"))
    num_ctx: int = int(_env("NX_NUM_CTX", "8192"))       # context window we ask Ollama for
    answer_reserve: int = int(_env("NX_ANSWER_RESERVE", "1024"))  # tokens kept free for the answer
    rrf_k: int = 60
    stopwords: frozenset = field(default_factory=lambda: frozenset(
        "a an the of to in on for and or is are was were be by with at from what which who how did does do".split()))


SETTINGS = Settings()
