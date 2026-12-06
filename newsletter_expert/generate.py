"""Grounded answer synthesis with strict attribution and a context-window budget."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

import ollama

from .chunk import n_tokens
from .config import SETTINGS, Settings
from .retrieve import Filters, Hit, collection, retrieve

NOT_FOUND = "Information not found"

SYSTEM_PROMPT = f"""You answer questions about the user's newsletters using ONLY the sources provided in the user message.

Rules:
1. Groundedness: use only facts stated in the sources. Do not use outside knowledge, even if you are sure it is true.
2. Attribution: put a citation after every sentence that states a fact, copied exactly from the source label, for example [Source: "AI Daily", Jan 12]. Never invent a label.
3. Negative constraint: if the sources do not contain the answer, reply with exactly "{NOT_FOUND}" and nothing else. Do not guess. A source about a similar topic that does not answer the question does not count.
4. Be brief: answer in one to four sentences unless asked for a list or recap."""

RECAP_PROMPT = f"""You write recaps of the user's newsletters using ONLY the sources provided.
Write a bullet list of the most important stories. Each bullet is one sentence and ends with a citation copied exactly from the source label, for example [Source: "AI Daily", Jan 12].
Do not add facts that are not in the sources. If there are no sources, reply "{NOT_FOUND}"."""

CITE_RE = re.compile(r'\[Source:\s*"([^"]+)",\s*([A-Z][a-z]{2} \d{1,2})\]')


def label(meta: dict) -> str:
    d = datetime.fromisoformat(meta["date_iso"])
    return f'[Source: "{meta["newsletter"]}", {d:%b} {d.day}]'


def format_context(hits: list[Hit]) -> str:
    return "\n\n".join(
        f'<source label=\'{label(h.meta)}\' subject="{h.meta["subject"]}">\n{h.text}\n</source>' for h in hits)


def user_message(question: str, hits: list[Hit]) -> str:
    return f"Sources:\n\n{format_context(hits)}\n\nQuestion: {question}"


def fit_to_budget(system: str, question: str, hits: list[Hit], s: Settings = SETTINGS) -> tuple[list[Hit], int]:
    """Drop the lowest-ranked chunks until system + context + question + answer reserve fits num_ctx."""
    limit = s.num_ctx - s.answer_reserve
    kept = list(hits)
    while kept:
        used = n_tokens(system) + n_tokens(user_message(question, kept)) + 16  # chat template overhead
        if used <= limit:
            return kept, used
        kept.pop()
    return [], n_tokens(system) + n_tokens(question)


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit]
    prompt_tokens: int
    citations: list[str] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    uncited_sentences: list[str] = field(default_factory=list)

    @property
    def not_found(self) -> bool:
        return self.text.strip().rstrip(".") == NOT_FOUND

    @property
    def grounded_ok(self) -> bool:
        return self.not_found or (bool(self.citations) and not self.invalid_citations and not self.uncited_sentences)


def check_attribution(ans: Answer) -> Answer:
    """Cheap, deterministic guardrail: every citation must match a provided label and every
    factual sentence must carry one. Runs on every answer, no human or judge model needed."""
    allowed = {label(h.meta) for h in ans.hits}
    found = [f'[Source: "{n}", {d}]' for n, d in CITE_RE.findall(ans.text)]
    ans.citations = found
    ans.invalid_citations = [c for c in found if c not in allowed]
    if not ans.not_found:
        body = re.sub(r"^\s*[-*]\s*", "", ans.text, flags=re.M)
        sentences = [x.strip() for x in re.split(r"(?<=[.!?\]])\s+(?=[A-Z*-])", body) if x.strip()]
        ans.uncited_sentences = [x for x in sentences if not CITE_RE.search(x) and len(x) > 25]
    return ans


def chat(system: str, user: str, s: Settings = SETTINGS) -> str:
    client = ollama.Client(host=s.ollama_host)
    kwargs = dict(model=s.chat_model, messages=[{"role": "system", "content": system},
                                                {"role": "user", "content": user}],
                  options={"temperature": 0, "num_ctx": s.num_ctx, "num_predict": s.answer_reserve})
    try:
        resp = client.chat(think=False, **kwargs)
    except (TypeError, ollama.ResponseError):
        resp = client.chat(**kwargs)
    return resp.message.content.strip()


def answer(question: str, f: Filters | None = None, mode: str = "hybrid", k: int | None = None,
           s: Settings = SETTINGS) -> Answer:
    hits = retrieve(question, k, f, mode, s)
    hits, used = fit_to_budget(SYSTEM_PROMPT, question, hits, s)
    if not hits:
        return Answer(question, NOT_FOUND, [], used)
    text = chat(SYSTEM_PROMPT, user_message(question, hits), s)
    return check_attribution(Answer(question, text, hits, used))


def recap(f: Filters, s: Settings = SETTINGS) -> Answer:
    """Summarise every chunk in a date range / newsletter, newest first, within the budget."""
    res = collection(s).get(where=f.chroma_where(), include=["documents", "metadatas"])
    hits = [Hit(i, d, m, 0.0, {}) for i, d, m in zip(res["ids"], res["documents"], res["metadatas"])]
    hits.sort(key=lambda h: (-h.meta["date_ts"], h.meta["chunk_index"]))
    q = "Recap these newsletters."
    hits, used = fit_to_budget(RECAP_PROMPT, q, hits, s)
    if not hits:
        return Answer(q, NOT_FOUND, [], used)
    hits.sort(key=lambda h: (h.meta["date_ts"], h.meta["chunk_index"]))
    text = chat(RECAP_PROMPT, user_message(q, hits), s)
    return check_attribution(Answer(q, text, hits, used))
