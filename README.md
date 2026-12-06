# Newsletter Expert

A local RAG system that ingests newsletter emails, cleans them, indexes them in Chroma, and answers questions with a citation on every claim. Everything runs on your machine through Ollama. You don't need an API key.

```
nx ingest                                   # parse, clean, chunk, embed, index
nx ask "How often must issuers attest reserves under the PMD framework?"
nx ask "Which companies raised money?" --newsletter "AI Daily" --after 2026-04-01 --sources
nx recap --newsletter "AI Daily" --after 2026-05-01
nx search "PMD framework" --mode bm25       # retrieval only, no LLM
```

## Architecture

```mermaid
flowchart LR
  subgraph Ingest
    A[.txt / .eml / .mbox] --> B[parse.py<br/>headers, RFC 2047 subjects,<br/>dates to UTC, MIME parts]
    B --> C[clean.py<br/>BeautifulSoup: CSS, pixels,<br/>hidden preheaders, footers, URLs]
    C --> D[chunk.py<br/>128-token window, 15% overlap,<br/>paragraph-aligned, source header]
    D --> E[(Chroma<br/>cosine, nomic-embed-text)]
    D --> F[(chunks.jsonl<br/>BM25 index)]
  end
  subgraph Query
    Q[question + filters] --> G[retrieve.py<br/>dense + BM25 + RRF,<br/>date / sender pre-filter]
    E --> G
    F --> G
    G --> H[generate.py<br/>token budget check,<br/>grounded prompt]
    H --> I[Ollama chat model]
    I --> J[attribution checker<br/>valid labels, every sentence cited]
  end
```

| Module | Responsibility |
|---|---|
| `parse.py` | Reads a folder of `.txt`/`.eml` files or an `.mbox` export. Decodes RFC 2047 subjects, base64 and quoted-printable bodies, and the four `Date` header styles in the corpus. Normalizes dates to UTC. |
| `clean.py` | Removes `<style>`, `<head>`, scripts, comments, every `<img>` (this catches the tracking pixels), hidden preheaders, footer/unsubscribe blocks, link-only anchors such as "Read more", URLs, postal address lines, and legal boilerplate. Uses the text/plain part when the sender includes one and converts HTML otherwise. |
| `chunk.py` | Token-based chunking (tiktoken `cl100k_base`) with overlap. Details below. |
| `index.py` | Embeds chunks with `nomic-embed-text` using its `search_document:` / `search_query:` prefixes and upserts them into Chroma with the full metadata payload. |
| `retrieve.py` | Dense search, BM25 search, and Reciprocal Rank Fusion. Date and newsletter filters run before scoring in both retrievers. |
| `generate.py` | Builds the prompt, enforces the context budget, calls the model, and checks attribution. |
| `eval/run_eval.py` | Automated retrieval and generation metrics. No human grader needed. |

## Setup

```bash
uv sync
ollama pull nomic-embed-text
ollama pull gemma4:26b-a4b-it-qat   # course default, ~15 GB, needs ~24 GB RAM
cp .env.example .env               # set NX_CHAT_MODEL if you use a smaller model
uv run python scripts/make_sample_corpus.py   # only if assets/sample_newsletters/ is empty
uv run nx ingest
uv run pytest -q
uv run python eval/run_eval.py --n 20
```

To use your own inbox, export a Gmail label with Google Takeout and point the tool at the file: `NX_CORPUS=~/Takeout/newsletters.mbox uv run nx ingest`. The `.mbox` reader uses the same parser.

## Corpus

The course corpus (`assets/sample_newsletters/`) wasn't available in this environment. `scripts/make_sample_corpus.py` generates an equivalent one with 100 emails from five fictional series: AI Daily, Chain Brief, Cloud Native Weekly, Ledger Lines and The Dev Loop. The emails run weekly from January to May 2026. They include the noise the assignment asks you to handle: multipart/alternative and HTML-only bodies, base64 and quoted-printable encodings, RFC 2047 subjects, mixed date formats, CSS, two tracking pixels in every HTML part, a hidden preheader, unsubscribe and "cancel your subscription" footers, legal disclaimers, and a `List-Unsubscribe` header. All facts are invented, so the model can only answer them by retrieving. Drop the real course files into the same folder and everything else works unchanged.

## Design decisions

### Sanitization

The test suite asserts that no email in the corpus still contains "unsubscribe", "cancel your subscription" or "http" after cleaning. This matters more than it looks. One of the unanswerable eval questions is "How do I cancel my gym membership?", and it returns "Information not found" only because the cancel-your-subscription footers are gone.

### Metadata schema

Each Chroma record stores the chunk text as the document and this metadata:

| Field | Example | Use |
|---|---|---|
| `newsletter` | `AI Daily` | citation, `--newsletter` filter |
| `sender` | `editor@aidaily.example` | provenance |
| `subject` | `AI Daily #113: Brightquill raised...` | shown with sources |
| `date_iso` | `2026-04-06T15:12:00+00:00` | citation label |
| `date_ts` | `1775488320` | `--after` / `--before` filters (Chroma compares numbers, not date strings) |
| `message_id` | `<3ae8...@ledgerlines.example>` | dedup, eval ground truth |
| `chunk_index`, `n_tokens`, `source_path` | | debugging, budget |

### Chunking: why a 128-token window with 15% overlap

I used the token-based option. The assignment suggests 512 tokens as an example, but these newsletters are digests: each issue has two or three unrelated stories of about 50 to 70 tokens each. At 256 tokens, each email became one chunk (100 chunks, max 241 tokens). That puts a funding round, a model release, and an eval tool into one embedding, so the vector ends up representing none of them well. At 128 tokens the corpus splits into 267 chunks, which works out to roughly one story per chunk.

Three details keep fragmentation down:
- Chunks are packed from whole paragraphs. Only a paragraph longer than the window gets split on a sliding token window.
- The 15% overlap tail is snapped to a sentence boundary, so a chunk doesn't start in the middle of a word.
- Every chunk starts with `[Newsletter | date | subject]`. Read on its own, it still says where it came from. This also gives BM25 the series name to match.

For long-form newsletters (essays, 2,000+ words), raise `NX_CHUNK_TOKENS` to 384 or 512. The code doesn't change.

### Context window management

`fit_to_budget` counts system prompt, context, and question tokens. It removes the lowest-ranked chunk until the total fits in `num_ctx - answer_reserve` (8192 - 1024 = 7168). It also passes `num_ctx` to Ollama explicitly, because Ollama's default context is smaller than most models support and it truncates silently. The CLI prints the budget on every answer, for example `prompt tokens: 935/7168`. Recap mode uses the same budget. When a date range holds more than fits, it keeps the newest chunks.

### Prompt

The system prompt in `generate.py` enforces three rules. Groundedness: use only the provided sources. Attribution: cite after every factual sentence, copying the label exactly, for example `[Source: "AI Daily", Jan 12]`. Negative constraint: reply exactly "Information not found" when the sources don't answer the question. The prompt also states that a source on a similar topic doesn't count, which is the case small models most often get wrong. Each source is wrapped in `<source label='...'>` so the model copies the label instead of writing its own. Temperature is 0.

A prompt alone doesn't guarantee these rules, so `check_attribution` checks every answer in code. Each citation has to match a label that was actually in the context, and every sentence longer than 25 characters has to carry one. The CLI reports `attribution ok: True/False` and lists any problems.

## Extra credit implemented

Hybrid search: BM25 (`rank-bm25`) combined with dense search through Reciprocal Rank Fusion (k=60), with 20 candidates from each side. For the query "PMD framework stablecoin reserves attest", dense search ranked the correct issue 3rd and BM25 ranked it 1st. Dense embeddings blur made-up acronyms like PMD and ANMD together, and the keyword side fixes that.

Metadata filtering: `--after`, `--before` and `--newsletter` become a Chroma `where` clause on `date_ts` (a Unix timestamp) and `newsletter`. The BM25 side applies the same filter. For example, `--after 2026-03-01 --newsletter "Ledger Lines"` becomes `{"$and": [{"date_ts": {"$gte": 1772323200}}, {"newsletter": {"$eq": "Ledger Lines"}}]}`.

I did not implement reranking. A cross-encoder would need `sentence-transformers` and PyTorch. The hook for it is `retrieve.hybrid`: score its 20 candidates with `cross-encoder/ms-marco-MiniLM-L-6-v2` and keep the top 5.

## Evaluation results

These results come from `eval/run_eval.py` on this sandbox: 2 CPU cores, 7 GB RAM, no GPU, `gemma4:e2b` as the chat model, `nomic-embed-text` for embeddings, 128-token chunks, k=6. Full rows are in `eval/results.json`.

Retrieval, 100 questions, gold = the Message-ID that contains the answer:

| Mode | hit@1 | hit@6 | MRR |
|---|---|---|---|
| Dense | 0.96 | 0.99 | 0.976 |
| BM25 | 1.00 | 1.00 | 1.000 |
| Hybrid (RRF) | 0.98 | 1.00 | 0.988 |

Generation, 20 answerable and 5 unanswerable questions, hybrid retrieval:

| Metric | Result |
|---|---|
| Answer contains the expected fact | 20/20 |
| Cites the gold email's label | 20/20 |
| Attribution check passes (valid labels, every sentence cited) | 25/25 |
| Unanswerable questions return "Information not found" | 5/5 |
| False refusals on answerable questions | 0/20 |
| Average latency (CPU only) / largest prompt | 9.8 s / 1,091 tokens |

Two caveats:
1. The questions are generated from the same templates as the text, so they share its wording and the corpus names are unique. That explains why BM25 scores perfectly. Real users paraphrase. Before trusting these numbers on a real inbox, add 20 to 30 hand-written paraphrased questions to `eval/golden.jsonl`. Expect dense and hybrid to pull ahead of BM25 there.
2. Top-k retrieval is incomplete for aggregate questions. "Which companies raised funding rounds?" filtered to AI Daily after April 1 returned five correct, cited rounds, but missed the May 4 and May 18 rounds because only 6 chunks fit in the context. Use `nx recap` for "everything about X" questions. It reads every chunk in the filtered range instead of the top k. See `eval/demo_filtered.txt` and `eval/demo_recap.txt`.

## Rubric checklist

| Requirement | Where |
|---|---|
| Corpus of 50+ newsletters, RFC 5322 headers | `assets/sample_newsletters/` (100), `.mbox` support in `parse.py` |
| Strip HTML, CSS, tracking pixels, footers, legal text | `clean.py`, `tests/test_pipeline.py::test_corpus_metadata_and_no_residual_noise` |
| Extract sender, date, subject | `parse.py`, stored in Chroma metadata |
| Token-based chunking with 10–20% overlap, justified | `chunk.py` (15%), chunking section above |
| Vector store with raw text and metadata payload | `index.py`, schema table above |
| Top-K retrieval with a context-window check | `retrieve.py`, `generate.fit_to_budget` |
| Groundedness, attribution, "Information not found" | `SYSTEM_PROMPT` plus `check_attribution` |
| Extra credit: hybrid search | `retrieve.hybrid` (BM25 + dense, RRF) |
| Extra credit: metadata filtering with Unix timestamps | `retrieve.Filters`, `--after/--before/--newsletter` |
| Evaluation without human review | `eval/run_eval.py`, `eval/results.json` |

## Reflection questions

### Retrieval or generation failure?

The eval runner labels every wrong answer automatically. If the gold Message-ID wasn't in the chunks sent to the model, it's a retrieval failure. If the gold chunk was in context and the answer was still wrong, it's a generation failure. You can check a single question by hand with `nx ask ... --sources`, which prints each chunk's dense and BM25 rank, or with `nx search`, which skips the LLM entirely. I would fix retrieval first. A perfect generator can't recover a fact it never saw, and retrieval is cheap to measure (hit@k, MRR) without any LLM. In practice the first levers are usually chunk size, hybrid search for names and acronyms, and filters. Generation fixes come after that: prompt wording, a larger model, or fewer and better chunks through reranking.

### Catching regressions without a human reviewer

Several signals here are deterministic and cost almost nothing:
- Retrieval hit@k and MRR on a fixed golden set. These run in seconds and don't involve the LLM.
- The attribution checker's pass rate. A model or prompt change that starts producing uncited sentences or made-up labels shows up right away.
- Refusal rate on a fixed set of unanswerable questions, plus the false-refusal rate on answerable ones. You track both because one can improve at the cost of the other.
- Keyword or exact-fact match against the golden answers.

Run `eval/run_eval.py` in CI whenever the chunking, prompt, model or embedder changes, and fail the build if any metric drops below the last baseline. An LLM-as-judge faithfulness score, such as RAGAS, can be added on top. It's useful, but it's slower and noisier than the deterministic checks, so it shouldn't be the only gate.

### Pointing this pipeline at other corpora

Any corpus that changes faster than a model's training cutoff fits this pattern. Examples are provider API changelogs and status notices, incident postmortems, RFCs and architecture decision records, and Jira tickets linked to PRs. Moving this pipeline to one of them mostly means writing a new `parse.py` loader for the source (Confluence or Jira API, a git repo of Markdown, a Slack export) and new cleaning rules for that source's noise (Jira bot comments, Confluence macros, signature blocks). The metadata schema then gets fields like `service`, `team` and `ticket_id` for filters. Chunking, hybrid retrieval, the prompt, the attribution checker and the eval harness carry over unchanged. The one new piece of work is a golden question set for the new corpus, and that is the part that takes real effort.
