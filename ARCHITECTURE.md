# Architecture & Implementation Blueprint — Lecture-PDF RAG Chatbot with Memory and a Fine-Tuned LLM

ITM 454 NLP final project · SEK Eklim, KEO Phlyna, REN Vireakyuth, CHHEOUN Chanvistar (AUPP) · Approved design, 2026-10-30

> **Context.** The project so far (see `CLAUDE.md`, `README.md`) is a single-turn RAG system evaluated on SyllabusQA: BGE-small + Qwen2.5-1.5B-Instruct reached ROUGE-L 0.315 / BERTScore 0.602 on the 1,103-question test split, beating the paper's zero-shot RAG baselines. Weaknesses already measured: a false-abstain rate of 0.248 (about half of reasoning questions refused) and 0.465 no-answer accuracy. The team now wants to grow it into a **multi-turn educational chatbot** over uploaded lecture PDFs, with short- and long-term memory and a **fine-tuned conversational LLM** (the only trained component). This document is the approved blueprint; no application code has been written yet. Decisions A1–A7 below are the defaults in force until the team changes them.

---

## 0. Assumptions and open decisions

These are places where the brief and the current repo disagree or where the brief is silent. The blueprint picks a default for each; change any you disagree with.

| # | Topic | Conflict / gap | Default chosen in this blueprint |
|---|---|---|---|
| A1 | Hardware | Brief: CPU-only, 16 GB RAM. `CLAUDE.md`: an RTX 3060 Laptop (6 GB) exists. | **Design the app to run CPU-only on 16 GB.** Use the RTX 3060 (or free Colab/Kaggle GPU) **only for fine-tuning** and for large batch evaluations. |
| A2 | Code layout | `CLAUDE.md` convention: all code inline in notebooks, no `.py` modules. Brief: modular Python package + Streamlit app. | **Hybrid:** the *chatbot* is a small importable package (`chatbot/`) because Streamlit and tests need importable code; *experiments* (evaluation, dataset building, fine-tuning) stay inline in notebooks as today. The convention in `CLAUDE.md` gets amended. |
| A3 | Users | "Multiple users" is mentioned but no authentication requirement. | **Local single-machine app with a username selector, no passwords.** `user_id` scoping is enforced everywhere so real auth can be added later. |
| A4 | Document ownership | Are lecture PDFs private per user or a shared course library? | **Per-user ownership** (`owner_user_id`) with an optional `shared` flag for a course library. Memories are *always* private. |
| A5 | Synthetic training data | Multi-turn SFT data does not exist; it must be built. Using a larger "teacher" LLM to draft it is the fastest route. | Allowed **only** for drafting; every kept example is **human-reviewed**, and a hand-written subset is kept separately for evaluation. Confirm the team is OK with this (and with the teacher model's terms of use). |
| A6 | SyllabusQA's role | Brief does not mention it; current project depends on it. | Kept as **(a)** the source of single-turn grounded/abstention SFT data and **(b)** the comparable benchmark against the paper. Own lecture PDFs become the main demo + out-of-domain test set. |
| A7 | Deadline / team split | Unknown. | Roadmap is ordered by priority; MVP = Phases 1–7 + 11 (basic UI). |

---

## 1. Executive Summary

We build a **modular monolith** in Python: one Streamlit process that imports a `chatbot` package. Lecture PDFs are parsed with **PyMuPDF** (no OCR), chunked with a **structure-aware chunker** that keeps page numbers and headings, embedded with **BAAI/bge-small-en-v1.5**, and stored in **ChromaDB**. Structured data (users, documents, page status, conversations, messages, memory records) lives in **SQLite**. A question flows through: follow-up detection → (optional) LLM query rewriting → **lecture retrieval** (Chroma, user-scoped) → evidence-sufficiency check → **long-term memory retrieval** (separate Chroma collection, user-scoped) → prompt assembly with clearly separated sections → **Qwen2.5-1.5B-Instruct** (base first, then our **QLoRA-fine-tuned adapter**) → citation validation → response with `[n]` citations to *document + page*.

Three different kinds of context are kept separate end-to-end:

| Context | What it is | Where it lives | Can be cited? |
|---|---|---|---|
| **Lecture evidence** | Chunks from uploaded PDFs | Chroma `lecture_chunks` + SQLite `documents/pages` | **Yes**, the only citable source |
| **Short-term memory** | Recent turns + rolling summary of this conversation | SQLite `messages` (+ cache in `st.session_state`) | No |
| **Long-term memory** | Durable facts about the *user* (preferences, goals, struggles, past-session summaries) | SQLite `memories` + Chroma `user_memories` | No — used for personalization only |

Fine-tuning teaches **behaviour** (follow grounded-answer format, cite, abstain, use history, resolve references, rewrite follow-ups). It does **not** store lecture content or user memories; those are always supplied at inference time by retrieval.

Realistic performance target on a CPU-only 16 GB laptop: **~5–15 s per answer** using a 4-bit GGUF build of the 1.5B model through `llama-cpp-python`; ~1–2 s per answer on the RTX 3060.

---

## 2. Project Scope and Requirements

**Functional (MVP = must have)**
- F1 Upload digitally readable PDFs; validate; extract text per page; report unsupported pages explicitly.
- F2 Structure-aware chunking with metadata (doc, page range, heading); embed; index.
- F3 Ask questions; retrieve top-k lecture chunks; answer grounded in them with `[n]` citations → *document name, page*.
- F4 Abstain ("I couldn't find this in your lecture materials") when evidence is insufficient; never present general knowledge as lecture content.
- F5 Multi-turn conversations: follow-ups and references ("it", "that method") resolved via short-term memory.
- F6 Persist conversations; reopen old conversations.
- F7 Delete / re-upload documents without leaving orphan vectors.

**Functional (after MVP)**
- F8 Long-term memory: extract, store, retrieve, edit, delete per user.
- F9 Fine-tuned LLM adapter switchable against the base model.
- F10 Optional: hybrid BM25 + dense retrieval, cross-encoder reranker.

**Non-functional**
- Runs on CPU, 16 GB RAM, Windows (primary) — peak RAM target **< 6 GB** for the whole app.
- Corpus: 10–50 PDFs, ~500–5,000 chunks (Chroma and brute-force search are trivially fast at this size).
- English only. No OCR, no image understanding (documented limitation).
- No cloud services required at inference time; everything local and open-weight.

**Out of scope:** OCR, diagrams/charts/images, non-English, real authentication, multi-machine deployment, embedding-model fine-tuning.

---

## 3. Final Architectural Decisions

| # | Decision | Rationale |
|---|---|---|
| D1 | **Modular monolith**: Streamlit UI + `chatbot` Python package in one process | No network hops, one deployment, easy to explain; module boundaries give the same separation as services without the overhead. |
| D2 | **PyMuPDF** for extraction, page-by-page, using `get_text("dict")` to read font sizes for heading detection | Fast, accurate reading order, exposes fonts/blocks/images needed for structure and scanned-page detection. Licence note: PyMuPDF is AGPL — fine for an academic project; flag it if the code is ever distributed commercially (alternative: `pypdf`, already in `requirements.txt`, but no layout info). |
| D3 | **bge-small-en-v1.5** (384-d) for chunks *and* memories; computed by us with `sentence-transformers`, passed into Chroma explicitly | Keeps control of normalization and the BGE **query instruction** (`"Represent this sentence for searching relevant passages: "` on queries only). Same model for memories avoids a second model in RAM (~130 MB). |
| D4 | **ChromaDB `PersistentClient`, two collections**: `lecture_chunks`, `user_memories`, both `hnsw:space = cosine` | Different data, lifecycles, filters and thresholds (see §16 Q1). |
| D5 | **SQLite = source of truth**, Chroma = derived search index | Chroma can always be rebuilt from SQLite + files; SQLite gives transactions, joins, status tracking. |
| D6 | **LLM: Qwen2.5-1.5B-Instruct** (Apache-2.0), already benchmarked in Stage 1 | Best quality/speed for CPU at this size, 32k context, chat template, strong instruction following, many GGUF builds. |
| D7 | **Inference runtime:** `transformers` on GPU / for evaluation; **`llama-cpp-python` with Q4_K_M GGUF** for the CPU app | `transformers` fp32 on CPU is ~3–5× slower and uses ~6 GB for a 1.5B model; GGUF Q4 uses ~1.2 GB and generates ~15–30 tok/s on a modern laptop CPU. Trade-off: one extra dependency + a conversion step after fine-tuning. A config switch `llm.backend = transformers | llamacpp` keeps both. |
| D8 | **Fine-tuning: QLoRA (4-bit base + LoRA adapters) with HF `transformers` + `peft` (+ `trl` SFTTrainer), on a GPU** | Full fine-tuning of 1.5B needs ~25 GB+ GPU memory; CPU LoRA is technically possible but takes days. QLoRA fits the 6 GB RTX 3060 or a free Colab/Kaggle T4. |
| D9 | **Short-term memory: hybrid** (last N turns verbatim + rolling summary), SQLite-persisted, session-cached | See §8. |
| D10 | **Long-term memory: typed, user-scoped records**, extracted at end of conversation (and on explicit "remember…"), deduplicated by embedding similarity, scored by similarity × recency × importance | See §9. |
| D11 | **Grounding guardrails are code, not just prompt**: retrieval-score threshold → abstain; citation validator after generation | A 1.5B model cannot be trusted to self-police; Stage 1 showed it both over- and under-abstains. |
| D12 | **Reranker and BM25 hybrid are optional, added only if retrieval evaluation shows a gap** | Avoids latency and dependencies before they are proven useful (§16 Q5). |

---

## 4. High-Level System Architecture

Layers (top to bottom), all in one Python process:

1. **Presentation** — Streamlit pages: *Chat*, *Documents*, *Memory*, *Settings*. Only calls the service layer.
2. **Service / orchestration** — `rag.py` (`answer_question`), `ingest/pipeline.py` (`ingest_pdf`, `delete_document`), `memory/long_term.py` (`extract_and_store`, `list/delete`). Stateless functions taking `user_id`, `conversation_id`.
3. **Domain components** — extraction, preprocessing, chunking, embedding, retrieval, grounding, prompts, short-term memory, LLM wrapper.
4. **Storage adapters** — `db.py` (SQLite), `vectorstore.py` (Chroma). The **only** places that touch storage; both require `user_id` on every read.
5. **Models (loaded once, cached with `st.cache_resource`)** — embedder (~130 MB), LLM (~1.2 GB GGUF or ~3 GB bf16), optional reranker (~90–280 MB).

Communication is plain in-process function calls passing typed dataclasses (`Chunk`, `RetrievedChunk`, `Memory`, `Turn`, `Answer`). No message queue, no REST layer.

---

## 5. Detailed Component Architecture

| Component | Responsibility | Input → Output | Called by |
|---|---|---|---|
| UI (`app.py`, `pages/`) | Upload, chat, show citations/warnings, manage memories | user actions → service calls | user |
| Ingestion pipeline | Orchestrate validate → extract → clean → chunk → embed → store | file bytes, `user_id` → `IngestReport` | UI |
| PDF extractor | Per-page text + layout spans + page diagnostics | PDF path → `list[PageText]` | ingestion |
| Preprocessor | Normalize text, remove repeated headers/footers, fix hyphenation | `PageText` → cleaned `PageText` | ingestion |
| Chunker | Section-aware chunks with page range + heading | pages → `list[Chunk]` | ingestion |
| Embedder | BGE embeddings (passage / query modes) | texts → `np.ndarray (n,384)` normalized | ingestion, retrieval, long-term memory |
| Vector store | Upsert/query/delete in 2 collections with metadata filters | vectors+metadata ↔ hits | ingestion, retrieval, memory |
| SQLite repository | CRUD for users, documents, pages, conversations, messages, memories | Python objects ↔ rows | everything stateful |
| Short-term memory | Build recent history within token budget; maintain rolling summary | `conversation_id` → `HistoryContext` | orchestrator |
| Query processor | Follow-up detection + standalone rewrite | question + history → retrieval query | orchestrator |
| Retriever | Dense top-k (opt. BM25 hybrid + rerank), user-scoped | query → `list[RetrievedChunk]` with scores | orchestrator |
| Grounding | Sufficiency gate, citation validation | chunks / answer → decision, cleaned answer | orchestrator |
| Long-term memory | Extract, dedupe, store, score, retrieve, expire | conversation / query → memories | orchestrator, UI |
| Prompt builder | Assemble sectioned prompt with token budget | all contexts → chat messages | orchestrator |
| LLM wrapper | Load base or base+adapter; generate (greedy, max ~350 tokens) | messages → text | orchestrator, memory extractor, rewriter, summarizer |
| Orchestrator (`rag.py`) | The 14-step QA pipeline | `user_id, conversation_id, question` → `Answer` | UI |

---

## 6. PDF Ingestion Pipeline

### 6.1 Steps
1. **Upload** (Streamlit `file_uploader`, `type=["pdf"]`).
2. **Validate**: extension *and* magic bytes `%PDF-`; size ≤ 50 MB (configurable); `fitz.open()` succeeds; not encrypted (`doc.needs_pass`) ; page count 1–500. Failure → `status='failed'` + reason, nothing indexed.
3. **Hash**: `sha256(file bytes)` → `content_hash`. Duplicate check (see 6.4).
4. **Extract** per page with PyMuPDF: `page.get_text("dict", sort=True)` → blocks/lines/spans with font size, bold flag, bbox. Also `page.get_text("text")` for plain text. Record document metadata (`doc.metadata` title/author, page count).
5. **Page diagnostics** (no OCR — detection only):
   - `char_count` of stripped text; `image_area_ratio` = sum of image bboxes from `page.get_image_info()` / page area; `garbled_ratio` = share of `�`, control chars or non-ASCII-letter noise (fonts without a ToUnicode map produce gibberish that *looks* like text).
   - Status: `ok`; `low_text` (char_count < 40 and no large image — e.g. title/section-divider slide, *not* an error); `likely_scanned` (char_count < 40 and image_area_ratio > 0.5); `image_heavy` (has text but image_area_ratio > 0.6 — diagram content will be missing); `garbled` (garbled_ratio > 0.3).
   - Thresholds live in `config.yaml` and are tuned on the team's real PDFs.
6. **Notify**: the ingestion report lists every non-`ok` page ("Pages 4, 9, 12 look scanned or image-only; their content cannot be searched"). Document status becomes `processed_with_warnings`. If > 50 % of pages are unusable → `failed_mostly_scanned`. Pages are **never** silently counted as processed.
7. **Clean** (per page): Unicode NFKC; join hyphenated line-breaks (`algo-\nrithm`); collapse whitespace; convert bullet glyphs to `- `; **remove repeated headers/footers** (lines that appear on > 50 % of pages at the same position, e.g. course code, "Page 3 of 40", university name); keep slide numbers out of text but keep the true page index as metadata. NLTK is used only for sentence splitting (`punkt`) in the chunker — no stemming/stopword removal (they hurt dense embeddings).
8. **Structure detection**: headings = spans whose font size ≥ 1.2 × the document's median body size, or bold short lines (< 12 words) at block start, or numbered patterns (`^\d+(\.\d+)*\s+[A-Z]`, `^Chapter|Lecture|Week \d+`). On slides, the first large-font line on a page is the slide title. Produces a heading path per block, e.g. `Lecture 3 > Gradient Descent > Learning rate`.
9. **Chunk** (see 6.2) and **assign metadata** (see 6.3).
10. **Embed** chunk text with BGE in passage mode, **with the heading path prepended** (`"Gradient Descent > Learning rate\n<text>"`) — cheap, large retrieval gain for short slide text. Batch size 32 on CPU (roughly 50–150 chunks/s on a laptop CPU, so 5,000 chunks take about 1 min).
11. **Store vectors**: `lecture_chunks.upsert(ids, embeddings, documents, metadatas)`.
12. **Store SQLite rows**: `documents` (status, counts, hash), `pages` (status, char_count). All SQLite writes for one document inside one transaction; the Chroma upsert happens before commit, and on failure the document's vectors are deleted (compensating action) and status is `failed`.

### 6.2 Chunk size and overlap
- Unit = **tokens of the BGE tokenizer** (BGE truncates at 512 tokens — anything longer is silently lost).
- Default **target 300 tokens, hard max 450, overlap ~50 tokens (≈15 %)**, applied *within a section only*.
- Rationale: lecture slides are short (50–150 tokens/page); prose notes are long. 300 tokens ≈ one coherent idea + its context, fits 5 chunks in a ~1,800-token evidence budget for the LLM.
- Stage 1 used 1,000 chars / 200 overlap (~220 tokens) on syllabi; we will **evaluate 200 / 300 / 450 tokens on our own 50–100 questions** (Phase 12) instead of assuming.

**Algorithm (structure-aware greedy packing):**
1. Split the document into **sections** at detected headings (never merge across a top-level heading).
2. Within a section, split into **atomic units**: paragraphs, bullet lists (kept whole when < max), tables-as-text lines, and code blocks; sentences (NLTK) only when a paragraph exceeds max.
3. Greedily pack units into a chunk until the target; never break inside a sentence; carry over the last ~50 tokens of sentences as overlap into the next chunk of the *same* section.
4. **Slides:** very short consecutive pages under the same heading are merged (up to target) so one chunk can span `page_start..page_end`; a section never spans more than ~3 pages to keep citations precise.
5. Drop chunks with < 15 meaningful tokens (e.g. "Questions?", "Thank you").

### 6.3 Chunk metadata (Chroma metadata + SQLite)

| Field | Example | Note |
|---|---|---|
| `chunk_id` | `9f2c1a7b3e04_p012_c03` | **Deterministic**: `doc_id` + first page + index within page → idempotent upserts |
| `doc_id` | `9f2c1a7b3e04` | first 12 hex of `content_hash` |
| `doc_name` | `Lecture03_Optimization.pdf` | display name for citations |
| `owner_user_id` | `u_eklim` | isolation filter |
| `shared` | `false` | course-library flag (A4) |
| `page_start`, `page_end` | 12, 13 | **1-based, as printed in viewers** |
| `section_path` | `Gradient Descent > Learning rate` | heading path |
| `chunk_index` | 41 | order within document (to fetch neighbours) |
| `n_tokens` | 287 | budget planning |
| `chunker_version` | `v1-300-50` | lets us re-chunk safely after config changes |
| `text` | (Chroma `documents` field) | raw chunk text without heading prefix |

### 6.4 Duplicates, updates, deletion
- **Exact duplicate** (same `content_hash` for the same owner): skip, tell the user "already uploaded as X".
- **Same file name, different hash** → treated as a **new version**: ask "Replace previous version?" If yes: delete old `doc_id` vectors (`collection.delete(where={"doc_id": old})`), mark old row `superseded`, ingest new one. Conversation messages keep their old citations (stored as text + doc name/page snapshot) so history stays readable.
- **Re-processing** (e.g. new chunker version): `delete(where={"doc_id": id})` then upsert — deterministic IDs + delete-first guarantees no duplicate chunks. A startup **consistency check** compares SQLite `documents.n_chunks` with Chroma counts per `doc_id` and offers "rebuild index".
- **Near-duplicate content across files** (same slides in two PDFs): at retrieval time, drop hits whose text has cosine ≥ 0.97 with a higher-ranked hit (cheap, vectors already in hand).
- **Delete document**: Chroma delete by `doc_id` → SQLite delete `pages`, `documents` row (or soft-delete) → delete stored file in `storage/uploads/`. Single service function `delete_document(user_id, doc_id)` checks ownership first.

---

## 7. RAG Retrieval and Answer Generation

### 7.1 The 14-step pipeline (`rag.answer_question(user_id, conversation_id, question)`)
1. **Receive** question; persist as `messages(role='user')`.
2. **Follow-up detection** (cheap rules first, no LLM): it is a follow-up if there is prior history **and** any of: anaphora/deixis tokens (`it, its, this, that, these, those, they, them, the previous, the above, the same, the second one`), ellipsis starts (`what about…`, `and…`, `why?`, `how so`, `example?`, `explain further`, `more detail`), or very short (< 6 words). Optional second signal: cosine(question, last answer) high while the question alone retrieves weakly.
3. **Reference resolution** + 4. **Query rewriting** are one LLM call, only for follow-ups: prompt = last 2–3 turns + question → "Rewrite as a standalone search query, no answer" (greedy, max 48 tokens). E.g. *"What's its main drawback?"* after a turn about SGD → *"main drawback of stochastic gradient descent"*. The **original** question is still what the user sees and what the LLM answers; the rewrite is used **only for retrieval** (and logged for evaluation). Cost: ~1–2 s on CPU, paid only for follow-ups.
5. **Query embedding** with the BGE query instruction prefix.
6. **Lecture retrieval**: `lecture_chunks.query(query_embeddings, n_results=k_candidates, where={"$or":[{"owner_user_id":uid},{"shared":True}]} [+ doc filter if user scoped the chat to certain documents])`. MVP: `k_candidates = 8`, keep top **5**.
7. **(Optional) rerank**: hybrid BM25 + dense via reciprocal rank fusion, then cross-encoder over top-20 → top-5. Only if Phase 12 shows benefit.
8. **Sufficiency gate** (§7.3) → if insufficient, skip to an abstention answer (still may use memory/history to phrase it helpfully, e.g. suggest which uploaded lecture might be related).
9. **Long-term memory retrieval** (separate call, separate collection, `where={"user_id": uid}`), top ≤ 3 above threshold (§9.5). Uses the **standalone query**, not the raw question.
10. **Short-term context**: rolling summary + last N turns within budget (§8).
11. **Prompt construction** — labelled sections, fixed order, token budget:

    | Section | Budget (tokens) |
    |---|---|
    | System rules (grounding, citation format, abstention phrase, tone) | ~250 |
    | `## About the student (memory — do NOT cite, do NOT use as facts about the course)` | ≤ 150 |
    | `## Earlier in this conversation (summary)` | ≤ 200 |
    | `## Lecture excerpts` — `[1] Lecture03_Optimization.pdf, p.12 — Gradient Descent > Learning rate\n…` | ≤ 1,800 |
    | Recent turns as real chat messages (user/assistant) | ≤ 700 |
    | Current question | ~50 |
    | Reserved for answer | 350 |

    Total ≈ 3.5k tokens — well within Qwen's 32k window but chosen for **CPU speed** (prompt processing time grows with length).
12. **Generate** — greedy decoding (deterministic, reproducible, matches Stage 1), `max_new_tokens=350`, repetition penalty 1.05.
13. **Post-process citations** (§7.4): map `[n]` → `doc_name, p.X`; validate; render a "Sources" list with expandable excerpt text.
14. **Persist**: assistant message + `citations_json` + `retrieval_log_json` (query, rewritten query, chunk ids, scores, gate decision) — needed for debugging and evaluation. Update rolling summary if over budget. Long-term memory extraction runs **asynchronously at conversation end** (or every ~10 turns), not per message, to keep latency low.

### 7.2 Hallucination control (layered)
1. **Retrieval gate in code** — no evidence above threshold → do not ask the LLM to answer from lecture content.
2. **Prompt rules** — "Answer only from Lecture excerpts. Cite every factual sentence with [n]. If the excerpts do not contain the answer, say exactly: *I couldn't find this in your uploaded lecture materials.*"
3. **Fine-tuning** — teaches the 1.5B model to actually follow rules 2 (including the balanced *answer when evidence exists* behaviour — Stage 1's 0.248 false-abstain rate shows the base model gets this wrong).
4. **Citation validation after generation** (§7.4).
5. **UI transparency** — every answer shows sources; answers without valid citations are labelled.

### 7.3 Sufficiency, irrelevant chunks, off-topic questions
- **Score threshold** `τ_lecture` on BGE cosine similarity (BGE-small scores are compressed, typically 0.55–0.9; the threshold is **calibrated** on the team's validation questions — answerable vs. unanswerable — by choosing the value maximizing F1 of "answerable" detection; expect ~0.6–0.7). Applied two ways: drop individual chunks below `τ_chunk`; abstain if the best chunk < `τ_lecture`.
- **Relative cutoff**: also drop chunks scoring < (best − 0.15) so weak tail chunks don't dilute context.
- **Optional (after reranker exists)**: use the cross-encoder score instead, which is better calibrated.
- **Off-topic / general-knowledge questions** ("what's the capital of France", "write my essay"): the gate fails → the bot answers "This isn't covered in your uploaded lectures." Policy choice (configurable, default **strict**): `strict` = refuse; `labelled` = may answer briefly from general knowledge **only** under a visible banner "General knowledge — not from your lectures", with no citations. Greetings/chit-chat ("thanks!") are detected by a tiny rule list and answered without retrieval.
- **Distinguishing lecture vs general knowledge**: only sentences with valid `[n]` citations are presented as lecture-based; in `labelled` mode, uncited content is visually separated.

### 7.4 Citation validation
After generation, for each sentence of the answer:
1. Extract `[n]`; drop references to non-existent `n` (and flag).
2. **Support check**: embedding cosine between the sentence and cited chunk ≥ `τ_support` (≈0.6, calibrated) — cheap, uses BGE already in memory. *Optional upgrade:* NLI entailment with a small cross-encoder (`cross-encoder/nli-deberta-v3-small`) when CPU budget allows.
3. Uncited factual sentences → flagged; if the whole answer has no valid citation while the gate said "sufficient", show the answer with a warning "Could not verify against sources".
4. Citations are rendered as **document name + page range** from metadata — the model never writes page numbers itself (it can't hallucinate them).

---

## 8. Short-Term Memory Architecture

### 8.1 Options compared
| Approach | Pros | Cons |
|---|---|---|
| Sliding window (last N turns) | Simple, exact wording kept, zero LLM cost | Forgets early context abruptly; long answers eat budget |
| Summarization only | Bounded size, keeps gist of the whole conversation | Loses exact wording; summary errors compound; LLM cost |
| **Hybrid (recommended)** | Exact recent turns + compressed older context; bounded | Slightly more logic; occasional summary call |

### 8.2 Recommended hybrid
- Keep the **last N = 3 exchanges (6 messages)** verbatim, trimmed to ≤ 700 tokens; older assistant answers are truncated first (citation lists and source excerpts are **not** re-inserted — only the answer text).
- When messages fall out of the window, fold them into a **rolling summary** (≤ 200 tokens) via one LLM call: "Update the summary of the study conversation: topics discussed, definitions given, what the student is confused about." Triggered only when the overflow exceeds ~400 tokens, so it runs every few turns, not every turn.
- Summary stored in `conversations.rolling_summary` with `summary_upto_message_id`.
- Token counting uses the LLM tokenizer (`llama_cpp` tokenizer or HF tokenizer) — never character counts.

### 8.3 Where it lives
**Both**: SQLite is the source of truth (survives restarts, lets users reopen conversations, needed for evaluation logs); `st.session_state` caches the current conversation's messages to avoid re-querying on every Streamlit rerun. Writes go to SQLite first, then the cache.

---

## 9. Long-Term Memory Architecture

### 9.1 What is remembered (and what is not)
| Store in long-term memory | Keep only in conversation history | Never store |
|---|---|---|
| `preference` — "prefers short answers with examples", "wants Python code examples" | Individual Q&A turns, lecture facts, the model's explanations | Lecture content (it's already in documents — duplicating it creates stale copies) |
| `goal` — "preparing for ITM 454 midterm on 2026-11-12" (with `expires_at`) | Transient phrasing, greetings | Passwords, IDs, health/financial or other sensitive personal data |
| `struggle` / `topic_interest` — "confused about backpropagation chain rule" | One-off questions with no follow-up value | Anything the user asks to forget |
| `session_summary` — 2–3 sentence summary of a finished conversation (topics + open questions) | | Model-generated "facts" not stated by the user |

### 9.2 Extraction
- **Explicit** (always): user says "remember that…/from now on…/I prefer…" → rule detects, stores immediately, confirms in chat ("Got it — I'll remember you prefer…").
- **Implicit** (at conversation end, or every ~10 turns): one LLM call over the conversation summary + recent user messages with a JSON-output prompt: `[{"type": "preference|goal|struggle|topic_interest", "content": "...", "importance": 1-3, "expires_in_days": null|int}]`. Parse defensively (`json.loads` with fallback = store nothing). Only **user-stated** information is allowed (prompt rule + filter: content must be supported by a user message).
- **Session summary** created when a conversation is closed/idle.
- Settings toggle: "Enable long-term memory" (default on) — privacy control.

### 9.3 Creation, deduplication, update
1. Embed `content` with BGE (passage mode).
2. Query `user_memories` with `where={"user_id": uid, "type": t}`, top-1.
3. If cosine ≥ **0.90** → same memory: **update** (`content` replaced by newer, `updated_at`, `times_seen += 1`, importance = max). If 0.75–0.90 and the same type `preference`/`goal` → **supersede** (old marked `status='superseded'`, `superseded_by=new_id`; e.g. "prefers short answers" → "prefers detailed answers"). Else **insert**.
4. Write SQLite row first (source of truth), then Chroma upsert with id = `memory_id`.

### 9.4 Summarization / consolidation
When a user has > 50 active `session_summary` memories, the oldest are merged by an LLM call into one "learning history" memory per topic cluster (optional, post-MVP).

### 9.5 Retrieval and relevance scoring
- Query: the **standalone query** (after rewriting). Candidates: top-10 from `user_memories` with `where={"$and":[{"user_id":uid},{"status":"active"}]}`, then filter `expires_at > now` in Python.
- Score: `final = cos_sim × (0.85 + 0.05·importance) × recency`, `recency = 0.5 ^ (age_days / half_life)`, half-life 60 days for `struggle/topic_interest`, ∞ for `preference`.
- Keep memories with `cos_sim ≥ τ_memory` (≈0.65, calibrated in Phase 12) and top ≤ 3. **Preferences** with `importance = 3` are always injected (they are about *how* to answer, relevant to every question) — at most 2 of them.
- If nothing passes the threshold, **no memory section** is added (avoids irrelevant personalization).

### 9.6 Expiration and editing
`expires_at` for time-bound goals; a nightly/at-startup sweep marks expired as `status='expired'` and deletes their vectors. UI "Memory" page: list, edit (re-embed), delete (SQLite + Chroma `delete(ids=[...])`), "forget everything" (delete where user_id).

### 9.7 Privacy and isolation
- Every repository function signature requires `user_id`; Chroma calls go through `vectorstore.query_memories(user_id, ...)`, which **always** adds the `user_id` filter — no code path queries the memory collection without it. A unit test asserts user B never receives user A's memory.
- Memories are injected under a heading that says they are context, not citable facts.
- Local storage only; `storage/` is gitignored; no telemetry (`chromadb.Settings(anonymized_telemetry=False)`).

### 9.8 Worked example
1. *Session 1 (Monday)*, user `u_vireak`: "I keep mixing up precision and recall, can you explain with a spam filter example? Keep it short please."
2. End of session → extractor returns `[{"type":"struggle","content":"Confuses precision and recall","importance":2}, {"type":"preference","content":"Prefers short answers with concrete examples","importance":3}]`.
3. SQLite `memories`: `(m_81, u_vireak, 'struggle', 'Confuses precision and recall', 2, active, 2026-11-02, expires_at NULL)`; Chroma `user_memories`: id `m_81`, embedding, metadata `{user_id:'u_vireak', type:'struggle', status:'active'}`. Same for the preference `m_82`.
4. *Session 2 (Thursday)*: "What is the F1 score?" → standalone query "what is the F1 score" → memory search returns `m_81` (cos 0.74, F1 combines precision and recall) and the always-on preference `m_82`.
5. Prompt includes `## About the student: - Confuses precision and recall (noted 3 days ago) - Prefers short answers with concrete examples`; lecture excerpts [1]–[3] from `Lecture07_Evaluation.pdf p.14–15`.
6. Answer: short, uses a spam-filter example, briefly re-clarifies precision vs recall, cites `[1] Lecture07_Evaluation.pdf p.14`. The memory is **not** cited.
7. User `u_phlyna` asking the same question gets no memories (isolation).

---

## 10. Fine-Tuning Strategy

### 10.1 What fine-tuning is for (and not for)
| Learned by fine-tuning (behaviour) | Supplied at inference (knowledge/state) |
|---|---|
| Answer **only** from provided excerpts and cite `[n]` | Lecture content → Chroma `lecture_chunks` |
| Abstain with the exact phrase when excerpts don't cover it — and **not** abstain when they do | Conversation history → SQLite `messages` |
| Use history to resolve "it/that"; stay consistent across turns | Rolling summary → SQLite `conversations` |
| Rewrite follow-ups into standalone queries (auxiliary task) | User memories → SQLite `memories` + Chroma `user_memories` |
| Use memory section for *style/personalization*, never as a citable source | |
| Clear educational explanation style (define → explain → example) | |

Fine-tuning does **not** make the model remember a user or a lecture: weights are frozen at deploy time and are shared by all users.

### 10.2 Candidate models

| Model | Params | Licence (verify on model card) | Q4 GGUF RAM | CPU speed (est.) | Notes |
|---|---|---|---|---|---|
| **Qwen2.5-1.5B-Instruct** (recommended) | 1.5B | Apache-2.0 | ~1.1 GB | 15–30 tok/s | Already benchmarked (Stage 1); good instruction following; 32k ctx |
| Qwen2.5-0.5B-Instruct | 0.5B | Apache-2.0 | ~0.4 GB | 40–70 tok/s | Fallback for weak laptops / query rewriter; noticeably weaker answers |
| Llama-3.2-1B / 3B-Instruct | 1.2B / 3.2B | Llama 3.2 Community Licence | ~0.8 / ~2.0 GB | 20–35 / 8–15 tok/s | Good alternative; licence has acceptable-use terms |
| SmolLM2-1.7B-Instruct | 1.7B | Apache-2.0 | ~1.1 GB | 15–25 tok/s | Fully open; weaker on long-context grounding |
| Qwen2.5-3B-Instruct | 3.1B | Qwen Research Licence (non-commercial) | ~2.0 GB | 8–15 tok/s | Better quality, 2× slower; licence restrictive |
| Phi-3.5-mini-instruct | 3.8B | MIT | ~2.4 GB | 6–12 tok/s | Strong reasoning, too slow for interactive CPU use |

**Selection rule:** largest model whose Q4 build gives **≤ 15 s** for a ~250-token answer with a ~3.5k-token prompt on the slowest team laptop, measured in Phase 5. Expectation: 1.5B. Keep Qwen2.5-3B as an *optional* comparison if time permits.

### 10.3 Hardware reality
- **CPU, 16 GB:** inference fine (Q4 GGUF). LoRA training on CPU of a 1.5B model in fp32 needs ~10–12 GB RAM and roughly **1–3 minutes per training step** (seq 2,048) → one epoch over ~4k examples takes **days**. Not practical. QLoRA (bitsandbytes 4-bit) requires CUDA.
- **Recommended:** QLoRA on the team's **RTX 3060 6 GB** (1.5B 4-bit base ≈ 1.2 GB + LoRA + activations with gradient checkpointing fits at seq 2,048, batch 1) — est. **1–2 h per epoch** for ~4k examples. Backup: **Google Colab free T4 (16 GB)** or **Kaggle (T4/P100, ~30 GPU-h/week)**; save adapters to Google Drive / Kaggle output after every epoch (sessions disconnect).
- **Deploy locally:** the output is a **LoRA adapter (~30–80 MB)**. For CPU app: `merge_and_unload()` onto the fp16 base → save → convert with llama.cpp's `convert_hf_to_gguf.py` → quantize `Q4_K_M` → load with `llama-cpp-python`. (llama.cpp can also load LoRA adapters at runtime as GGUF via `convert_lora_to_gguf.py`, allowing base vs fine-tuned switching without two full models.) On GPU/eval: `PeftModel.from_pretrained(base, adapter_dir)`.

### 10.4 Training dataset (target ~4–6k examples; behaviours mixed deliberately)

| Subset | Source | Size (train) | Teaches |
|---|---|---|---|
| S1 Grounded single-turn QA | SyllabusQA **train** split, our retrieved top-5 chunks (same retriever as inference) + gold answer, reformatted with `[n]` citations where the answer span is found in a chunk | ~2,500 | grounding, citations, concise answers |
| S2 Abstention | SyllabusQA "no answer" items (gold = abstention phrase) + **negative-context** variants: answerable questions paired with retrieved chunks *from a different syllabus* → abstain | ~600 | abstain only when evidence is truly missing |
| S3 Anti-over-abstention | SyllabusQA reasoning questions whose evidence is in the top-5 (gold answer present) | included in S1, upsampled ×2 | fixes Stage 1's 0.248 false-abstain rate |
| S4 Multi-turn follow-ups | Chains of 2–4 turns built from **same-syllabus** SyllabusQA questions + own lecture PDFs; later turns rewritten to contain references ("And what's the penalty for that?"); teacher-LLM drafted, **human-reviewed** | ~800 conversations | reference resolution, history use, consistency |
| S5 Query rewriting | (history, follow-up) → standalone query, derived from S4 for free | ~800 | the rewrite step uses the same fine-tuned model |
| S6 Memory use | S1/S4 examples with an injected memory section (relevant preference → follow style; irrelevant memory → ignore it; memory never cited) | ~400 | appropriate memory use |
| S7 Explanation style | Own lecture PDFs: "explain/compare/give example" questions with reviewed answers | ~200 | educational explanations |

**Format** — HF chat `messages` JSONL, rendered with the model's own chat template (identical system prompt and section layout as the app's `prompts.py`, so training = inference format):
```json
{"id":"s4_0123","subset":"S4","source_doc":"syllabus_X",
 "messages":[
  {"role":"system","content":"<same rules as app>"},
  {"role":"user","content":"## About the student\n- Prefers short answers\n\n## Lecture excerpts\n[1] ... p.3 ...\n[2] ...\n\nQuestion: What is the late policy?"},
  {"role":"assistant","content":"Late work loses 10% per day, up to 3 days [1]."},
  {"role":"user","content":"Does that apply to the final project too?"},
  {"role":"assistant","content":"No. The final project cannot be submitted late [2]."}]}
```
Loss is computed on **assistant tokens only** (completion-only masking).

**Splits:** by **source document/syllabus**, never by row (prevents leakage, mirrors SyllabusQA's own split). SyllabusQA train → train; SyllabusQA val → **validation** (checkpoint selection, threshold tuning); SyllabusQA test → **final test only**, untouched (project rule). Own-PDF conversations: 80 / 10 / 10 by document; the hand-written evaluation conversations are **never** used for training.

### 10.5 SFT + LoRA configuration (starting point, tune on val only)
- Base: `Qwen/Qwen2.5-1.5B-Instruct`, 4-bit NF4, double quant, compute dtype fp16 (RTX 3060 supports bf16 too).
- LoRA: `r=16, lora_alpha=32, lora_dropout=0.05`, `target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]`.
- Training: `lr=2e-4` cosine, warmup 3 %, 2–3 epochs, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `max_seq_length=2048`, gradient checkpointing, `paged_adamw_8bit`, eval every ~200 steps, keep best by val loss **and** a small generation-based val metric (ROUGE-L + abstention F1 on 200 val items).
- Libraries: `transformers`, `peft`, `trl` (SFTTrainer with completion-only loss), `bitsandbytes`, `accelerate`, `datasets`. Kept in a separate `requirements-train.txt` so the app stays light.

### 10.6 Evaluation of the fine-tuned model — see §15.4.

### 10.7 Integration
`config.yaml: llm.adapter: null | models/adapters/qwen1.5b-rag-v1` (transformers backend) or `llm.gguf_path: models/gguf/qwen1.5b-rag-v1-Q4_K_M.gguf` (llama.cpp backend). The Streamlit Settings page shows a *Base / Fine-tuned* switch for live demo and A/B comparison. Prompt format is shared by training and inference via `prompts.py`.

---

## 11. Final Technology Stack

| Component | Selected | Purpose | Why | Alternatives | MVP? |
|---|---|---|---|---|---|
| Language / backend | Python 3.12, plain modules (modular monolith) | All logic | Team skills, ML ecosystem | FastAPI backend (unneeded, one process) | **MVP** |
| UI | Streamlit (`st.chat_message`, `st.file_uploader`, multipage) | Chat, upload, memory mgmt | Fast to build, Python-only | Gradio (similar), React (overkill) | **MVP** |
| PDF extraction | PyMuPDF (`pymupdf`) | Text, fonts, images per page | Speed, layout info, image detection | pypdf (no layout), pdfplumber (slower) | **MVP** |
| Preprocessing | Python `re`/`unicodedata` + NLTK `punkt` (sentence split) | Clean, segment | NLTK already installed (Anaconda) | spaCy (heavier) | **MVP** |
| Chunking | Custom structure-aware chunker (BGE tokenizer for counts) | Section/page-aware chunks | Slides need custom heading/page logic | LangChain splitters (big dependency, not structure-aware) | **MVP** |
| Embeddings | `BAAI/bge-small-en-v1.5` via `sentence-transformers` | Chunks + memories | 384-d, ~130 MB, good MTEB retrieval for size | MiniLM-L6-v2 (baseline), bge-base (if proven) | **MVP** |
| Vector DB | ChromaDB (`PersistentClient`), 2 collections | ANN search + metadata filters | Embedded, persistent, metadata `where` filters, zero server | FAISS (no metadata/persistence mgmt), LanceDB, Qdrant local | **MVP** |
| Relational DB | SQLite (`sqlite3` stdlib) | Users, docs, pages, conversations, messages, memories | Built-in, transactional, single file | PostgreSQL (needs server) | **MVP** |
| Retrieval | Dense cosine top-k, user-scoped, score gate | Find evidence | Simple, strong baseline (Stage 1) | Hybrid BM25+dense with RRF (`rank_bm25`, already installed) | MVP dense; **hybrid optional** |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` (CPU-friendly) or `BAAI/bge-reranker-base` | Reorder top-20 | Precision gain if eval shows need | none | **Optional** |
| Conversational LLM | Qwen2.5-1.5B-Instruct (base → fine-tuned) | Answer, rewrite, summarize, extract memories | Apache-2.0, CPU-feasible, benchmarked | Llama-3.2-1B/3B, SmolLM2-1.7B | **MVP (base)** |
| LLM runtime | `llama-cpp-python` (GGUF Q4_K_M) on CPU; `transformers` on GPU/eval | Inference | 3–5× faster, 4× less RAM on CPU | Ollama (not installed; extra service), ONNX Runtime | **MVP** (transformers acceptable until GGUF step) |
| Fine-tuning | `transformers` + `peft` + `trl` + `bitsandbytes` (QLoRA) on GPU | SFT of LLM | Standard, fits 6 GB | Unsloth (faster, but extra dependency/Windows friction), Axolotl | Phase 9 |
| Short-term memory | Hybrid window + rolling summary (SQLite + session cache) | Conversation context | Bounded tokens, exact recent turns | LangChain memory classes (unneeded) | **MVP** |
| Long-term memory | Typed memories in SQLite + Chroma `user_memories` | Cross-session personalization | Reuses existing stack | mem0-style libs (extra dependency) | Phase 8 |
| Evaluation | Own metrics code (Recall@k, MRR — as Stage 1 did, no `ranx`), `rouge-score`, `bert-score`, manual rubric sheets; optional NLI cross-encoder | Retrieval/answer/memory eval | Already in requirements; transparent | RAGAS (needs a strong judge LLM/API) | **MVP** for retrieval + answer basics |
| Config | `config.yaml` + `pyyaml` | Thresholds, paths, model names | One place to tune | `.env` / pydantic-settings | **MVP** |
| Tests | `pytest` | Unit + integration tests | Standard | unittest | **MVP** |

New app dependencies vs today's `requirements.txt`: `pymupdf`, `chromadb`, `streamlit`, `pyyaml`, `pytest`, `llama-cpp-python` (CPU wheel). Training-only: `peft`, `trl`, `bitsandbytes`. **No** LangChain/LlamaIndex (they hide exactly the logic this project needs to explain and grade).

---

## 12. Mermaid Architecture Diagrams

### Diagram 1 — High-Level System Architecture
```mermaid
flowchart LR
    U([User]) --> UI["Streamlit UI<br/>Chat · Documents · Memory · Settings"]
    UI --> APP["Application layer<br/>chatbot package"]

    subgraph APP_BOX["Modular monolith (one Python process)"]
        APP --> ING["PDF ingestion pipeline"]
        APP --> ORCH["RAG orchestrator"]
        ORCH --> STM["Short-term memory<br/>window + rolling summary"]
        ORCH --> RET["Lecture retrieval"]
        ORCH --> LTM["Long-term memory"]
        ORCH --> PB["Prompt builder"]
        PB --> LLM["Conversational LLM<br/>Qwen2.5-1.5B base / fine-tuned"]
        LLM --> GR["Grounding + citation check"]
        ING --> EMB["BGE-small embedder"]
        RET --> EMB
        LTM --> EMB
    end

    ING --> SQL[("SQLite<br/>users · documents · pages<br/>conversations · messages · memories")]
    ING --> CH1[("ChromaDB<br/>lecture_chunks")]
    RET --> CH1
    LTM --> CH2[("ChromaDB<br/>user_memories")]
    LTM --> SQL
    STM --> SQL
    GR --> RESP["Final response<br/>answer + doc/page citations"]
    RESP --> UI
```
*Plain words:* the user only talks to the Streamlit page. Everything else is one Python program split into modules. Uploading a PDF goes through **ingestion**, which saves text pieces in ChromaDB (for searching by meaning) and bookkeeping in SQLite. Asking a question goes through the **orchestrator**, which gathers three separate kinds of context — lecture passages, recent chat, and long-term notes about the student — builds a prompt, asks the LLM, checks the citations and returns the answer.

### Diagram 2 — PDF Ingestion Pipeline
```mermaid
flowchart TD
    A[PDF upload] --> B{"Validation<br/>type · magic bytes · size<br/>opens · not encrypted"}
    B -- fail --> X["Reject + reason<br/>status = failed"]
    B -- ok --> H{"Duplicate check<br/>sha256 hash"}
    H -- same hash --> D["Skip: already uploaded"]
    H -- new or new version --> C["PyMuPDF extraction<br/>per page: text + fonts + image boxes"]
    C --> V{"Extractable-text validation<br/>per page"}
    V -- "low text / likely scanned /<br/>image-heavy / garbled" --> N["Unsupported page list"]
    N --> NOTE["Notify user in ingestion report<br/>status = processed_with_warnings"]
    V -- ok pages --> P["Text preprocessing<br/>normalize · de-hyphenate · strip headers/footers"]
    P --> S["Structure detection<br/>headings by font size / patterns"]
    S --> K["Structure-aware chunking<br/>~300 tokens, 50 overlap, within section"]
    K --> M["Metadata assignment<br/>doc_id · doc_name · page_start/end · section_path · chunk_id"]
    M --> E["Embedding generation<br/>BGE-small, heading-prefixed"]
    E --> CS[("ChromaDB lecture_chunks<br/>upsert by deterministic id")]
    M --> SQ[("SQLite<br/>documents · pages · status")]
    CS --> R["Ingestion report to UI"]
    SQ --> R
    NOTE --> R
```
*Plain words:* the file is checked, fingerprinted to avoid duplicates, and read page by page. Pages with almost no real text (usually scanned images) are **not** hidden — they're listed in the report. Good pages are cleaned, split into section-respecting pieces, labelled with where they came from, turned into vectors, and saved.

### Diagram 3 — RAG Question-Answering Pipeline
```mermaid
flowchart TD
    Q[User question] --> FD{"Follow-up detection<br/>rules: pronouns, ellipsis, length"}
    FD -- new question --> SQ0[Standalone query = question]
    FD -- follow-up --> RR["Reference resolution +<br/>query rewriting (LLM, short)"]
    RR --> SQ1[Standalone query]
    SQ0 --> QE[Query embedding<br/>BGE + query instruction]
    SQ1 --> QE
    QE --> LR["Lecture retrieval<br/>Chroma lecture_chunks, user-scoped, top-k"]
    LR --> RK["Optional: hybrid BM25 + rerank"]
    RK --> SG{"Evidence sufficient?<br/>score >= threshold"}
    QE --> MR["Long-term memory retrieval<br/>Chroma user_memories, user-scoped"]
    STH["Short-term history<br/>summary + last turns"] --> CA
    SG -- yes --> CA["Context assembly<br/>separate labelled sections + token budget"]
    SG -- no --> AB["Abstention path<br/>'not found in your lectures'"]
    MR --> CA
    CA --> PR[LLM prompt]
    PR --> GEN[Answer generation<br/>Qwen2.5-1.5B]
    GEN --> CG["Citation generation + validation<br/>[n] to doc name + page"]
    CG --> OUT[Response delivery]
    AB --> OUT
    OUT --> SAVE[("Persist message, citations,<br/>retrieval log in SQLite")]
```
*Plain words:* if the question depends on earlier chat ("what about *it*?"), the model first rewrites it into a self-contained search query. That query searches the lecture passages and, separately, the student's long-term notes. If no passage is a good enough match, the bot honestly says it can't find it. Otherwise the passages, notes and recent chat go into clearly separated parts of the prompt; the answer's `[n]` markers are turned into "Lecture03.pdf, p.12" links and checked.

### Diagram 4 — Conversational Memory Architecture
```mermaid
flowchart TD
    MSG[Conversation messages] --> DBM[("SQLite messages")]
    DBM --> WIN["Short-term history<br/>last 3 exchanges, <= 700 tokens"]
    DBM --> OVF{"Overflow > 400 tokens?"}
    OVF -- yes --> SUM["Summarization (LLM)<br/>rolling summary <= 200 tokens"]
    SUM --> DBC[("SQLite conversations.rolling_summary")]
    WIN --> CTX[Prompt context]
    DBC --> CTX

    DBM --> EXT["Memory extraction<br/>explicit 'remember...' rules +<br/>LLM JSON at conversation end"]
    EXT --> DEDUP{"Similar memory exists?<br/>cos >= 0.90 update / supersede"}
    DEDUP --> DBMEM[("SQLite memories<br/>type · content · importance · expires_at · status")]
    DBMEM --> MEMB[Memory embedding<br/>BGE-small]
    MEMB --> CHM[("ChromaDB user_memories<br/>where user_id")]
    QRY[Standalone query] --> MRET["Memory retrieval<br/>similarity x recency x importance, threshold"]
    CHM --> MRET
    MRET --> CTX
    UIM["Memory page: edit / delete / forget all<br/>+ expiry sweep"] --> UPD["Memory update / deletion"]
    UPD --> DBMEM
    UPD --> CHM
```
*Plain words:* every message is saved. The prompt gets the last few exchanges word-for-word plus a short running summary of older ones. Separately, a few durable facts about the student (preferences, goals, struggles) are pulled out, saved in SQLite, indexed in their own Chroma collection, and fetched later only when relevant. Students can see, edit and delete them.

### Diagram 5 — Fine-Tuning Workflow
```mermaid
flowchart TD
    DS1["SyllabusQA train/val<br/>+ our retrieved top-5 chunks"] --> PREP["Dataset preparation<br/>same prompt format as app"]
    DS2["Own lecture PDFs<br/>teacher-drafted, human-reviewed"] --> MT["Multi-turn conversation examples<br/>follow-ups · rewrites · memory use · abstention"]
    MT --> PREP
    PREP --> SPLIT{"Train / validation split<br/>by document - no leakage<br/>test kept untouched"}
    SPLIT --> TR[Train JSONL]
    SPLIT --> VA[Validation JSONL]
    BASE["Base instruction model<br/>Qwen2.5-1.5B-Instruct, 4-bit NF4"] --> SFT
    TR --> SFT["Supervised fine-tuning<br/>assistant-only loss"]
    SFT --> LORA["LoRA / PEFT adapters<br/>r=16, all linear layers<br/>GPU: RTX 3060 or Colab/Kaggle T4"]
    LORA --> EV{"Evaluation on validation<br/>loss · ROUGE-L · abstention F1 · rubric"}
    VA --> EV
    EV -- not better --> PREP
    EV -- best checkpoint --> AD["Fine-tuned LoRA adapter<br/>~30-80 MB"]
    AD --> MG["Merge + convert to GGUF Q4_K_M<br/>(CPU deployment)"]
    AD --> APP["RAG application<br/>config switch base / fine-tuned"]
    MG --> APP
```
*Plain words:* we build example chats in exactly the format the app uses, split them by source document so the test is fair, and train small add-on weights (LoRA) on a borrowed GPU while the big model stays frozen in 4-bit. The best version on validation data becomes a small adapter file that the app loads on a normal laptop.

---

## 13. Recommended Project Folder Structure

```
course_material_rag/
├── app.py                         # Streamlit entry: Chat page
├── pages/                         # Streamlit multipage (auto-discovered)
│   ├── 1_Documents.py             # upload, ingestion report, delete/replace
│   ├── 2_Memory.py                # view/edit/delete long-term memories
│   └── 3_Settings.py              # user selector, base/fine-tuned switch, thresholds (read-only display)
├── config.yaml                    # models, paths, chunk sizes, thresholds, budgets
├── chatbot/                       # the application package (modular monolith)
│   ├── __init__.py
│   ├── config.py                  # load config.yaml → frozen dataclass
│   ├── schemas.py                 # dataclasses: PageText, Chunk, RetrievedChunk, Memory, Turn, Answer, IngestReport
│   ├── db.py                      # SQLite schema (CREATE TABLE IF NOT EXISTS) + repository functions
│   ├── vectorstore.py             # Chroma client, lecture_chunks + user_memories helpers (user filter enforced)
│   ├── embeddings.py              # BGE load (cached), embed_passages(), embed_query()
│   ├── ingest/
│   │   ├── pdf_extract.py         # PyMuPDF: pages, spans, diagnostics
│   │   ├── preprocess.py          # cleaning, header/footer removal, heading detection
│   │   ├── chunking.py            # structure-aware chunker
│   │   └── pipeline.py            # ingest_pdf(), delete_document(), reindex_document()
│   ├── retrieval.py               # dense search, sufficiency gate, dedupe; optional bm25/rerank
│   ├── query.py                   # follow-up detection, query rewriting
│   ├── memory/
│   │   ├── short_term.py          # history window, token budget, rolling summary
│   │   └── long_term.py           # extract, dedupe/update, score, retrieve, expire
│   ├── prompts.py                 # ALL prompt templates (answer, rewrite, summary, memory extraction) — shared with SFT data building
│   ├── llm.py                     # backend switch (llama.cpp / transformers), adapter loading, generate(), count_tokens()
│   ├── grounding.py               # citation parsing, support check, mapping [n] → doc/page
│   └── rag.py                     # answer_question(): the 14-step orchestrator
├── notebooks/                     # experiments, inline code (project convention)
│   ├── 01_baseline_rag_syllabusqa.ipynb   # existing Stage 1
│   ├── 02_retrieval_eval_own_docs.ipynb   # Recall@k/MRR, model & chunk-size comparison, threshold calibration
│   ├── 03_build_sft_dataset.ipynb         # S1–S7 JSONL, splits
│   ├── 04_qlora_finetune.ipynb            # runs on RTX 3060 / Colab
│   ├── 05_answer_eval.ipynb               # SyllabusQA + own-doc answer metrics, base vs fine-tuned ablations
│   └── 06_memory_eval.ipynb               # scripted multi-session scenarios
├── tests/
│   ├── fixtures/                  # tiny PDFs: text-only, slide-style, scanned-like (image-only page), encrypted
│   ├── test_pdf_extract.py
│   ├── test_chunking.py
│   ├── test_db_isolation.py       # user A never sees user B's docs/memories
│   ├── test_retrieval_gate.py
│   ├── test_grounding.py
│   └── test_rag_smoke.py          # end-to-end with a stub LLM
├── data/
│   ├── raw/syllabusqa/            # third-party clone (gitignored)
│   ├── raw/own_docs/              # team's lecture PDFs (gitignored)
│   ├── eval/                      # own_questions.csv, qrels.csv, conversations.jsonl, memory_scenarios.jsonl (committed)
│   └── sft/                       # train/val JSONL (committed if small, else gitignored)
├── storage/                       # runtime state (gitignored): app.db, chroma/, uploads/<user_id>/<doc_id>.pdf
├── models/                        # gitignored: adapters/, gguf/
├── results/                       # CSV outputs (convention)
├── requirements.txt               # app + eval
├── requirements-train.txt         # peft, trl, bitsandbytes
├── ARCHITECTURE.md                # this blueprint
├── README.md · CLAUDE.md
```
`base_rag/base_rag.ipynb` stays as the original demo (or is retired once the Streamlit app replaces it).

### Key files — responsibility, I/O, callers

| File | Responsibility | Input → Output | Called by |
|---|---|---|---|
| `config.py` | Load/validate `config.yaml` once | path → `Config` | every module |
| `schemas.py` | Shared dataclasses (no logic) | — | all |
| `db.py` | Schema creation; repo functions `create_document`, `set_page_status`, `add_message`, `get_recent_messages`, `upsert_memory`, … all taking `user_id` | Python values ↔ rows | pipeline, rag, memory, UI |
| `vectorstore.py` | `upsert_chunks`, `query_chunks(user_id, emb, k, doc_ids=None)`, `delete_doc`, `upsert_memory`, `query_memories(user_id, …)`, `delete_memory` | vectors+meta ↔ hits | pipeline, retrieval, long_term |
| `embeddings.py` | Load BGE once; normalize; query prefix | `list[str]` → `ndarray` | pipeline, retrieval, long_term, grounding |
| `ingest/pdf_extract.py` | Open/validate PDF; per-page text, spans, diagnostics | path → `list[PageText]`, `ValidationResult` | pipeline |
| `ingest/preprocess.py` | Clean text, detect headers/footers + headings | `list[PageText]` → cleaned pages with heading paths | pipeline |
| `ingest/chunking.py` | Pack units into chunks with page range + section | pages → `list[Chunk]` | pipeline, notebook 02 |
| `ingest/pipeline.py` | Orchestrate ingestion, duplicates, versions, delete, compensating rollback | file, `user_id` → `IngestReport` | `pages/1_Documents.py` |
| `query.py` | `is_follow_up()`, `rewrite_query()` | question + turns → standalone query | rag |
| `retrieval.py` | Search, gate, relative cutoff, near-dup removal, optional hybrid/rerank | query → `list[RetrievedChunk]`, `sufficient: bool` | rag, notebooks |
| `memory/short_term.py` | Build window within budget; update rolling summary | `conversation_id` → `HistoryContext` | rag |
| `memory/long_term.py` | Extract/dedupe/store; score/retrieve; expire; list/delete | conversation / query, `user_id` → `list[Memory]` | rag, `pages/2_Memory.py` |
| `prompts.py` | Templates + `build_answer_messages(...)` | contexts → chat messages | rag, query, short_term, long_term, notebook 03 |
| `llm.py` | Load model (cached), base vs adapter, `generate()`, `count_tokens()` | messages → text | rag, query, short_term, long_term |
| `grounding.py` | Parse `[n]`, validate support, map to doc/page, format sources | answer + chunks → `Answer` (text, citations, warnings) | rag |
| `rag.py` | 14-step pipeline + logging | `user_id, conversation_id, question` → `Answer` | `app.py` |

### SQLite schema (sketch)
```sql
users(user_id TEXT PK, display_name, created_at, memory_enabled INT DEFAULT 1)
documents(doc_id TEXT PK, owner_user_id FK, file_name, content_hash, version INT, shared INT,
          n_pages, n_pages_ok, n_chunks, chunker_version, status, status_detail,
          superseded_by, uploaded_at, processed_at, UNIQUE(owner_user_id, content_hash))
pages(doc_id FK, page_no, char_count, image_area_ratio, garbled_ratio, status, PRIMARY KEY(doc_id, page_no))
conversations(conversation_id PK, user_id FK, title, rolling_summary, summary_upto_message_id, created_at, updated_at, closed_at)
messages(message_id PK, conversation_id FK, role, content, rewritten_query, citations_json, retrieval_log_json, model_tag, latency_ms, created_at)
memories(memory_id PK, user_id FK, type, content, importance, status, times_seen, source_conversation_id,
         superseded_by, created_at, updated_at, expires_at)
```
(Chunk text lives in Chroma; SQLite stores counts. A `chunks` mirror table is optional — add it only if BM25 hybrid is adopted, since BM25 needs all texts.)

---

## 14. Phased Implementation Roadmap

Priority: **MVP = Phases 1–7 + a basic Phase 11 UI**, usable with the *base* model. Fine-tuning (9) runs in parallel on GPU once Phase 6's prompt format is frozen.

### Phase 1 — Project setup
- **Objective:** reproducible environment, package skeleton, config.
- **Tasks:** extend `.venv`; add deps; create `chatbot/` skeleton, `config.yaml`, `schemas.py`, `db.py` with schema; update `.gitignore` (`storage/`, `models/`).
- **Files:** `chatbot/__init__.py, config.py, schemas.py, db.py`, `config.yaml`, `requirements-train.txt`, `tests/`.
- **Deps:** `pip install --timeout 180 --retries 10 pymupdf chromadb streamlit pyyaml pytest` ; CPU LLM: `pip install llama-cpp-python` (prebuilt CPU wheel: `--extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu`).
- **Output:** `python -c "import chatbot, fitz, chromadb, streamlit"` succeeds; `storage/app.db` created with tables.
- **Test:** `pytest` runs (empty suite + a schema test).
- **Done when:** fresh clone → setup in README works on two team laptops.
- **Pitfalls:** `chromadb` pulls `onnxruntime`/`pydantic` versions that may clash with Anaconda packages → install in the venv, pin versions once working; `llama-cpp-python` source build on Windows needs Visual Studio — use the prebuilt wheel.

### Phase 2 — PDF extraction
- **Objective:** reliable per-page text + diagnostics.
- **Tasks:** validation (magic bytes, size, encryption, open); `get_text("dict")`; page diagnostics and statuses; `IngestReport`.
- **Files:** `ingest/pdf_extract.py`, `tests/test_pdf_extract.py`, `tests/fixtures/*.pdf` (make a scanned-like fixture by inserting an image-only page with PyMuPDF).
- **Output:** list of pages with text + status; report string.
- **Test:** fixtures → expected statuses; run on all team PDFs and eyeball 10 pages.
- **Done when:** every page gets a status; image-only fixture flagged `likely_scanned`; nothing silently dropped.
- **Pitfalls:** multi-column layouts out of order → use `sort=True` and block order; ligatures (`ﬁ`) → NFKC; custom fonts → `garbled`.

### Phase 3 — Preprocessing and chunking
- **Objective:** clean, structure-aware chunks with correct page metadata.
- **Tasks:** cleaning rules; header/footer detection; heading detection; chunker; deterministic IDs.
- **Files:** `ingest/preprocess.py`, `ingest/chunking.py`, tests.
- **Deps:** `nltk` (`nltk.download('punkt_tab')`), BGE tokenizer via `transformers`.
- **Output:** `list[Chunk]`; a CSV dump per document for inspection.
- **Test:** no chunk > 450 tokens; no chunk crosses a top-level heading; page ranges correct on a hand-checked doc; same input → same IDs.
- **Done when:** team reviews 30 random chunks and agrees they're coherent.
- **Pitfalls:** heading detection too eager on bold text → require short line + size/pattern; slides with one word per page → merge rule.

### Phase 4 — Embedding and vector database
- **Objective:** index and search chunks.
- **Tasks:** `embeddings.py` (normalize, query prefix); `vectorstore.py` two collections; `ingest/pipeline.py` end-to-end incl. duplicates/delete/rollback.
- **Output:** `ingest_pdf()` populates Chroma + SQLite; `delete_document()` removes both.
- **Test:** ingest → count matches; re-ingest same file → no new chunks; delete → zero vectors with that `doc_id`; consistency check passes.
- **Done when:** 10+ real PDFs ingested in < 2 min on CPU.
- **Pitfalls:** forgetting to pass our embeddings makes Chroma use its default model → always pass `embeddings=`; mismatched distance (Chroma default L2) → set `metadata={"hnsw:space": "cosine"}` at creation; similarity = 1 − distance.

### Phase 5 — Basic RAG
- **Objective:** single-turn grounded answers in a CLI/notebook.
- **Tasks:** `llm.py` (transformers backend first; then GGUF backend); `prompts.py`; `retrieval.py` dense top-k; `rag.py` minimal.
- **Deps:** download GGUF: `huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct-GGUF qwen2.5-1.5b-instruct-q4_k_m.gguf --local-dir models/gguf`.
- **Output:** `answer_question()` returns text + chunk list.
- **Test:** 20 own-doc questions; measure latency + peak RAM (`psutil`) on CPU.
- **Done when:** answers sensible on ≥ 14/20; ≤ 15 s/answer CPU; RAM < 6 GB. **Decide LLM size here** (§10.2 rule).
- **Pitfalls:** wrong chat template → use the model's template (`chat_format="chatml"` / built-in GGUF template); `n_ctx` default 512 in llama.cpp → set `n_ctx=4096`; `n_threads` = physical cores.

### Phase 6 — Grounded answers and citations
- **Objective:** trustworthy answers.
- **Tasks:** sufficiency gate + relative cutoff; abstention path; `grounding.py` citation parse/validate/map; sources display data; strict vs labelled off-topic policy; **freeze prompt format v1** (unblocks Phase 9 dataset).
- **Output:** `Answer(text, citations=[{n, doc_name, pages, excerpt}], warnings, abstained)`.
- **Test:** 20 answerable + 20 unanswerable/off-topic questions → abstention precision/recall; fake citations `[9]` removed.
- **Done when:** off-topic questions abstain ≥ 90 %, answerable ones answered ≥ 80 % (initial thresholds, refined in Phase 12).
- **Pitfalls:** threshold set by intuition → calibrate on val questions; model writes "[1][2][3]" on everything → support check flags it.

### Phase 7 — Short-term memory
- **Objective:** multi-turn conversations.
- **Tasks:** persist conversations/messages; window + budget; rolling summary; follow-up detection; query rewrite; retrieval uses rewritten query.
- **Files:** `memory/short_term.py`, `query.py`.
- **Output:** follow-ups answered correctly; `messages.rewritten_query` logged.
- **Test:** 15 scripted 3-turn conversations: check rewrite quality + answers; a 30-turn conversation stays under budget.
- **Done when:** ≥ 80 % of scripted follow-ups resolved correctly; no context overflow.
- **Pitfalls:** rewriter answers instead of rewriting → few-shot prompt + max 48 tokens + strip; over-triggering follow-up detection on new questions → rewriting a standalone question is mostly harmless, accept.

**→ MVP checkpoint:** Phases 1–7 + basic Phase 11 chat/upload page = demo-able chatbot with the base model.

### Phase 8 — Long-term memory
- **Objective:** cross-session personalization, safely.
- **Tasks:** explicit-command detection; end-of-conversation LLM JSON extraction; dedupe/supersede; scoring/retrieval; expiry sweep; memory section in prompt; Memory page.
- **Files:** `memory/long_term.py`, `pages/2_Memory.py`, `tests/test_db_isolation.py`.
- **Output:** memories created, retrieved when relevant, editable/deletable.
- **Test:** scripted multi-session scenarios (§15.3); isolation test.
- **Done when:** relevant memory recall ≥ 80 %, irrelevant-memory injection ≤ 10 % on scenarios; isolation test passes.
- **Pitfalls:** 1.5B model emits invalid JSON → constrain with llama.cpp **JSON grammar** (`response_format={"type":"json_object"}`) and fallback to nothing; extractor invents facts → require user-message support.

### Phase 9 — LLM fine-tuning (GPU; can start after Phase 6)
- **Objective:** QLoRA adapter that beats the base model on val.
- **Tasks:** build S1–S7 (notebook 03) using `prompts.py` templates; human review of S4/S7; train (notebook 04); select checkpoint on val; merge + GGUF convert.
- **Deps:** `pip install --timeout 180 --retries 10 -r requirements-train.txt` (GPU machine only); llama.cpp repo for conversion scripts.
- **Output:** `models/adapters/qwen1.5b-rag-v1/`, `models/gguf/qwen1.5b-rag-v1-Q4_K_M.gguf`, training curves in `results/`.
- **Test:** val metrics vs base (§15.4); sanity-chat 10 conversations.
- **Done when:** fine-tuned ≥ base on val ROUGE-L and abstention F1, and false-abstain rate clearly below 0.248.
- **Pitfalls:** OOM on 6 GB → seq 1,536, r=8, grad checkpointing; overfitting to "abstain" → balance S2 vs S3; template mismatch between train and app → both import `prompts.py`; Colab disconnects → checkpoint to Drive every N steps; `bitsandbytes` on Windows → use a recent version (≥ 0.43) or train in Colab.

### Phase 10 — Complete system integration
- **Objective:** one pipeline with switchable model, both memories, full logging.
- **Tasks:** adapter/GGUF loading via config; fine-tuned model also used for rewriting/summary/extraction (or keep base for those if better on val); end-to-end tests with stub + real LLM.
- **Done when:** `test_rag_smoke.py` passes; demo script of 5 conversations runs on CPU laptop.
- **Pitfalls:** two LLMs loaded at once (base + FT) doubles RAM → load one at a time, switch = reload (or llama.cpp runtime LoRA).

### Phase 11 — Streamlit interface
- **Objective:** complete UI.
- **Tasks:** user selector; chat with streaming tokens, sources expander (doc, page, excerpt), abstention/warning badges; Documents page with ingestion report incl. unsupported pages, delete/replace; Memory page; Settings (model switch, memory on/off); conversation list.
- **Run:** `streamlit run app.py`.
- **Done when:** a non-team classmate completes upload → ask → follow-up → reopen conversation without help.
- **Pitfalls:** Streamlit reruns reload models → `@st.cache_resource`; long ingestion blocks UI → `st.status`/progress bar per page.

### Phase 12 — Evaluation and optimization
- **Objective:** evidence for the report; tuned thresholds.
- **Tasks:** everything in §15; ablation table; chunk-size and embedding comparison; latency/RAM profiling; optional hybrid/reranker if Recall@5 < ~0.8.
- **Output:** `results/*.csv`, figures, report section.
- **Done when:** every metric in §15 has a number, measured on held-out data.

---

## 15. Evaluation and Testing Strategy

### 15.1 Retrieval
- **Test set:** 50–100 questions over the team's own lecture PDFs (A6). Procedure: each member takes 2–3 PDFs, writes questions of mixed types (factual, definition, comparison, "which lecture covers…", unanswerable ~15 %), and records the **gold passage(s)** as `(doc_name, page, short quote)`. Because chunk IDs change with chunking config, gold is stored **by doc + page + quote**, and a chunk is "relevant" if it contains the quote (fuzzy match ≥ 90, `rapidfuzz` is already installed) or covers the page. Second member verifies 20 % for agreement. Split 30 % val (threshold tuning) / 70 % test.
- **Metrics:** Recall@5, Recall@10, MRR@10, nDCG@10 optional; retrieval latency (p50/p95 ms, embedding + search); also "no-answer detection" precision/recall of the sufficiency gate.
- **Comparison (fair):** same corpus, same chunking, same questions — `all-MiniLM-L6-v2` vs `bge-small-en-v1.5` vs `bge-base-en-v1.5` (only if RAM/latency allow; on 5k chunks it does, ~440 MB). Then chunk size 200/300/450 with the winning embedder. Then dense vs hybrid (RRF) vs +reranker. Adopt bge-base only if Recall@5 improves meaningfully (e.g. ≥ 3–5 points) at acceptable latency.
- **SyllabusQA** keeps its role as the answer-level benchmark comparable to the paper.

### 15.2 Answers
| Criterion | Method |
|---|---|
| Correctness | SyllabusQA: ROUGE-L, BERTScore (as Stage 1). Own docs: manual 1–3 rubric on ~60 answers |
| Faithfulness / groundedness | Manual: is each claim supported by the cited excerpt? Automatic proxy: share of sentences passing the support check (optional NLI) |
| Relevance | Manual 1–3 |
| Citation accuracy | Citation precision (cited chunk supports sentence) and recall (supported sentences cited) on ~40 answers |
| Abstention | On answerable + unanswerable sets: no-answer accuracy, **false-abstain rate**, F1 (same definitions as Stage 1) |
| Explanation quality | Manual 1–3 (clarity, example, structure), two raters, blind to model |

Use a shared rubric spreadsheet; report inter-rater agreement (Cohen's κ) — professors like this.

### 15.3 Memory
Scripted scenarios in `data/eval/memory_scenarios.jsonl` (~30), each a sequence of sessions with expected effects:
- **Follow-up resolution:** % of follow-ups whose rewritten query names the right entity (manual check) + answer correctness.
- **Short-term retention:** fact stated in turn 1, asked in turn 6/12 → retained?
- **Persistence:** memory created in session 1 retrieved in session 2 after app restart.
- **Relevant retrieval / irrelevant rejection:** memory recall@3 on relevant probes; rate of memory injection on unrelated probes.
- **Update/deletion:** changed preference supersedes old; deleted memory never retrieved again (SQLite + Chroma both checked).
- **Isolation:** automated test, user B probes for user A's memory text → must be 0 hits.

### 15.4 Fine-tuned vs base — isolating causes
Run an **ablation matrix** on the same held-out questions with fixed retrieval (cached retrieved chunks so retrieval is identical across runs):

| Run | LLM | Lecture RAG | Memory/history |
|---|---|---|---|
| A | base | ✗ (closed-book) | ✗ |
| B | base | ✓ | ✗ |
| C | **fine-tuned** | ✓ | ✗ |
| D | base | ✓ | ✓ |
| E | **fine-tuned** | ✓ | ✓ |

- B − A = effect of RAG; C − B = effect of fine-tuning on single-turn grounded QA; D − B = effect of memory; E − D = fine-tuning effect in multi-turn.
- Metrics per run: ROUGE-L/BERTScore (SyllabusQA test, comparable to paper Table 4 SFT+RAG 0.429/0.702), abstention F1 + false-abstain rate, multi-turn conversation success (manual), groundedness, instruction-format compliance (% answers with valid citations / exact abstention phrase), latency (s/answer, tok/s) and peak RAM on the CPU laptop.
- Also check the fine-tuned model didn't degrade general chat (10 generic prompts, manual).

### 15.5 Software tests
`pytest`: unit (extraction, chunking, grounding, gate), isolation, idempotent re-ingestion, smoke test with a stub LLM (deterministic, fast, no model download in CI).

---

## 16. Risks, Limitations, and Mitigation

### 16.1 PDF processing
| Limitation | Detection / communication | Mitigation / future |
|---|---|---|
| Scanned PDFs, image-only pages | Per-page `char_count` + `image_area_ratio` → `likely_scanned`; listed in ingestion report and on Documents page; doc status `processed_with_warnings` / `failed_mostly_scanned` | Ask for the digital version. **Future:** OCR (e.g. Tesseract/docTR) — *not* in current scope |
| Text inside images, diagrams, charts | `image_heavy` flag; answer may lack figure info | Documented limitation. **Future:** multimodal models |
| Garbled text from broken fonts | `garbled_ratio` | Flag; re-export PDF |
| Tables / formulas lose structure | — | Keep table rows as lines; documented limitation |

### 16.2 Hardware
| Risk | Mitigation |
|---|---|
| Slow CPU inference | Q4 GGUF via llama.cpp; 1.5B model; ~3.5k prompt budget; greedy; streaming tokens to UI so it feels responsive; rewrite only for follow-ups; memory extraction at session end |
| RAM | One LLM loaded (~1.2 GB) + BGE (~130 MB) + Chroma (small) ≈ 2–3 GB; models cached once; never load base and FT simultaneously |
| Model size | Measured selection rule (§10.2); 0.5B fallback |
| Fine-tuning infeasible on CPU | QLoRA on RTX 3060 or Colab/Kaggle T4; adapters are small and portable |
| Quantization quality loss | Q4_K_M is usually close to fp16; verify by running the val set with both (on GPU) once |

### 16.3 RAG
| Risk | Mitigation |
|---|---|
| Poor chunking | Structure-aware chunker, heading prefixes, chunk-size experiment, manual review of 30 chunks |
| Retrieval errors | Recall@k evaluation; hybrid BM25 for keyword/acronym queries; reranker if needed; neighbour expansion (fetch `chunk_index ± 1`) for cut-off context |
| Missing context | Sufficiency gate → honest abstention; suggest related document |
| Incorrect citations | Model only emits `[n]`; code maps to doc/page; support check; UI shows excerpt |
| Hallucination | Gate + rules + fine-tuning + citation validation (§7.2) |
| Duplicate content | Hash dedupe of files; deterministic IDs; delete-before-reindex; near-duplicate hit removal |

### 16.4 Memory
| Risk | Mitigation |
|---|---|
| Irrelevant memory retrieval | Threshold + top-3 cap; no section if nothing passes; evaluated rejection rate |
| Outdated memories | Supersede on conflict; `expires_at`; recency decay; user editing |
| Excessive history | Hybrid window + rolling summary with token budget |
| Privacy | Local only; user can view/delete/disable; never store sensitive categories; telemetry off; `storage/` gitignored |
| User isolation | `user_id` mandatory in every repository/vectorstore call; isolation tests |
| Memory treated as fact source | Separate labelled prompt section; not citable; covered in SFT data (S6) |

---

## 17. Answers to the 12 Architectural Questions

1. **Separate Chroma collections?** **Yes**: `lecture_chunks` and `user_memories`. Different content, lifecycle (document-versioned vs per-user mutable), filters, and similarity thresholds; mixing them would let a memory masquerade as citable evidence and makes deletion/isolation harder. Same embedding model, so no extra RAM.
2. **Short-term memory location?** **Both** — SQLite as source of truth (restart-safe, reopenable, evaluable), `st.session_state` as a cache for the active conversation.
3. **Summarization vs window?** **Hybrid**: last 3 exchanges verbatim + rolling ≤ 200-token summary of older turns, refreshed only on overflow.
4. **Detect scanned pages without OCR?** Per-page heuristics from PyMuPDF: very low extractable characters + large image area ratio (`get_image_info()` bboxes) → `likely_scanned`; garbled-character ratio for broken fonts; report every flagged page to the user and in document status.
5. **Reranker in MVP?** **No.** Measure dense Recall@5/MRR first (Phase 12); add hybrid BM25 (already a dependency) and/or a MiniLM cross-encoder only if Recall@5 < ~0.8 or the gate is poorly calibrated. It costs ~0.3–1 s per query on CPU.
6. **Isolation?** `owner_user_id`/`user_id` on every SQLite row and Chroma metadata; filters enforced inside `db.py`/`vectorstore.py` (no un-scoped query function exists); per-user upload folders; optional `shared` flag for course documents; automated isolation tests. Real authentication is future work (A3).
7. **Unrelated questions?** Sufficiency gate fails → default *strict* answer "not covered in your uploaded lectures"; configurable *labelled* mode allows brief general-knowledge answers under an explicit banner without citations. Greetings handled by rules.
8. **Is context sufficient?** Code-level: best chunk similarity ≥ calibrated `τ_lecture` and ≥ 1 chunk after relative cutoff (reranker score later). Model-level: trained to abstain when excerpts don't contain the answer. Post-hoc: citation support check.
9. **Model loading on CPU/16 GB?** Load once per process with `st.cache_resource`; Q4_K_M GGUF via `llama-cpp-python` (`n_ctx=4096`, `n_threads`=physical cores); one LLM in memory at a time; BGE on CPU; peak ≈ 2–3 GB.
10. **Local vs API?** **Local.** Meets the open-source/no-cloud constraint, keeps student data private, works offline, and is the only way to use *our* fine-tuned adapter without paying for hosting. GPU is used only temporarily for training.
11. **Combine memory and lecture retrieval without confusion?** Two separate retrieval calls, two separate prompt sections with explicit headings and instructions ("memory = about the student, not a source"); only lecture excerpts are numbered `[n]` and citable; citations mapped by code; SFT data teaches the distinction.
12. **What goes to long-term memory?** User-stated, durable, reusable facts: preferences, goals (with expiry), recurring struggles/interests, short session summaries. Everything else — individual Q&A, lecture content, explanations, chit-chat, sensitive data — stays only in conversation history (or isn't stored).

---

## 18. Final Development Priorities

1. **MVP first (Phases 1–7 + basic UI):** ingestion with unsupported-page reporting → dense RAG with citations and abstention → multi-turn with rewriting. Base Qwen2.5-1.5B. This alone is a complete, demo-able project.
2. **Freeze prompt format at Phase 6**, then start **Phase 9 (QLoRA) in parallel** on the GPU — it is the project's required trained component and must not slip.
3. **Own evaluation set early** (during Phases 2–5): 50–100 questions with gold passages + unanswerable ones; it drives every threshold and model choice.
4. **Long-term memory (Phase 8)** after MVP is stable — valuable but the riskiest for quality.
5. **Evaluation + ablations (Phase 12)** produce the report's core evidence: RAG effect, fine-tuning effect, memory effect, CPU latency/RAM.
6. **Optional only if metrics justify:** hybrid BM25, reranker, bge-base, Qwen2.5-3B, memory consolidation.

Suggested team split (adjust): ingestion + chunking (1 person) · retrieval + evaluation set + metrics (1) · LLM, prompts, grounding, fine-tuning (1) · memory + Streamlit UI (1).
