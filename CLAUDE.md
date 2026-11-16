# Course-Material QA Assistant (RAG): ITM 454 NLP final project

The team is SEK Eklim, KEO Phlyna, REN Vireakyuth and CHHEOUN Chanvistar (AUPP). The proposal is `Final Project Proposal.docx`.

**Goal:** a student asks a question about a course document, for example "What is this course about?" or "What's the late policy?". The system **retrieves** the relevant chunks and a **small local LLM** writes a clear answer with **citations**.

**Direction (changed 2026-10-27, replaces the proposal's "train only the retriever"):** the retriever is **not trained**.
1. **Stage 1:** baseline RAG with pretrained BGE-small and Qwen2.5-1.5B-Instruct, compared with the SyllabusQA paper (ROUGE-L, BERTScore).
2. **Stage 2:** better retrieval without training: a reranker and hybrid search (BGE + BM25).
3. **Stage 3:** QLoRA fine-tuning of the LLM on SyllabusQA RAG prompts, as the paper's SFT + RAG did. This is the only trained component, so it must not be dropped.

**Direction extended (2026-10-30):** the project grows into a multi-turn educational chatbot over uploaded lecture PDFs, with short-term and long-term memory and the fine-tuned LLM from Stage 3. The approved design is in **`ARCHITECTURE.md`**; follow it, and treat its section 0 (decisions A1–A7) as the defaults until the team changes them. Key points:
- The app runs CPU-only on 16 GB RAM (Qwen2.5-1.5B as a Q4 GGUF through `llama-cpp-python`). The GPU is only for QLoRA training and batch evaluation.
- PyMuPDF extraction, **no OCR**. Pages with little or no text are flagged and reported, never silently accepted.
- BGE-small for chunks and memories. ChromaDB has two collections, `lecture_chunks` and `user_memories`. SQLite is the source of truth.
- Only lecture excerpts are citable. Memories and history go in separate prompt sections.
- MVP = Phases 1–7 plus a basic Streamlit UI, using the base model. Fine-tuning (Phase 9) starts once the prompt format is frozen in Phase 6.

The old retriever-training pipeline (src/, notebooks 00–07, silver qrels, TF-IDF/BM25 results, guides, `plan.md`) was moved to `archive/old_retriever_pipeline/` for reference only.

## Environment
- Windows. The virtual environment is `.venv`, built on Anaconda Python 3.12 with `--system-site-packages`, so pandas, scikit-learn and nltk come from Anaconda.
  - Run scripts with `.venv\Scripts\python.exe src\<script>.py` from the project root.
- GPU: RTX 3060 Laptop with 6 GB. PyTorch is installed from the CUDA 12.4 index (`--index-url https://download.pytorch.org/whl/cu124`).
- PyPI downloads have timed out on this network before, so use `pip install --timeout 180 --retries 10`.
- `ranx` was dropped because its dependencies are too heavy. The metrics are implemented by hand in `src/eval_retrieval.py`.
- Ollama is **not** installed. The generator runs through Hugging Face `transformers` instead (`src/generate.py`).
- `data/raw/syllabusqa` is a third-party clone. Only its data files are read; its code is never run. Its own scripts need hydra, langchain and an OpenAI key.

## Data
- **SyllabusQA** (Fernandez et al., 2024, https://github.com/umass-ml4ed/SyllabusQA) is cloned into `data/raw/syllabusqa`.
  - **Syllabi:** 63 syllabi in `syllabi/syllabi_redacted/text/*.txt`, read with ISO-8859-1 encoding. The file name equals the `syllabus_name` column.
  - **Question-answer pairs:** `data/dataset_split/{train,val,test}.csv`, with 3,018 / 957 / 1,103 pairs. No syllabus appears in two splits.
  - **Columns:** `id, syllabus_name, question_type, question, answer, answer_span_1..5, reasoning_step_1..5`.
  - **7 question types, about 14% each:** yes/no, single factual, multi factual, single reasoning, multi reasoning, summarization, no answer.
  - **Answer spans** exist only for yes/no, single factual, multi factual and summarization questions. Some are copied word for word, others are paraphrased.
- **The dataset has no chunk IDs.** The old pipeline built silver chunk labels by fuzzy-matching answer spans (archived). Stage 1 is scored on answers only, so it needs none.
- **Own documents (TODO by the team):** put PDFs, DOCX or TXT files in `data/raw/own_docs/` and write about 100–200 QA pairs. They are used as an out-of-domain test set.

## Notebooks (`notebooks/`)
All code is written **inline in the notebook cells**, which the team runs themselves; there are no `.py` modules. `base_rag/base_rag.ipynb` is the standalone "upload any document" demo.

| Notebook | What it does | Output |
|---|---|---|
| `01_baseline_rag_syllabusqa.ipynb` | **Stage 1.** Chunks the syllabi (1,000 / 200), embeds them with BGE, takes the top-5 chunks from the question's own syllabus, answers with Qwen 1.5B (greedy, max 256 tokens, batched, resumable), then scores ROUGE-L and BERTScore (`deberta-xlarge-mnli`, as in the paper) plus no-answer accuracy and the false-abstain rate. Compares the scores with the paper's Table 4 | `results/answers/rag_<split>_<run>.csv`, `results/scored/…_scored.csv`, `results/summaries/…_summary.csv`, `results/comparison_with_paper/`, `results/prompt_tuning/` |

### Paper reference (Table 4, test set)
| Model | ROUGE-L | BERTScore |
|---|---|---|
| LLaMA-2-7B + RAG, zero-shot | 0.111 | 0.488 |
| LLaMA-2-70B + RAG, zero-shot | 0.146 | 0.520 |
| LLaMA-2-13B + SFT + RAG | 0.429 | 0.702 |

The paper used BM25 with k = 5. Its human answers are "Yes"/"No" for yes/no questions and exactly "No/insufficient information" for no-answer questions. Our prompt copies that style, and `[n]` citations are stripped before scoring.

## Status (2026-10-27)
- [x] Wrote `notebooks/01_baseline_rag_syllabusqa.ipynb` and smoke-tested it through ROUGE on 35 test questions, 5 per type.
  - Generation takes about 1.3 s per question, so the full test split takes about 25 min.
  - ROUGE-L was 0.26 on those 35 questions.
  - The 1.5B model often wrongly says "not found" on reasoning questions, and sometimes answers no-answer questions anyway.
- [x] **Full test run (1,103 questions), 2026-10-27:** ROUGE-L **0.315** and BERTScore **0.602**. The paper's zero-shot + RAG scores are 0.111–0.146 and 0.488–0.520.
  - No-answer accuracy is 0.465.
  - The false-abstain rate is **0.248**: Qwen refuses about half of the reasoning questions.
  - About 44% of the ROUGE comes from yes/no and no-answer questions, whose human answers are very short. Without them, ROUGE-L is 0.246.
  - Results are in `results/<type>/rag_test_bge-small_qwen2.5-1.5b_k5*.csv`.
- [x] **Full val run, v0 prompt (957 questions):** ROUGE-L 0.318, BERTScore 0.607, no-answer accuracy 0.519, false abstain 0.262 (`results/<type>/rag_val_bge-small_qwen2.5-1.5b_k5_v0_08cfc352*`).
- [x] **Prompt-tuning setup in notebook 01 (2026-11-15).**
  - Prompt versions v0–v3 plus optional few-shot from train (section 5).
  - The run name includes a hash of the prompt and settings. Trial runs save scores with a `_n140` suffix.
  - `postprocess()` adds code guardrails (section 8).
  - The retrieval-score gate is in section 12. It doesn't help with BGE-small: the median top-1 score is 0.66 for answerable questions vs 0.62 for no-answer ones.
  - Runs are logged to `results/prompt_tuning/prompt_tuning_val.csv` (section 13), and `data/prompts/rag_prompt_<v>.json` is the freeze (section 14).
  - The dev baseline (v0, 140 questions) is logged.
- [ ] Run v1–v3 (+ few-shot) on 140 val questions, confirm the winner on full val, freeze it, then run test once. The Stage 3 data must load the frozen JSON.
- [ ] Stage 2: add a reranker and hybrid search.
- [ ] Stage 3: QLoRA fine-tuning of the LLM.
- [ ] Own documents, the Streamlit demo and the report.
- [x] Architecture blueprint approved (`ARCHITECTURE.md`, 2026-10-30). No application code yet.
- Chatbot roadmap (`ARCHITECTURE.md` §14):
  - [ ] 1 Project setup
  - [ ] 2 PDF extraction
  - [ ] 3 Preprocessing and chunking
  - [ ] 4 Embedding and ChromaDB
  - [ ] 5 Basic RAG
  - [ ] 6 Grounded answers and citations (freeze the prompt format)
  - [ ] 7 Short-term memory (MVP checkpoint)
  - [ ] 8 Long-term memory
  - [ ] 9 QLoRA fine-tuning
  - [ ] 10 Integration
  - [ ] 11 Streamlit UI
  - [ ] 12 Evaluation and optimization
  - [ ] Own evaluation set: 50–100 questions with gold passages, built during Phases 2–5

## Conventions
- **Experiments** (evaluation, dataset building, fine-tuning) are written inline in notebook cells, not hidden in `.py` modules. Notebooks find the project root themselves, so they work from `notebooks/` or from the root.
- **The chatbot app** is the exception (decided 2026-10-30). It lives in the importable `chatbot/` package plus `app.py` and `pages/`, because Streamlit and the tests need importable code. See `ARCHITECTURE.md` §13.
- Never tune on test. Model and checkpoint selection uses val only.
- Write results to `results/` as CSV, one folder per file type:
  - `answers/`: raw model answers, which are also the resume cache.
  - `scored/`: per-question scores.
  - `summaries/`: overall and per-type tables.
  - `comparison_with_paper/`.
  - `prompt_tuning/`: one row per run.
  - A new kind of output gets its own folder (e.g. `training/`).
