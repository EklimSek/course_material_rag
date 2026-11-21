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
- **Own documents (by CHHEOUN Chanvistar, merged from `Vistar-Branch` 2026-11-21):** `data/own_qa/` holds 22 AUPP course documents as `.txt` (UTF-8; file name = `syllabus_name`), the originals (PDF / DOCX) in `data/own_qa/ORIGINAL/`, and `own_qa.json` with 250 questions in SyllabusQA format (10 per document, 30 + 20 for the two ITM 454 documents). Used as an out-of-domain test set. All answer spans appear verbatim in the text.
  - The type mix differs from SyllabusQA: about 19% each for single factual, multi factual and yes/no, 11% each for the other four. Report the type-balanced average too.
  - Four documents have only 2–4 chunks, so they test the model, not retrieval. `Critical_Thinking_Fall_2024` and `_Spring_2025` are 96% the same text (different questions).
  - No gold page / passage column yet.

## Notebooks (`notebooks/`)
All code is written **inline in the notebook cells**, which the team runs themselves; there are no `.py` modules. `base_rag/base_rag.ipynb` is the standalone "upload any document" demo.

| Notebook | What it does | Output |
|---|---|---|
| `01_baseline_rag_syllabusqa.ipynb` | **Stage 1.** Chunks the syllabi (1,000 / 200), embeds them with BGE, takes the top-5 chunks from the question's own syllabus, answers with Qwen 1.5B (greedy, max 256 tokens, batched, resumable), then scores ROUGE-L and BERTScore (`deberta-xlarge-mnli`, as in the paper) plus no-answer accuracy and the false-abstain rate. Compares the scores with the paper's Table 4 | `results/rag_<split>_<run>.csv`, `_scored.csv`, `_summary.csv`, `comparison_with_paper_*.csv` |
| `02_hybrid_rerank_syllabusqa.ipynb` | **Stage 2.** Same chunks, prompt, Qwen and scoring as 01; only retrieval changes: BGE + BM25 (`rank_bm25`, nltk stopwords) merged with RRF (k = 60) into 20 candidates, reranked by `BAAI/bge-reranker-base` (fp16, raw scores), top 5 to Qwen. Compares with the Stage 1 results on the same questions (bootstrap 95% interval) and the paper | `results/rag_<split>_hybrid-rerank_qwen2.5-1.5b_k5*.csv`, `stage2_vs_stage1_*.csv` |
| `03_qlora_finetune_syllabusqa.ipynb` | **Stage 3.** Same retrieval and scoring as 01. QLoRA (4-bit NF4, LoRA r = 16 on all attention and MLP projections, loss on answer tokens only) on train, evaluates on val / test, plots loss curves and an answered-vs-abstained confusion matrix. `TRAIN = False` by default, so it only re-scores the saved answers | `models/qlora_r16/{epoch1,epoch2,final}/`, `results/rag_<split>_bge-small_qwen2.5-1.5b-qlora_r16_k5*.csv`, `train_log_qlora_r16.csv`, plots |
| `04_hybrid_rerank_qlora_syllabusqa.ipynb` | **Stage 2 + 3.** Retrieval from 02 (cells copied unchanged) + the 4-bit Qwen with the `final` adapter and the Stage 3 prompt (no cite rule). Main comparison is with Stage 3 (bootstrap 95% interval); also a table of all four systems and the paper | `results/rag_<split>_hybrid-rerank_qwen2.5-1.5b-qlora_r16_k5*.csv`, `all_stages_*.csv` |
| `05_own_docs_final_vs_baseline.ipynb` | **Own documents (out of domain).** 250 team-written questions over 22 AUPP documents in `data/own_qa/` (SyllabusQA format, JSON + `.txt`). Runs the baseline (01: BGE + base Qwen, Stage 1 prompt) and the final system (04: hybrid + rerank + `final` adapter, Stage 3 prompt) unchanged on the same questions. Adds a type-balanced average (the set has more factual / yes-no questions) and a per-document bootstrap | `results/rag_own_*.csv`, `own_final_vs_baseline_{summary,bootstrap,per_document}.csv` |
| `pdf_qa_finetuned.ipynb` | Demo: ask questions about any PDF (`my_document.pdf` by default) with Qwen + the `final` adapter | none |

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
  - Results are in `results/rag_test_bge-small_qwen2.5-1.5b_k5_*.csv`.
- [ ] Do any prompt tuning on **val**, never on test.
- [x] Stage 2: **full test run 2026-11-18: no significant change.** ROUGE-L 0.315 → 0.313 (95% interval −0.014 to +0.012), BERTScore 0.602 → 0.608 (−0.003 to +0.015), false abstain 0.248 → 0.228, no-answer accuracy 0.465 → 0.439. On average 1.87 of the 5 chunks differ from Stage 1. Likely reason: a syllabus has only about 25 chunks, so BGE top-5 already finds the right part; the bottleneck is the base model, as Stage 3 shows (same retrieval, much better scores).
- [x] Stage 2 + 3: **full test run 2026-11-19: no significant change vs Stage 3.** ROUGE-L 0.409 → 0.410 (95% interval −0.009 to +0.012), BERTScore 0.677 → 0.681 (−0.004 to +0.011), false abstain 0.110 → 0.105, no-answer accuracy 0.703 → 0.690. 35 answerable questions newly answered, 31 newly refused. Took 47.8 min (2.6 s per question). Confirms retrieval is not the bottleneck, with or without fine-tuning. Results in `results/rag_test_hybrid-rerank_qwen2.5-1.5b-qlora_r16_k5*.csv` and `all_stages_test_*.csv`.
- [x] Stage 3: QLoRA fine-tuning (by REN Vireakyuth, merged from `qlora-branch` 2026-11-17). Rank 16, 2 epochs on train; `final` (= epoch 2) picked on val (ROUGE-L 0.394 vs 0.378 for epoch 1). **Test: ROUGE-L 0.409, BERTScore 0.677, false abstain 0.110** (paper's 13B SFT + RAG: 0.429 / 0.702). The training prompt drops the "cite [n]" rule because the human answers have no citations, so the demo must show sources separately.
- [x] **Own documents, full run 2026-11-21 (notebook 05, 250 questions, 22 documents): the final system is clearly better than the baseline.** ROUGE-L 0.462 → 0.593 (+0.131; 95% interval +0.088 to +0.175 by question, +0.087 to +0.172 by document), BERTScore 0.694 → 0.801 (+0.108). Type-balanced ROUGE-L 0.427 → 0.565. False abstain 0.135 → 0.027, no-answer accuracy 0.593 → 0.889. Better on 20 of 22 documents (worse on `COMM103` −0.096 and `HUMN110_Midterm` −0.077). Biggest gains: yes/no (0.654 → 0.872), no answer (0.550 → 0.889), multi reasoning (0.194 → 0.410); single reasoning false abstain 0.481 → 0.037. Scores are higher than on SyllabusQA for both systems, so compare systems, not datasets.
- [ ] The Streamlit demo and the report.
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
- Write results to `results/` as CSV.
