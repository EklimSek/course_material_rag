# Session notes, 2026-10-26: Base RAG notebook, setup, and LLM fine-tuning ideas

A summary of a working session with Claude Code, kept for later review.

---

## 1. What we decided

- **Change of direction under consideration:** follow the SyllabusQA paper and **fine-tune the LLM**, keeping the
  retriever **fixed**. This was the reverse of the original proposal, which trained only the retriever.
- **First, a base RAG experiment:** a standalone notebook that has nothing to do with the dataset. Upload any
  document, ask questions, and watch every step of the pipeline. **Nothing is trained.**
- **Retriever: BGE dense embeddings only**, with no BM25.
- **Hugging Face cache stays in its default location** (`C:\Users\User\.cache\huggingface`). We chose not to move it.

---

## 2. The notebook: `base_rag/base_rag.ipynb`

All code is written directly in the notebook cells, so it can be run top to bottom.

| Section | What happens |
|---|---|
| 0. Setup | Settings: `CHUNK_SIZE=1000`, `OVERLAP=200`, `TOP_K=4`, `EMBED_MODEL`, `LLM_NAME` |
| 1. Load | **Upload** button (PDF / DOCX / TXT), or set `DOC_PATHS`. Text is cleaned |
| 2. Chunk | Paragraph-packed chunks of up to 1,000 characters, with about 200 characters of overlap |
| 3. Embed chunks | `BAAI/bge-small-en-v1.5` → one normalised 384-number vector per chunk (done once) |
| 4. Embed question | The same BGE model, with the query prefix added **to the question only** |
| 5. Retrieve | Cosine similarity (dot product of normalised vectors) → top-k chunks |
| 6. Prompt | The **full text** of the top-k chunks is pasted in as sources `[1]..[k]`, plus rules and the question |
| 7. Generate | `Qwen/Qwen2.5-1.5B-Instruct`, fp16, greedy decoding → answer with `[n]` citations |
| 8. `ask()` | Steps 4–7 in one call. Includes an off-topic test question that should be "not found" |
| 9. Try it | Text loop: type questions, `quit` to stop |

**Usage:** run section 1, click Upload, then run the remaining cells. Scanned PDFs need OCR first.

**Status:** loading and chunking have been tested; BGE, the upload widget and generation have not.
Both models are now fully downloaded.

---

## 3. Concepts explained

### The RAG flow
```
document → load → chunk → embed chunks (once)
question → embed question (same model) → cosine similarity → top-k chunks
         → paste chunk TEXT into prompt → LLM writes answer with citations
```

### BGE vs. BM25
- **BGE** is a pretrained neural **embedding** model: text → a dense vector of 384 numbers that captures
  meaning, so "late work" ≈ "overdue assignments".
- **BM25** is **not** an embedding model. It scores chunks by shared keywords (word counts and how rare each word
  is), giving sparse vectors and no neural network.
- The chunks and the question **must go through the same model**, so their vectors are comparable.
- BGE expects the instruction `"Represent this sentence for searching relevant passages: "` in front of
  **queries only**.

### What the LLM receives: top-k chunks or keywords?
- It receives the **full text of the top-k chunks**. Those chunks *are* the context, like an open-book exam.
- Embeddings are only used to **find** chunks. The LLM never sees vectors.
- Keywords would lose meaning: "10% per day" vs. "10% total".
- A bigger k means a better chance of including the right chunk, but a longer and slower prompt with more noise.
  **k = 3–5** suits ~1,000-character chunks and a 1.5B model.
- The LLM only sees the top-k chunks, so **if retrieval misses, the LLM can't answer correctly.**

### What fine-tuning the LLM in RAG means
- It teaches the model **how to answer from retrieved chunks**, **not** the facts of the documents.
- **Training example:** `rules + retrieved chunks + question` → `reference answer`.
  - Use SyllabusQA `train.csv` (3,018 pairs). The chunks come from the **fixed retriever** run on each question,
    so the model learns to deal with realistic, noisy chunks.
  - Include **no-answer** questions (about 14%) so the model learns to say "not found".
- **What the model learns:** stick to the sources, ignore irrelevant chunks, abstain when it should, answer
  concisely, cite consistently.
- **On a 6 GB GPU:** **QLoRA** (4-bit frozen base model plus small trainable LoRA matrices) using `peft`, `trl`
  (`SFTTrainer`) and `bitsandbytes`. Compute the loss on the answer tokens only. Select by **val** scores and run
  test once.
- **Comparison:** the same fixed retriever with base Qwen vs. fine-tuned Qwen, measured with ROUGE-L / BERTScore,
  no-answer accuracy and faithfulness.

### Best approach for a local LLM used every day (recommendation)
Copy the paper's **method**, not its model. The paper fine-tuned **LLaMA 2**. Newer small models are stronger at
the same size, and LLaMA 2 7B barely fits in 6 GB.

| Step | Effort | Expected gain |
|---|---|---|
| Swap Qwen 1.5B → **Qwen2.5-3B-Instruct** (4-bit) and compare | 10 min | Medium |
| Add a **reranker** (e.g. `bge-reranker-base`): retrieve the top 20, re-score them, keep 4 | 1 hour | **High** |
| Use hybrid search (BGE + BM25) and/or **fine-tune BGE** (`src/train_retriever.py`) | Already written | **High** |
| **QLoRA** fine-tune of the LLM on SyllabusQA RAG examples | 1–2 days | Medium (abstaining, faithfulness, brevity) |
| Merge LoRA → **GGUF** 4-bit → run with **llama.cpp / Ollama** | A few hours | Makes daily use practical |

Story for the report: base RAG → better retrieval → fine-tuned LLM, with each step measured on the same val set.

---

## 4. Environment work done

- **Installed in `.venv`:** `torch 2.6.0+cu124` (GPU works: RTX 3060 Laptop), `sentence-transformers 6.2.0`,
  `transformers 5.20.2`, `accelerate 1.15.0`, `pypdf 6.21.2`, `python-docx 1.2.0`. `ipywidgets 7.8.1` was
  already present.
- **pip warning:** Anaconda's `httpcore 1.0.2` wants `h11<0.15`, but `h11 0.16` was installed. Tested and
  **harmless** (`httpx` and `huggingface_hub` requests work).
- **Models downloaded** to `C:\Users\User\.cache\huggingface\hub`: BGE-small (128 MB) and Qwen2.5-1.5B-Instruct
  (about 2.95 GB, verified complete).
- **Cleaned up** about 5.3 GB of leftovers: the torch wheel in Downloads and the half-finished `pip-unpack-*`
  folders in `%TEMP%`.

### Network lessons (this connection drops large downloads)
- **pip can't resume.** The torch install failed three times: at 726 MB and 1.1 GB on Oct 23, and at 0 bytes
  after 20 minutes on Oct 26.
  **Fix:** download the wheel with `curl.exe -L -C - -o <file> <url>` (rerun to resume), then
  `pip install <file>.whl`.
- **Install torch first**, then `sentence-transformers` and the rest. Otherwise pip pulls a CPU-only torch from
  PyPI.
- **Hugging Face's Xet downloader restarts from zero** if it's interrupted (for example, by re-running the
  notebook cell). If a model download keeps restarting, stop the cell and download in a terminal over plain,
  resumable HTTP:
  ```powershell
  $env:HF_HUB_DISABLE_XET = "1"
  .venv\Scripts\hf.exe download <model-id>
  ```
- In PowerShell, red `NativeCommandError` text around pip output is usually just pip writing notices to
  stderr, not a real error.

---

## 5. Next steps

- [ ] Run `base_rag/base_rag.ipynb` end to end on a real document (kernel: **Python (course-rag)**).
- [ ] Try `LLM_NAME = "Qwen/Qwen2.5-3B-Instruct"` and compare answers with 1.5B.
- [ ] Decide on the direction: fine-tune the LLM (paper style) vs. fine-tune the retriever (original proposal), or both.
- [ ] If fine-tuning the LLM: build the RAG-format SFT data from `train.csv` with the fixed retriever, train with
  QLoRA, and evaluate on val.
- [ ] Optional: add a reranker after BGE.
