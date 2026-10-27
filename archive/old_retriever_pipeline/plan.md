# Course-Material QA (RAG): data, pipeline, training and evaluation plan

## Context
Your team's proposal (`D:\course_material_rag\Final Project Proposal.docx`) for ITM 454 commits to two things:
- **Train only the retriever.** You compare TF-IDF/BM25 against a fine-tuned transformer.
- **Use a pretrained small LLM as the generator,** running locally.

Your proposal promises retrieval metrics (Precision, Recall, MRR, MAP). These metrics need labels saying **which passage answers each question**, so the main question is whether SyllabusQA provides those labels. This plan explains what the data looks like, what each pipeline stage does, how the retriever is trained, and what you measure. The working directory has no code yet, so everything below is new.

---

## 1. What SyllabusQA actually provides (checked in the repo and paper)
- **The 63 syllabi** are in `syllabi/syllabi_redacted/{pdf,text,word}/`. Each syllabus exists as a PDF, a `.txt` and a `.docx`, and `.txt` is the easiest to use.
- **5,078 question-answer pairs** are in `data/dataset_split/{train,val,test}.csv`, with `.json` versions too.
  - The split is by syllabus: train has 3,018 pairs from 39 syllabi, validation has 957 from 11, and test has 1,103 from 13. No syllabus appears in two splits, which is good because the test syllabi are truly unseen.
  - The columns are `id, syllabus_name, question_type, question, answer, answer_span_1..5, reasoning_step_1..5`.
- **There are 7 question types, about 14% each:**
  - yes/no
  - single factual
  - multi factual
  - single reasoning
  - multi reasoning
  - summarization
  - no answer (adversarial)
- **Evidence:** the `answer_span_*` columns hold the syllabus text that supports the answer. Yes/no, single factual, multi factual and summarization questions have spans. Reasoning questions have only reasoning steps, and no-answer questions have nothing.
- **Their RAG baseline:**
  - Chunks of 1,000 characters with 200 characters of overlap.
  - BM25 retrieval of the top 5 chunks.
  - No dense retriever; the paper leaves that as future work. This gives your fine-tuned retriever a clear contribution.
- **Repo code you can reuse:** `code/retrievalauggen/chunk_syllabi.py`, `get_retrieved_text.py` and `code/metric/eval_results.py`. Fact-QA in `eval_results.py` needs an OpenAI key; ROUGE and BERTScore do not.

**Is it enough?** Yes for training and evaluating the retriever, with one gap. The dataset has spans but **no chunk IDs**, so you must build relevance labels yourself (step 3 below).
- Some spans are copied word for word from the syllabus, for example "Service as Co-Moderator, for two session segments (10%)".
- Others are annotator paraphrases, for example "Under Oral presentation format, requirements for the presenter include…".
- So the matching has to be fuzzy.
- Questions without spans (the reasoning and no-answer types) are left out of the retrieval metrics. No-answer questions are kept to test whether the generator declines to answer.

Your question "What is this course about?" is a **summarization-style** question. It needs the course description or objectives section to be retrieved. Add several questions like it to your own dataset (step 2).

---

## 2. Data you need
| Data | Source | Purpose |
|---|---|---|
| Syllabi corpus (63 documents) | SyllabusQA | Chunk and index these |
| Question → relevant chunk labels | Built from SyllabusQA spans (silver labels) | Train, validation and test for the retriever |
| Your own course documents: AUPP syllabi, handbooks, lecture notes from your previous courses, about 5–15 docs | Your team | Real-world, out-of-domain **test set** |
| About 100–200 hand-written QA pairs on your own docs, each tagged with the chunk ID that holds the answer plus a question type (factual, summary such as "what is this course about", policy, deadline, no-answer) | Manual annotation, with each member writing about 40 | Gold test labels; optionally a few for fine-tuning |

**Annotation tip:** chunk your documents *first*, then write questions while looking at the chunk list, so that every label is a `chunk_id`. If an answer falls in more than one chunk, list all of those chunks as relevant.

---

## 3. Pipeline (the steps in order)
1. **Ingest:** read the `.txt` files, or use `pypdf`/`python-docx` for your own files. Clean up whitespace and hyphenation.
2. **Chunk:** split by section headings when possible, otherwise into windows of about 1,000 characters with 200 characters of overlap. Store `chunk_id, doc_id, text, section_title` (the section title is used later for citations).
3. **Build relevance labels:** for each QA row and each `answer_span_k`:
   - First, fuzzy-match the span against the chunks of that same syllabus (`rapidfuzz.partial_ratio` ≥ about 80).
   - If nothing passes, fall back to the chunk with the highest combined BM25 and embedding similarity to the span.
   - Every chunk that matches becomes a positive.
   - Check about 50 matches by hand and report how accurate the labels are.
   - Output: `qrels` (question_id → set of relevant chunk_ids).
4. **Retrievers to compare:**
   - Baseline A is **TF-IDF**, with lowercasing, stopword removal and lemmatization as in your proposal.
   - Baseline B is **BM25**, which reproduces the paper.
   - Baseline C is an **off-the-shelf dense embedder**, used zero-shot (for example `all-MiniLM-L6-v2` or `BAAI/bge-small-en-v1.5`).
   - Model D is **C fine-tuned** on the SyllabusQA train split. This is the model you train.
   - Optional E: hybrid BM25 + dense via reciprocal-rank fusion, and/or a cross-encoder reranker.
   - In every case, search only within the chunks of the selected course, as a real app would. Optionally also report search across the whole corpus.
5. **Generator (no training):**
   - Use a small instruct LLM running locally through Ollama or `transformers`, for example a Qwen or Llama 3B-class instruct model or Phi-mini.
   - Prompt: system rules ("answer only from the context, cite [chunk_id], and say 'not found in the course materials' if absent"), then the top-k chunks labelled with their IDs, then the question.
   - Citations are produced by mapping each `[chunk_id]` back to its document name and section title.
6. **App:** a simple Streamlit or Gradio interface where users upload a document, ask a question, and see the answer with the cited source passages.

---

## 4. How the retriever is trained (model D)
- **Training data:** pairs of (question, positive chunk) taken from the train-split qrels, about 2,000 or more pairs after the reasoning and no-answer questions are removed.
- **Hard negatives:** high-ranking BM25 chunks from the *same syllabus* that are not positives. These teach the model to tell apart sections that look alike, such as "late policy" versus "attendance policy".
- **Loss:** `sentence-transformers` `MultipleNegativesRankingLoss`, a contrastive loss where the other chunks in the batch act as extra negatives.
- **Settings:** batch size 32, 1–3 epochs, learning rate 2e-5, with about 10% warmup.
- **Hardware:** this fits in minutes on a free Colab or Kaggle T4 GPU, and a CPU also works for MiniLM.
- **Model selection:** pick the checkpoint with the best validation-split MRR@10, and use the test split only once at the end.

---

## 5. What to evaluate
**A. Retrieval (main focus, matching your proposal).** Measure these on the SyllabusQA test split and on your own gold set:
- Recall@1, @3, @5, @10: whether the right chunk is in the top k. This is the most important metric for RAG.
- Precision@k
- MRR@10
- MAP
- nDCG@10

Also break the results down **by question type**. Tools: `ranx` or `pytrec_eval`.

**B. End-to-end answers (secondary).**
- ROUGE-L and BERTScore against the reference answers, using the repo's `eval_results.py` without Fact-QA, or the `evaluate` library.
- **No-answer accuracy:** whether the model abstains on adversarial questions.
- **Citation accuracy:** whether the cited chunk is one of the relevant chunks.
- A small **human evaluation** of about 50 answers, rating correctness, faithfulness to the context and clarity on a 1–5 scale.
- Optional: RAGAS-style faithfulness, using a local LLM as the judge.

**Experiment table to report:** {TF-IDF, BM25, Dense zero-shot, Dense fine-tuned, Hybrid} × {SyllabusQA test, your own docs}. Then compare answer quality using the best retriever against BM25, with the generator held fixed.

---

## 6. Suggested project layout (implemented after approval)
```
data/raw/syllabusqa/        # cloned repo (git clone https://github.com/umass-ml4ed/SyllabusQA)
data/raw/own_docs/          # your course PDFs/docx
data/processed/chunks.jsonl, qrels_{train,val,test}.json, own_qa.csv
src/ingest.py  src/chunk.py  src/build_qrels.py
src/retrievers/{tfidf,bm25,dense}.py
src/train_retriever.py      # sentence-transformers fine-tuning
src/eval_retrieval.py       # Recall@k, MRR, MAP, nDCG per question type
src/generate.py             # prompt + local LLM + citations
src/eval_generation.py
app.py                      # Streamlit demo
```
Dependencies: `pandas rapidfuzz scikit-learn nltk rank_bm25 sentence-transformers ranx pypdf python-docx ollama/transformers rouge-score bert-score streamlit`.

## Verification
- Hand-check about 50 silver labels, aiming for more than 85% correct. Make sure every split has qrels.
- Make sure the BM25 Recall@5 you get is roughly consistent with the paper's BM25 setup.
- Make sure the fine-tuned model beats the zero-shot dense model on validation MRR before it is run on test.
- Smoke-test the app: ask "What is this course about?" on one of your own syllabi. The answer should cite the course description chunk.
