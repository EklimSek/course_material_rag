# Start Here: The Big Picture

This folder explains every notebook in `notebooks/` in plain language.
Read this page first, then read each guide **next to** its notebook.

| Guide | Notebook |
|---|---|
| [00_environment_setup.md](00_environment_setup.md) | `00_environment_setup.ipynb` |
| [01_data_and_chunking.md](01_data_and_chunking.md) | `01_data_and_chunking.ipynb` |
| [02_relevance_labels.md](02_relevance_labels.md) | `02_relevance_labels.ipynb` |
| [03_baseline_retrieval.md](03_baseline_retrieval.md) | `03_baseline_retrieval_tfidf_bm25.ipynb` |
| [04_dense_retriever_finetuning.md](04_dense_retriever_finetuning.md) | `04_dense_retriever_finetuning.ipynb` |
| [05_final_test_evaluation.md](05_final_test_evaluation.md) | `05_final_test_evaluation.ipynb` |
| [06_rag_answer_generation.md](06_rag_answer_generation.md) | `06_rag_answer_generation.ipynb` |
| [07_own_documents.md](07_own_documents.md) | `07_own_documents.ipynb` |
| [glossary.md](glossary.md) | All the technical words, explained simply |

---

## What are we building?

A **question-answering assistant for course documents**.

A student **uploads a course document** (for example a syllabus PDF) and asks something like:
- *"What is this course about?"*
- *"What happens if I submit my assignment late?"*

The system answers in a few sentences and shows **where in the document** the answer came from,
like a student citing their sources: *"Late work loses 10% per day [2]."*

### Real use vs. our experiments
| | What happens |
|---|---|
| **Real use (demo app)** | The student uploads a file. The system cleans it, cuts it into chunks, searches **only that document**, and the AI answers with citations. |
| **Experiments (notebooks 01-05)** | We can't ask real students to upload files, so the **63 SyllabusQA syllabi act as 63 "uploaded" documents**. They come with known questions and correct answers, so we can **measure** how good the system is. |

The steps are the same in both cases. In the code, `doc_id` simply means *"the document the student
uploaded"*. Notebook 07 shows the upload path with our own files: put a PDF/DOCX in
`data/raw/own_docs/` and it's processed exactly like a syllabus.

## How does it work? Think of a library

Imagine you ask a librarian a question about a 20-page syllabus.

1. **The librarian does not read the whole syllabus to you.** They flip through it and pull out the
   **2-5 most useful paragraphs**. This is the **retriever**.
2. **Then a writer reads only those paragraphs** and writes you a short answer, saying which
   paragraph each fact came from. This is the **generator** (a small AI language model).

This two-step idea is called **RAG: Retrieval-Augmented Generation**.
"Retrieval" = finding the paragraphs. "Augmented Generation" = writing an answer helped by them.

```
 Student question ──►  RETRIEVER  ──► top 5 paragraphs ──►  GENERATOR (LLM) ──► answer + [1] [2] citations
                      (we TRAIN this)                       (we do NOT train this)
```

### Why not just give the whole syllabus to the AI?
- A small AI model can only read a limited amount of text at once.
- When you give it less (but the right) text, it makes fewer mistakes and invents fewer things.
- The citations let the student check the answer themselves.

## What did we promise in the proposal?

1. **Only the retriever is trained.** We compare old-school word-matching methods (TF-IDF, BM25)
   against a neural network (a "transformer") that we fine-tune.
2. **The generator is a ready-made small AI model** (Qwen 2.5, 1.5 billion parameters). We don't train it.
3. **We mainly evaluate the retriever** with Precision, Recall, MRR and MAP (explained in guide 03).

## The data: SyllabusQA

A public research dataset (Fernandez et al., 2024):
- **63 real university syllabi** (as text files).
- **About 5,000 questions** written by people pretending to be students, with the correct answers.
- Already split into **train** (to learn from), **val** (to make decisions with) and **test** (the final exam).

## The journey through the notebooks

| Step | Notebook | In one sentence |
|---|---|---|
| 0 | Environment setup | Install the tools and check the graphics card (GPU) works. |
| 1 | Data and chunking | Read the syllabi and cut them into small paragraphs ("chunks"). |
| 2 | Relevance labels | Work out which chunk contains the answer to each question (our "answer key"). |
| 3 | Baseline retrieval | Build two classic word-matching search methods and score them. |
| 4 | Dense retriever + fine-tuning | Use a neural network that understands meaning, and **train** it on our data. |
| 5 | Final test evaluation | Give all search methods the "final exam" (test set) once. |
| 6 | RAG answer generation | Connect the best search method to the AI writer and get real answers. |
| 7 | Own documents | Try the whole thing on our own AUPP course documents. |

Each notebook **saves files** that the next one **loads**, so always run them in order. Everything they
create goes into the folder `notebook_outputs/`.

## The golden rule: train / val / test

Think of a student preparing for an exam:

| Split | School analogy | What we use it for |
|---|---|---|
| **train** | Homework with answers | The model learns from it (notebook 04). |
| **val** (validation) | Practice exam | We compare methods and choose settings. |
| **test** | The real final exam | Used **once at the very end** (notebook 05). |

If you peek at the final exam while studying, your grade no longer shows what you really know.
In the same way, **we never make any choice using the test set**, or the test score would look better
than the system really is.

Also, **no syllabus appears in two splits**. So the test asks about courses the model has never seen,
which is exactly the real situation: a new student with a new course.

## How to run (quick version)

1. Open the project folder in VS Code.
2. Open a notebook and select the kernel **Python (course-rag)** (top-right button).
3. Click **Run All**. Go in order: 00, 01, 02, ... 07.

More detail is in [00_environment_setup.md](00_environment_setup.md).
