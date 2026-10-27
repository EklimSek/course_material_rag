# Notebook 07: Our Own Course Documents

**In one sentence:** test the whole system on **our own course documents** (e.g. AUPP syllabi), which it
has never seen and which come from a different university and style.

**Creates:** `own_chunks.jsonl` and `own_chunks_for_annotation.csv` in `notebook_outputs/`, the
question file `data/processed/own_qa.csv`, and `results/retrieval_own_all.csv`

---

## Why?

All SyllabusQA syllabi come from US universities. A good system should also work on **different**
documents. Testing on data from another source is called an **out-of-domain** test. It's the most
realistic check of whether our system would help AUPP students.

---

## Step-by-step for the team

**Step 1. Add documents.** Copy PDF, DOCX or TXT files into `data/raw/own_docs/`, for example course
syllabi, assignment sheets or the student handbook. Use simple file names; the name (without `.pdf`)
becomes the course ID.

**Step 2. Run the notebook.** It reads and chunks your files and creates:
- `notebook_outputs/own_chunks_for_annotation.csv`: open it in Excel to see every chunk and its **chunk_id**.
- `data/processed/own_qa.csv`: an empty question file with the right columns.

**Step 3. Write questions** in `own_qa.csv` (about 100-200 in total). One row per question:

| Column | What to write | Example |
|---|---|---|
| `id` | A unique ID | q001 |
| `doc_id` | File name without extension | ITM454_Syllabus |
| `question_type` | factual / summary / policy / deadline / yes/no / no answer | policy |
| `question` | The question, as a student would ask it | What is the late policy? |
| `answer` | The correct answer in your own words | 10% off per day, max 3 days. |
| `relevant_chunk_ids` | chunk_id(s) containing the answer, separated by `\|` | ITM454_Syllabus::004\|ITM454_Syllabus::005 |

Tips:
- Include **"What is this course about?"** style summary questions.
- Include some **no-answer** questions (things the document doesn't say) and leave `relevant_chunk_ids` empty.
- Ask in many different ways, like real students would.
- Don't copy sentences from the document into the question; that makes it too easy for word matching.

**Step 4. Run the notebook again.** Now section 4 evaluates all retrievers on your questions.

> If the folder is still empty, every cell just prints what to do, without errors.

---

## Section by section

### 1. Load the Helpers
The same helper code as notebooks 04-06, plus the paths to `own_docs` and `own_qa.csv`.

### 2. Read and Chunk the Documents
- `read_file`: PDFs are read with **pypdf** (page by page), Word files with **python-docx** (paragraph by
  paragraph), and text files directly.
- Then the **same cleaning and chunking** as notebook 01 (1,000 characters, 200 overlap, section guesses).

> Scanned PDFs (photos of pages) contain no text, so pypdf gets nothing from them. Use PDFs where you can
> select the text.

### 3. Create the Annotation Files
Saves the chunks, the Excel-friendly annotation CSV, and the empty `own_qa.csv` (only if it doesn't exist
yet, so your written questions are never overwritten).

### 4. Evaluate the Retrievers on Our Questions
Runs all 5 retrievers (TF-IDF, BM25, Dense zero-shot, Dense fine-tuned, Hybrid) on your labelled questions,
with the same metrics as notebook 03. Saves `retrieval_own_all.csv`.

**Interesting question for the report:** the fine-tuned model was trained on US syllabi. Does it still
beat TF-IDF on AUPP documents? If yes, the training **generalises**; if not, it may have learned things
specific to SyllabusQA.

### 5. Final Experiment Table
Puts the **SyllabusQA test** results (notebook 05) and the **own documents** results side by side:
Hit@5, MRR@10 and MAP for each retriever. **This is the main table for the final report.**

---

## Bonus: ask questions about your own documents
To get AI answers about your own files, open notebook 06 and, in the "Ask your own question" cell, set
`my_course` to your file name. You first need to add your chunks: after loading `chunks.jsonl` in notebook
06, also load `own_chunks.jsonl` and add them to the list before building the retrievers.
