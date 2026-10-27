# Notebook 01: Data Exploration and Chunking

**In one sentence:** read the 63 syllabi and the student questions, look at them, and cut every syllabus
into small overlapping pieces called **chunks**.

**Creates:** `notebook_outputs/chunks.jsonl`

---

## Why this step?

The retriever's job is to find "the paragraph that answers the question". So first we need to decide
**what counts as one paragraph**, and that is what chunking does. Before that, we look at the data to
understand what we are working with.

---

## Section by section

### 1. Import Required Libraries
Loads pandas (tables), matplotlib/seaborn (charts) and sets up the folder paths:
- `PROJECT_DIR` is the project folder.
- `SYLLABUSQA_DIR` is where the dataset lives.
- `OUTPUT_DIR` is `notebook_outputs/`, where we save our files.

### 2. Load the Syllabi
Each syllabus is a `.txt` file. We read all 63 into a dictionary: `{syllabus name: its text}`.

**`clean_text` tidies the text:**
| Problem in the raw text | What we do |
|---|---|
| Windows line endings `\r\n` | Turn them into normal `\n` |
| Words cut at line end: `assign-` / `ment` | Join them back: `assignment` |
| Many spaces in a row | Keep one space |
| Many empty lines | Keep at most one |

> You may see strange characters like `Ð` or `Õ` in the text. They are dashes and apostrophes from
> the original files' encoding. They don't hurt the search, so we leave them.

Then we print the start of one syllabus ("1. Syllabus 2023", a course about the US federal budget) and
draw a histogram of syllabus lengths. **Result:** syllabi are between about 4,000 and 59,000 characters,
with a typical one around 12,600 characters (about 5-6 pages).

### 3. Load the Question-Answer Pairs
Each CSV row is one question with:
- `syllabus_name`: which course it is about
- `question_type`: one of 7 types (below)
- `question`, `answer`
- `answer_span_1..5`: the **exact sentences from the syllabus** that support the answer (very important in notebook 02)

**Result:** train has 3,018 questions (39 syllabi), val 957 (11 syllabi), test 1,103 (13 syllabi).

The check cell prints **0 shared syllabi** between every pair of splits. So test questions are about
courses the model has never seen.

**The 7 question types (about equal numbers of each):**
| Type | Example | Needs |
|---|---|---|
| yes/no | "Will office hours be provided?" | One fact |
| single factual | "How much does co-moderator service count?" | One fact |
| multi factual | "What are the types of homework?" | Several facts |
| single reasoning | "I never took Validity Theory, can I take this course?" | Thinking about one fact |
| multi reasoning | "Will there be mental health services?" | Thinking about several facts |
| summarization | "Tell me about the writing workload." | A summary of several parts |
| no answer | "Can I attend online?" (the syllabus doesn't say) | Saying "not found" |

The last cell of this section shows that **only yes/no, single factual, multi factual and summarization
questions have answer spans** (100% of them). Reasoning and no-answer questions have none (0%). This
matters later: we can only grade the retriever on the 4 types with spans.

### 4. Chunking
**Why chunks?** A question is usually answered by one small part of the syllabus. If we search in small
pieces, we can hand the AI only the useful part.

**Our rule:** chunks of **about 1,000 characters** (about one long paragraph, roughly 150-200 words).
This is the same size the SyllabusQA paper used.

**The overlap trick:** each chunk starts about **200 characters before** the previous one ended.

```
Syllabus text:  ...............................................................
Chunk 0:        [==========================]
Chunk 1:                              [==========================]
Chunk 2:                                                    [==========...
                                      ^^^^^^ overlap (~200 chars)
```
Why? If an important sentence sits right on the border, without overlap it would be cut in half and
neither chunk would contain it whole. With overlap, at least one chunk has it complete.

**`chunk_text` step by step:**
1. Take the next 1,000 characters.
2. If that cuts a word, move the end back to the last space or newline.
3. Save the chunk.
4. Start the next chunk 200 characters before this end, at the start of a word.
5. Repeat until the end of the text.

The example output shows the end of chunk 0 and the start of chunk 1. You can see the same sentence
in both; that is the overlap.

**Section titles (`guess_section`):** for citations it's nice to say *"from the section Grading Policy"*.
The text has no formatting, so we **guess** headings: a short line (3-60 characters) that starts with a
capital letter or number and has no `.`, `!` or `?`. The last heading seen is the chunk's section title.
It's only a guess, so sometimes it picks something odd (like "Note that the schedule"). That's okay;
it's only used for display.

**`build_chunks`** gives each chunk an ID like `1. Syllabus 2023::004`, meaning chunk number 4 of that
syllabus.

**Result:** **1,366 chunks**, on average **21.7 per syllabus**. The two histograms show chunk lengths
(mostly just under 1,000) and chunks per syllabus.

### 5. Save the Chunks
Writes every chunk as one line of JSON in `chunks.jsonl`. JSON lines is just "one record per line",
easy to read back later.

---

## Questions your teacher might ask
- **Why 1,000 characters?** Same as the SyllabusQA paper, so our numbers are comparable. Smaller chunks
  are more precise but may split an answer; bigger chunks give the AI more noise to read.
- **Why overlap?** So answers on a chunk border are not lost.
- **Why search only inside one syllabus?** The student always asks about a specific course.
