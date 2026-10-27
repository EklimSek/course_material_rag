"""Turn SyllabusQA answer spans into retrieval labels ("qrels"): question_id -> relevant chunk_ids.

SyllabusQA gives the supporting text (answer_span_1..5) but not which chunk holds it, so each span is
fuzzy-matched against the chunks of its own syllabus. Spans are sometimes paraphrased, so if no chunk
passes the threshold we fall back to the best BM25 match and flag it as lower confidence.

Run: python src/build_qrels.py  ->  data/processed/qrels_{train,val,test}.json, qa_{split}.csv,
                                    qrels_audit_sample.csv (hand-check these)
"""
import html
import json
from collections import defaultdict

import pandas as pd
from rank_bm25 import BM25Okapi
from rapidfuzz import fuzz

from chunking import PROCESSED_DIR, load_chunks
from ingest import SYLLABUSQA_DIR
from text_utils import bm25_tokenize

SPLITS = ["train", "val", "test"]
SPAN_COLS = [f"answer_span_{i}" for i in range(1, 6)]
FUZZY_THRESHOLD = 80
MIN_SPAN_CHARS = 15  # very short spans ("Yes", "10%") match too many chunks to be useful
MAX_CHUNKS_PER_SPAN = 3  # a span found in more chunks than this is too generic to be a label


def match_span(span, doc_chunks, bm25):
    """Return ([chunk_ids], method, score) for one answer span."""
    span_l = span.lower()
    scores = [fuzz.partial_ratio(span_l, " ".join(c["text"].lower().split())) for c in doc_chunks]
    best = max(scores)
    if best >= FUZZY_THRESHOLD:
        # every chunk containing the span (overlapping chunks can both contain it)
        matched = [c["chunk_id"] for c, s in zip(doc_chunks, scores) if s >= best - 2]
        if len(matched) > MAX_CHUNKS_PER_SPAN:
            return [], "too_generic", best
        return matched, "fuzzy", best
    bm25_scores = bm25.get_scores(bm25_tokenize(span))
    top = max(range(len(doc_chunks)), key=lambda i: bm25_scores[i])
    return [doc_chunks[top]["chunk_id"]], "bm25_fallback", best


def build_split(split, chunks_by_doc, bm25_by_doc):
    df = pd.read_csv(SYLLABUSQA_DIR / "data" / "dataset_split" / f"{split}.csv", keep_default_na=False)
    qrels, audit = {}, []
    for row in df.itertuples(index=False):
        doc_chunks = chunks_by_doc.get(row.syllabus_name)
        if not doc_chunks:
            continue
        relevant = set()
        for col in SPAN_COLS:
            span = " ".join(html.unescape(getattr(row, col)).split())
            if len(span) < MIN_SPAN_CHARS:
                continue
            chunk_ids, method, score = match_span(span, doc_chunks, bm25_by_doc[row.syllabus_name])
            relevant.update(chunk_ids)
            audit.append({"split": split, "id": row.id, "question_type": row.question_type,
                          "question": row.question, "span": span, "method": method,
                          "fuzzy_score": score, "matched_chunk_ids": "|".join(chunk_ids)})
        if relevant:
            qrels[row.id] = sorted(relevant)
    df[["id", "syllabus_name", "question_type", "question", "answer"]].to_csv(
        PROCESSED_DIR / f"qa_{split}.csv", index=False)
    with open(PROCESSED_DIR / f"qrels_{split}.json", "w", encoding="utf-8") as f:
        json.dump(qrels, f, indent=1)
    return df, qrels, audit


def main():
    chunks = [c for c in load_chunks() if c["source"] == "syllabusqa"]
    chunks_by_doc = defaultdict(list)
    for c in chunks:
        chunks_by_doc[c["doc_id"]].append(c)
    bm25_by_doc = {d: BM25Okapi([bm25_tokenize(c["text"]) for c in cs]) for d, cs in chunks_by_doc.items()}

    all_audit = []
    for split in SPLITS:
        df, qrels, audit = build_split(split, chunks_by_doc, bm25_by_doc)
        all_audit += audit
        methods = pd.Series([a["method"] for a in audit]).value_counts().to_dict()
        print(f"{split}: {len(qrels)}/{len(df)} questions labelled | span matches: {methods}")
        labelled = df[df["id"].isin(qrels)]["question_type"].value_counts().to_dict()
        print(f"  labelled by type: {labelled}")

    audit_df = pd.DataFrame(all_audit)
    audit_df.to_csv(PROCESSED_DIR / "qrels_audit_all.csv", index=False)
    matched = audit_df[audit_df["matched_chunk_ids"] != ""]
    sample = matched.sample(n=min(50, len(matched)), random_state=0)
    chunk_text = {c["chunk_id"]: c["text"] for c in chunks}
    sample = sample.assign(chunk_text=sample["matched_chunk_ids"].map(
        lambda ids: "\n---\n".join(chunk_text[i] for i in ids.split("|"))), correct="")
    sample.to_csv(PROCESSED_DIR / "qrels_audit_sample.csv", index=False)
    print(f"Audit sample (fill the 'correct' column with y/n): {PROCESSED_DIR / 'qrels_audit_sample.csv'}")


if __name__ == "__main__":
    main()
