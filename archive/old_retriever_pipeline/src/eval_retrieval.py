"""Evaluate retrievers on the SyllabusQA labels (or your own gold set).

Examples:
  python src/eval_retrieval.py --split val --retrievers tfidf bm25
  python src/eval_retrieval.py --split test --retrievers bm25 dense finetuned hybrid
  python src/eval_retrieval.py --split own --retrievers bm25 finetuned   # data/processed/own_qa.csv

Metrics (each question has a set of relevant chunks R and a ranked list of retrieved chunks):
  Hit@k       1 if any relevant chunk is in the top k        ("did the LLM get the evidence?")
  Recall@k    |R in top k| / |R|                             (multi-part answers need all chunks)
  Precision@k |R in top k| / k
  MRR@10      1 / rank of the first relevant chunk (0 if not in top 10)
  MAP         mean over relevant chunks of precision at their rank (full ranking of the document)
  nDCG@10     rank-discounted gain, normalised by the best possible ordering
"""
import argparse
import json
import math

import pandas as pd

from chunking import PROCESSED_DIR, ROOT, load_chunks
from retrievers import BM25Retriever, DenseRetriever, HybridRetriever, TfidfRetriever

RESULTS_DIR = ROOT / "results"
BASE_MODEL = "BAAI/bge-small-en-v1.5"
FINETUNED_DIR = ROOT / "models" / "bge-small-syllabusqa"
KS = (1, 3, 5, 10)


def question_metrics(ranked, relevant):
    rel = set(relevant)
    hits = [cid in rel for cid in ranked]
    m = {}
    for k in KS:
        found = sum(hits[:k])
        m[f"Hit@{k}"] = float(found > 0)
        m[f"Recall@{k}"] = found / len(rel)
        m[f"P@{k}"] = found / k
    first = next((i for i, h in enumerate(hits[:10]) if h), None)
    m["MRR@10"] = 0.0 if first is None else 1.0 / (first + 1)
    precisions, found = [], 0
    for i, h in enumerate(hits):
        if h:
            found += 1
            precisions.append(found / (i + 1))
    m["MAP"] = sum(precisions) / len(rel)
    dcg = sum(1.0 / math.log2(i + 2) for i, h in enumerate(hits[:10]) if h)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), 10)))
    m["nDCG@10"] = dcg / idcg
    return m


def load_eval_set(split):
    """Return a DataFrame with id, doc_id, question_type, question, relevant (list of chunk_ids)."""
    if split == "own":
        df = pd.read_csv(PROCESSED_DIR / "own_qa.csv", keep_default_na=False)
        df["relevant"] = df["relevant_chunk_ids"].str.split("|")
        df = df[df["relevant"].map(lambda r: r != [""])]
        return df.rename(columns={"doc_name": "doc_id"})
    qa = pd.read_csv(PROCESSED_DIR / f"qa_{split}.csv", keep_default_na=False)
    qrels = json.load(open(PROCESSED_DIR / f"qrels_{split}.json", encoding="utf-8"))
    qa = qa[qa["id"].isin(qrels)].copy()
    qa["relevant"] = qa["id"].map(qrels)
    return qa.rename(columns={"syllabus_name": "doc_id"})


def make_retriever(name, chunks, cache):
    if name not in cache:
        if name == "tfidf":
            cache[name] = TfidfRetriever(chunks)
        elif name == "bm25":
            cache[name] = BM25Retriever(chunks)
        elif name == "dense":
            cache[name] = DenseRetriever(chunks, BASE_MODEL)
        elif name == "finetuned":
            cache[name] = DenseRetriever(chunks, str(FINETUNED_DIR))
        elif name == "hybrid":  # BM25 + fine-tuned dense
            cache[name] = HybridRetriever(chunks, [make_retriever("bm25", chunks, cache),
                                                   make_retriever("finetuned", chunks, cache)])
        else:
            raise ValueError(f"unknown retriever {name}")
    return cache[name]


def evaluate(retriever, eval_df):
    rows = []
    for q in eval_df.itertuples(index=False):
        ranked = [cid for cid, _ in retriever.search(q.question, q.doc_id, k=1000)]
        rows.append({"id": q.id, "question_type": q.question_type,
                     **question_metrics(ranked, q.relevant)})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=["train", "val", "test", "own"])
    parser.add_argument("--retrievers", nargs="+", default=["tfidf", "bm25"])
    args = parser.parse_args()

    chunks = load_chunks()
    eval_df = load_eval_set(args.split)
    print(f"{args.split}: {len(eval_df)} labelled questions\n")
    RESULTS_DIR.mkdir(exist_ok=True)
    cols = ["Hit@1", "Hit@5", "Recall@5", "P@5", "MRR@10", "MAP", "nDCG@10"]

    summary, cache = [], {}
    for name in args.retrievers:
        per_q = evaluate(make_retriever(name, chunks, cache), eval_df)
        per_q.to_csv(RESULTS_DIR / f"retrieval_{args.split}_{name}_per_question.csv", index=False)
        overall = per_q.drop(columns=["id", "question_type"]).mean().rename(name)
        summary.append(overall)
        print(f"== {name} ==")
        by_type = per_q.groupby("question_type")[cols].mean()
        by_type.loc["ALL"] = overall[cols]
        print(by_type.round(3).to_string(), "\n")

    table = pd.DataFrame(summary)
    table.to_csv(RESULTS_DIR / f"retrieval_{args.split}_summary.csv")
    print("== summary ==")
    print(table[cols + ["Hit@3", "Hit@10", "Recall@10"]].round(3).to_string())


if __name__ == "__main__":
    main()
