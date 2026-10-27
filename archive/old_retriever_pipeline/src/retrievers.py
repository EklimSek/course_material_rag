"""Retrievers that rank the chunks of one course document for a question.

All retrievers share one interface:
    r = Retriever(chunks)                  # chunks = list of dicts from data/processed/chunks.jsonl
    r.search(question, doc_id, k)  ->  [(chunk_id, score), ...] best first, within that document
"""
from collections import defaultdict

import numpy as np
from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from text_utils import TOKEN_RE, bm25_tokenize


class _PerDocument:
    def __init__(self, chunks):
        self.chunks = chunks
        self.rows_by_doc = defaultdict(list)  # doc_id -> row indices into self.chunks
        for i, c in enumerate(chunks):
            self.rows_by_doc[c["doc_id"]].append(i)

    def _rank(self, rows, scores, k):
        order = np.argsort(-np.asarray(scores))[:k]
        return [(self.chunks[rows[i]]["chunk_id"], float(scores[i])) for i in order]


class TfidfRetriever(_PerDocument):
    """Classic pipeline from the proposal: case folding, stopword removal, stemming, TF-IDF, cosine."""
    name = "tfidf"

    def __init__(self, chunks):
        super().__init__(chunks)
        stemmer = PorterStemmer()
        cache = {}

        def analyzer(text):
            tokens = [t for t in TOKEN_RE.findall(text.lower()) if t not in ENGLISH_STOP_WORDS]
            stems = [cache.setdefault(t, stemmer.stem(t)) for t in tokens]
            return stems + [f"{a} {b}" for a, b in zip(stems, stems[1:])]  # unigrams + bigrams

        self.vectorizer = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])  # rows are L2-normalised

    def search(self, question, doc_id, k=10):
        rows = self.rows_by_doc[doc_id]
        scores = (self.matrix[rows] @ self.vectorizer.transform([question]).T).toarray().ravel()
        return self._rank(rows, scores, k)


class BM25Retriever(_PerDocument):
    """Okapi BM25 (k1=1.5, b=0.75), one index per syllabus - the SyllabusQA paper's RAG baseline."""
    name = "bm25"

    def __init__(self, chunks):
        super().__init__(chunks)
        self.index = {d: BM25Okapi([bm25_tokenize(chunks[i]["text"]) for i in rows])
                      for d, rows in self.rows_by_doc.items()}

    def search(self, question, doc_id, k=10):
        scores = self.index[doc_id].get_scores(bm25_tokenize(question))
        return self._rank(self.rows_by_doc[doc_id], scores, k)


class DenseRetriever(_PerDocument):
    """Bi-encoder: embed question and chunks separately, rank by cosine similarity.
    Works with an off-the-shelf model name or a fine-tuned checkpoint folder."""
    name = "dense"

    def __init__(self, chunks, model_name_or_path="BAAI/bge-small-en-v1.5", query_prefix=None):
        super().__init__(chunks)
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name_or_path)
        # BGE models were trained with this instruction in front of queries
        if query_prefix is None:
            query_prefix = "Represent this sentence for searching relevant passages: " if "bge" in str(
                model_name_or_path).lower() else ""
        self.query_prefix = query_prefix
        self.embeddings = self.model.encode([c["text"] for c in chunks], batch_size=64,
                                            normalize_embeddings=True, show_progress_bar=False)

    def search(self, question, doc_id, k=10):
        rows = self.rows_by_doc[doc_id]
        q = self.model.encode([self.query_prefix + question], normalize_embeddings=True)[0]
        return self._rank(rows, self.embeddings[rows] @ q, k)


class HybridRetriever(_PerDocument):
    """Reciprocal-rank fusion of a lexical and a dense retriever: score = sum 1 / (60 + rank)."""
    name = "hybrid"

    def __init__(self, chunks, retrievers, depth=50):
        super().__init__(chunks)
        self.retrievers, self.depth = retrievers, depth

    def search(self, question, doc_id, k=10):
        fused = defaultdict(float)
        for r in self.retrievers:
            for rank, (chunk_id, _) in enumerate(r.search(question, doc_id, self.depth)):
                fused[chunk_id] += 1.0 / (60 + rank + 1)
        return sorted(fused.items(), key=lambda x: -x[1])[:k]
