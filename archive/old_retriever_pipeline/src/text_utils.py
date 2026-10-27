"""Text preprocessing shared by the lexical retrievers."""
import re

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def bm25_tokenize(text):
    """Light tokenization for BM25 (lowercase + word tokens), as in the SyllabusQA baseline."""
    return TOKEN_RE.findall(text.lower())
