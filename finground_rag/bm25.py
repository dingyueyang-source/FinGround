"""Okapi BM25 over a sparse term matrix.

RAG-cy pickled one rank_bm25.BM25Okapi object per report and tokenized with str.split()
(case-sensitive, punctuation glued to words, "1,577" != "1577"). Here:
  * a financial-text tokenizer (lowercase, number normalisation, 10-K -> 10k, light plural
    stripping, small stop-word list), used identically for documents and queries;
  * the same scoring formula and defaults as rank_bm25.BM25Okapi (k1=1.5, b=0.75,
    epsilon=0.25 floor for negative idf) - tests check score equality with rank_bm25;
  * precomputed BM25 weights in a CSC matrix, so a query is a sparse column sum over all
    chunks (milliseconds) and filtering is a boolean mask;
  * persisted as .npz + JSON vocabulary (no pickle).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse

STOPWORDS = frozenset("""a an and are as at be been by for from has have in into is it its of on or
that the their this to was were which will with what how did does do than then there these those
was were our we you your they them he she his her i me my not no""".split())

_NUM_COMMA = re.compile(r"(?<=\d),(?=\d{3}\b)")
_FORM = re.compile(r"\b(10|8|20|40)\s*-\s*([kqf])\b", re.I)
_TOKEN = re.compile(r"\b(?:10|8|20|40)[kqf]\b|[a-z]+|\d+(?:\.\d+)?")


def tokenize(text: str) -> list[str]:
    """'Form 10-K: $1,577 million (PP&E)' -> ['form', '10k', '1577', 'million', 'pp', 'e']"""
    t = _FORM.sub(lambda m: m.group(1) + m.group(2).lower(), text.lower())
    t = _NUM_COMMA.sub("", t)
    out = []
    for tok in _TOKEN.findall(t):
        if tok in STOPWORDS:
            continue
        if tok.isalpha() and len(tok) > 4:
            if tok.endswith("ies"):
                tok = tok[:-3] + "y"
            elif tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
                tok = tok[:-1]
        out.append(tok)
    return out


class BM25Index:
    def __init__(self, weights: sparse.csc_matrix, vocab: dict[str, int], params: dict):
        self.weights = weights            # n_docs x n_terms, BM25 term weights
        self.vocab = vocab
        self.params = params

    @property
    def n_docs(self) -> int:
        return self.weights.shape[0]

    @classmethod
    def build(cls, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75,
              epsilon: float = 0.25) -> "BM25Index":
        vocab: dict[str, int] = {}
        rows, cols, tfs = [], [], []
        doc_len = np.zeros(len(corpus_tokens), dtype=np.float64)
        for i, toks in enumerate(corpus_tokens):
            doc_len[i] = len(toks)
            for term, tf in Counter(toks).items():
                j = vocab.setdefault(term, len(vocab))
                rows.append(i)
                cols.append(j)
                tfs.append(tf)
        n = len(corpus_tokens)
        avgdl = float(doc_len.mean()) if n else 0.0
        tf_m = sparse.csr_matrix((np.array(tfs, dtype=np.float64), (rows, cols)), shape=(n, len(vocab)))
        df = np.bincount(np.array(cols, dtype=np.int64), minlength=len(vocab)).astype(np.float64)
        idf = np.log(n - df + 0.5) - np.log(df + 0.5)
        eps = epsilon * (idf.sum() / len(idf)) if len(idf) else 0.0
        idf[idf < 0] = eps
        norm = k1 * (1 - b + b * doc_len / avgdl) if avgdl else np.ones(n)
        tf_coo = tf_m.tocoo()
        w = idf[tf_coo.col] * tf_coo.data * (k1 + 1) / (tf_coo.data + norm[tf_coo.row])
        weights = sparse.csc_matrix((w, (tf_coo.row, tf_coo.col)), shape=tf_m.shape)
        return cls(weights, vocab, {"k1": k1, "b": b, "epsilon": epsilon, "avgdl": avgdl, "n_docs": n})

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        counts = Counter(t for t in query_tokens if t in self.vocab)
        if not counts:
            return np.zeros(self.n_docs, dtype=np.float64)
        cols = [self.vocab[t] for t in counts]
        mult = np.array([counts[t] for t in counts], dtype=np.float64)
        return np.asarray(self.weights[:, cols] @ mult).ravel()

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        sparse.save_npz(directory / "bm25_weights.npz", self.weights)
        (directory / "bm25_vocab.json").write_text(json.dumps({"vocab": self.vocab, "params": self.params}),
                                                   encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "BM25Index":
        w = sparse.load_npz(directory / "bm25_weights.npz").tocsc()
        meta = json.loads((directory / "bm25_vocab.json").read_text(encoding="utf-8"))
        return cls(w, meta["vocab"], meta["params"])
