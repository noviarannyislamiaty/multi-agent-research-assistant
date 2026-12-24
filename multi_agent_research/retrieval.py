"""Pure-Python BM25 retriever over the local corpus."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .corpus import Document
from .text import tokenize


@dataclass(frozen=True)
class Hit:
    doc: Document
    score: float


class BM25Retriever:
    def __init__(self, docs: list[Document], k1: float = 1.5, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        # Title tokens are counted twice: briefs are short and titles are informative.
        self._tfs = [Counter(tokenize(d.title) * 2 + tokenize(d.text)) for d in docs]
        self._lens = [sum(tf.values()) for tf in self._tfs]
        self._avgdl = sum(self._lens) / len(self._lens)
        df: Counter[str] = Counter()
        for tf in self._tfs:
            df.update(tf.keys())
        n = len(docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query: str) -> list[float]:
        q = tokenize(query)
        scores = []
        for tf, dl in zip(self._tfs, self._lens):
            s = 0.0
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
            scores.append(s)
        return scores

    def search(self, query: str, k: int = 3) -> list[Hit]:
        scored = [Hit(d, s) for d, s in zip(self.docs, self.score(query)) if s > 0]
        scored.sort(key=lambda h: (-h.score, h.doc.doc_id))
        return scored[:k]
