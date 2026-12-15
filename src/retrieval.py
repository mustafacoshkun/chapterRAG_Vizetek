"""BM25, Türkçe belirteçleme, kırpma, karşılıklı sıra birleştirme (RRF) ve geri getirme ölçütleri."""

import math
import re
from collections import Counter, defaultdict

import numpy as np

TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)
APOSTROPHES = ("'", "’")


def turkish_lower(text):
    return text.replace("I", "ı").replace("İ", "i").lower()


def strip_apostrophe(token):
    for mark in APOSTROPHES:
        position = token.find(mark)
        if position > 0:
            return token[:position]
    return token


def surface_tokens(text):
    words = [strip_apostrophe(w) for w in turkish_lower(text).split()]
    return [t for w in words for t in TOKEN_PATTERN.findall(w)]


def truncated_tokens(text, length=5):
    return [t[:length] for t in surface_tokens(text)]


def lemma_tokens(lemma_line):
    words = [strip_apostrophe(w) for w in turkish_lower(lemma_line).split()]
    return [t for w in words for t in TOKEN_PATTERN.findall(w.replace("_", " ")) if t]


class BM25:
    def __init__(self, documents, k1=0.9, b=0.4):
        self.k1 = k1
        self.b = b
        self.doc_count = len(documents)
        self.lengths = np.array([len(d) for d in documents], dtype=np.float32)
        self.avg_length = float(self.lengths.mean())
        self.postings = defaultdict(list)
        for index, doc in enumerate(documents):
            for term, freq in Counter(doc).items():
                self.postings[term].append((index, freq))
        self.idf = {t: math.log(1 + (self.doc_count - len(p) + 0.5) / (len(p) + 0.5)) for t, p in self.postings.items()}
        self.norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avg_length)

    def scores(self, query):
        result = np.zeros(self.doc_count, dtype=np.float32)
        for term in set(query):
            postings = self.postings.get(term)
            if not postings:
                continue
            idx = np.fromiter((p[0] for p in postings), dtype=np.int64)
            tf = np.fromiter((p[1] for p in postings), dtype=np.float32)
            result[idx] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.norm[idx])
        return result


def top_k(scores, k):
    k = min(k, scores.shape[0])
    candidate = np.argpartition(-scores, k - 1)[:k]
    return candidate[np.argsort(-scores[candidate])]


def reciprocal_rank_fusion(rankings, k=60, depth=100):
    fused = defaultdict(float)
    for ranking in rankings:
        for rank, doc in enumerate(ranking[:depth]):
            fused[int(doc)] += 1.0 / (k + rank + 1)
    return [d for d, _ in sorted(fused.items(), key=lambda x: -x[1])]


def ndcg_at_k(ranking, gold, k=10):
    dcg = sum(1.0 / math.log2(r + 2) for r, d in enumerate(ranking[:k]) if d in gold)
    ideal = sum(1.0 / math.log2(r + 2) for r in range(min(len(gold), k)))
    return dcg / ideal if ideal else 0.0


def recall_at_k(ranking, gold, k):
    return len(set(ranking[:k]) & gold) / len(gold)


def mrr_at_k(ranking, gold, k=10):
    for r, d in enumerate(ranking[:k]):
        if d in gold:
            return 1.0 / (r + 1)
    return 0.0
