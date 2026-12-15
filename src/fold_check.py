"""Türkçe karakter katlamanın BM25 üzerindeki etkisini özgün ve ASCII sorgularla ölçer."""

import json
import sys
from pathlib import Path

import numpy as np

from retrieval import BM25, ndcg_at_k, surface_tokens, top_k

ASCII_MAP = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u", "â": "a", "î": "i", "û": "u"})

original_dir = Path(sys.argv[1])
ascii_dir = Path(sys.argv[2])
out_path = Path(sys.argv[3])


def folded_tokens(text, length=None):
    tokens = [t.translate(ASCII_MAP) for t in surface_tokens(text)]
    return [t[:length] for t in tokens] if length else tokens


def plain_tokens(text, length=None):
    tokens = surface_tokens(text)
    return [t[:length] for t in tokens] if length else tokens


corpus = [json.loads(l) for l in open(original_dir / "corpus.jsonl", encoding="utf-8")]
doc_index = {d["id"]: i for i, d in enumerate(corpus)}
query_sets = {}
for label, folder in [("original", original_dir), ("ascii", ascii_dir)]:
    rows = [json.loads(l) for l in open(folder / "queries.jsonl", encoding="utf-8")]
    gold = [set(doc_index[g] for g in q["gold"] if g in doc_index) for q in rows]
    query_sets[label] = [(q["text"], g) for q, g in zip(rows, gold) if g]

result = {"n_queries": len(query_sets["original"]), "ndcg10": {}}
for index_name, fn in [("plain", plain_tokens), ("folded", folded_tokens)]:
    for length in [None, 5]:
        name = f"{index_name}_{'trunc5' if length else 'surface'}"
        index = BM25([fn(d["text"], length) for d in corpus])
        for label, rows in query_sets.items():
            scores = [ndcg_at_k(top_k(index.scores(fn(text, length)), 10).tolist(), gold, 10) for text, gold in rows]
            result["ndcg10"][f"{name} | {label} queries"] = round(float(np.mean(scores)), 4)
            print(name, label, result["ndcg10"][f"{name} | {label} queries"], flush=True)

json.dump(result, open(out_path, "w"), ensure_ascii=False, indent=1)
