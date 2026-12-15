"""Sorgu ile altın parçalar arasındaki sözcük örtüşme oranını derlem bazında hesaplar."""

import json
import sys
from pathlib import Path

import numpy as np

from retrieval import truncated_tokens

result = {}
for label, folder in zip(sys.argv[2::2], sys.argv[3::2]):
    folder = Path(folder)
    texts = {}
    for line in open(folder / "corpus.jsonl", encoding="utf-8"):
        row = json.loads(line)
        texts[row["id"]] = row["text"]
    shares = []
    for line in open(folder / "queries.jsonl", encoding="utf-8"):
        row = json.loads(line)
        query = set(truncated_tokens(row["text"]))
        gold = set()
        for key in row["gold"]:
            gold |= set(truncated_tokens(texts.get(key, "")))
        if query:
            shares.append(len(query & gold) / len(query))
    shares = np.array(shares)
    result[label] = {"n": int(shares.size), "mean_share": round(float(shares.mean()), 3), "median_share": round(float(np.median(shares)), 3), "share_ge_0_8": round(float((shares >= 0.8).mean()), 3)}
    print(label, result[label], flush=True)

json.dump(result, open(sys.argv[1], "w"), ensure_ascii=False, indent=1)
