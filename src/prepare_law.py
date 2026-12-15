"""turkish-law-corpus CSV dosyalarından parça, sorgu ve lemma girdisi dosyalarını üretir."""

import csv
import json
import sys
from pathlib import Path

csv.field_size_limit(10_000_000)
source = Path(sys.argv[1])
work = Path(sys.argv[2])
work.mkdir(parents=True, exist_ok=True)


def clean(text):
    return " ".join(text.replace("\t", " ").split())


corpus = []
keys = set()
with open(source / "corpus" / "corpus.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        key = row["context_key"]
        if key in keys:
            continue
        keys.add(key)
        corpus.append({"id": key, "text": clean(row["retrieval_text"] or row["context"])})

queries = []
missing = 0
with open(source / "benchmark" / "benchmark.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["context_key"] not in keys:
            missing += 1
            continue
        queries.append({"id": row["question_id"], "text": clean(row["soru"]), "category": row["soru_tipi"], "gold": [row["context_key"]]})

with open(work / "corpus.jsonl", "w", encoding="utf-8") as f:
    for row in corpus:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
with open(work / "queries.jsonl", "w", encoding="utf-8") as f:
    for row in queries:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
with open(work / "lemma_input.tsv", "w", encoding="utf-8") as f:
    for row in corpus:
        f.write(f"D{row['id']}\t{row['text']}\n")
    for row in queries:
        f.write(f"Q{row['id']}\t{row['text']}\n")
print(len(corpus), "chunks", len(queries), "queries", missing, "missing gold")
