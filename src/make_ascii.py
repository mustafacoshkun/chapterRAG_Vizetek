"""Sorgulardaki Türkçe karakterleri ASCII karşılıklarına çevirerek ASCII sorgu kümesini üretir."""

import json
import shutil
import sys
from pathlib import Path

source = Path(sys.argv[1])
target = Path(sys.argv[2])
target.mkdir(parents=True, exist_ok=True)

ASCII_MAP = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u", "Ç": "C", "Ğ": "G", "İ": "I", "Ö": "O", "Ş": "S", "Ü": "U", "â": "a", "î": "i", "û": "u", "Â": "A", "Î": "I", "Û": "U"})

shutil.copy(source / "corpus.jsonl", target / "corpus.jsonl")
changed = 0
queries = []
for line in open(source / "queries.jsonl", encoding="utf-8"):
    row = json.loads(line)
    folded = row["text"].translate(ASCII_MAP)
    changed += folded != row["text"]
    row["original_text"] = row["text"]
    row["text"] = folded
    queries.append(row)
with open(target / "queries.jsonl", "w", encoding="utf-8") as f:
    for row in queries:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
with open(target / "lemma_input.tsv", "w", encoding="utf-8") as f:
    for row in queries:
        f.write(f"Q{row['id']}\t{row['text']}\n")
with open(target / "doc_lemmas.tsv", "w", encoding="utf-8") as out:
    for line in open(source / "lemma_output.tsv", encoding="utf-8"):
        if line.startswith("D"):
            out.write(line)
print(len(queries), "queries", changed, "changed")
