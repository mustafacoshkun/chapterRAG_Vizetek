"""RAGTurk formal_5k JSON dosyalarından parça, sorgu ve lemma girdisi dosyalarını üretir."""

import json
import sys
from pathlib import Path

source_dir = Path(sys.argv[1])
work_dir = Path(sys.argv[2])
work_dir.mkdir(parents=True, exist_ok=True)

corpus = []
queries = []
for path in sorted(source_dir.glob("*.json")):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        continue
    doc_id = record["article"]["id"]
    for chunk in record.get("chunks", []):
        corpus.append({"id": f"{doc_id}::{chunk['id']}", "text": chunk["content"].replace("\t", " ").replace("\n", " ")})
    for index, item in enumerate(record.get("questions", {}).get("items", [])):
        gold = [f"{doc_id}::{c}" for c in item.get("related_chunk_ids", [])]
        if not gold:
            continue
        queries.append({"id": f"{doc_id}::q{index}", "text": item["question"].replace("\t", " ").replace("\n", " "), "category": item.get("category", ""), "gold": gold})

with open(work_dir / "corpus.jsonl", "w", encoding="utf-8") as f:
    for row in corpus:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
with open(work_dir / "queries.jsonl", "w", encoding="utf-8") as f:
    for row in queries:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
with open(work_dir / "lemma_input.tsv", "w", encoding="utf-8") as f:
    for row in corpus:
        f.write(f"D{row['id']}\t{row['text']}\n")
    for row in queries:
        f.write(f"Q{row['id']}\t{row['text']}\n")
print(len(corpus), "chunks", len(queries), "queries")
