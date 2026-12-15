"""turkish-e5-large için farklı sorgu öneklerinin nDCG@10 üzerindeki etkisini karşılaştırır."""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from retrieval import ndcg_at_k, top_k

work = Path(sys.argv[1])
out_path = Path(sys.argv[2])

MODEL = "ytu-ce-cosmos/turkish-e5-large"
REVISION = "02e2362d503bbdeafcb17143b2165c0743f9fdb1"
TASK = "Given a Turkish search query, retrieve relevant passages written in Turkish that best answer the query"
VARIANTS = {
    "instruct_card": lambda t: f"Instruct: {TASK}\nQuery: {t}",
    "raw": lambda t: t,
    "e5_query_prefix": lambda t: "query: " + t,
}

corpus = [json.loads(l) for l in open(work / "corpus.jsonl", encoding="utf-8")]
queries = [json.loads(l) for l in open(work / "queries.jsonl", encoding="utf-8")]
doc_index = {d["id"]: i for i, d in enumerate(corpus)}
gold_sets = [set(doc_index[g] for g in q["gold"] if g in doc_index) for q in queries]
keep = [i for i, g in enumerate(gold_sets) if g]
queries = [queries[i] for i in keep]
gold_sets = [gold_sets[i] for i in keep]

doc_emb = np.load(work / f"doc_emb_tre5_{REVISION[:8]}_{len(corpus)}.npy")
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = SentenceTransformer(MODEL, revision=REVISION, device=device)

result = {"n_queries": len(queries), "document_format": "raw passage", "variants": {}}
for name, fmt in VARIANTS.items():
    query_emb = model.encode([fmt(q["text"]) for q in queries], batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    sims = query_emb @ doc_emb.T
    scores = [ndcg_at_k(top_k(sims[i], 10).tolist(), gold_sets[i], 10) for i in range(len(queries))]
    result["variants"][name] = round(float(np.mean(scores)), 4)
    print(name, result["variants"][name], flush=True)

json.dump(result, open(out_path, "w"), ensure_ascii=False, indent=1)
