"""Bütün geri getirme sistemlerini koşar, ölçütleri hesaplar, eşleştirilmiş rastgeleleştirme testi ve Holm düzeltmesi uygular."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from retrieval import BM25, lemma_tokens, mrr_at_k, ndcg_at_k, recall_at_k, reciprocal_rank_fusion, surface_tokens, top_k, truncated_tokens

work = Path(sys.argv[1])
results_dir = Path(sys.argv[2])
dense_names = sys.argv[3].split(",") if len(sys.argv) > 3 else ["e5"]
results_dir.mkdir(parents=True, exist_ok=True)

TURKISH_TASK = "Given a Turkish search query, retrieve relevant passages written in Turkish that best answer the query"
DENSE_MODELS = {
    "e5": {
        "model": "intfloat/multilingual-e5-large",
        "revision": "0dc5580a448e4284468b8909bae50fa925907bc5",
        "query": lambda t: "query: " + t,
        "passage": lambda t: "passage: " + t,
    },
    "tre5": {
        "model": "ytu-ce-cosmos/turkish-e5-large",
        "revision": "02e2362d503bbdeafcb17143b2165c0743f9fdb1",
        "query": lambda t: f"Instruct: {TURKISH_TASK}\nQuery: {t}",
        "passage": lambda t: t,
    },
}

corpus = [json.loads(l) for l in open(work / "corpus.jsonl", encoding="utf-8")]
queries = [json.loads(l) for l in open(work / "queries.jsonl", encoding="utf-8")]
lemmas = {}
for line in open(work / "lemma_output.tsv", encoding="utf-8"):
    key, _, value = line.rstrip("\n").partition("\t")
    lemmas[key] = value

doc_index = {d["id"]: i for i, d in enumerate(corpus)}
gold_sets = [set(doc_index[g] for g in q["gold"] if g in doc_index) for q in queries]
keep = [i for i, g in enumerate(gold_sets) if g]
queries = [queries[i] for i in keep]
gold_sets = [gold_sets[i] for i in keep]

DEPTH = 100
SPARSE = ["bm25_surface", "bm25_trunc5", "bm25_zemberek"]
rankings = {}
timing = {}

analyzers = {
    "bm25_surface": (lambda d: surface_tokens(d["text"]), lambda q: surface_tokens(q["text"])),
    "bm25_trunc5": (lambda d: truncated_tokens(d["text"]), lambda q: truncated_tokens(q["text"])),
    "bm25_zemberek": (lambda d: lemma_tokens(lemmas["D" + d["id"]]), lambda q: lemma_tokens(lemmas["Q" + q["id"]])),
}
for name, (doc_fn, query_fn) in analyzers.items():
    start = time.time()
    index = BM25([doc_fn(d) for d in corpus])
    rankings[name] = [top_k(index.scores(query_fn(q)), DEPTH).tolist() for q in queries]
    timing[name] = round(time.time() - start, 1)
    timing[name + "_vocab"] = len(index.postings)
    print(name, "vocab", len(index.postings), "sec", timing[name], flush=True)

from sentence_transformers import SentenceTransformer
import torch

device = "mps" if torch.backends.mps.is_available() else "cpu"
for short in dense_names:
    spec = DENSE_MODELS[short]
    cache = work / f"doc_emb_{short}_{spec['revision'][:8]}_{len(corpus)}.npy"
    model = SentenceTransformer(spec["model"], revision=spec["revision"], device=device)
    start = time.time()
    if cache.exists():
        doc_emb = np.load(cache)
    else:
        doc_emb = model.encode([spec["passage"](d["text"]) for d in corpus], batch_size=32, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
        np.save(cache, doc_emb)
    query_emb = model.encode([spec["query"](q["text"]) for q in queries], batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    timing["dense_" + short] = round(time.time() - start, 1)
    sims = query_emb @ doc_emb.T
    rankings["dense_" + short] = [top_k(sims[i], DEPTH).tolist() for i in range(len(queries))]
    print("dense", short, "sec", timing["dense_" + short], flush=True)
    for sparse in SPARSE:
        rankings[f"hybrid_{short}_{sparse.split('_')[1]}"] = [reciprocal_rank_fusion([rankings["dense_" + short][i], rankings[sparse][i]]) for i in range(len(queries))]
    del model, doc_emb, query_emb, sims
    if device == "mps":
        torch.mps.empty_cache()

per_query = {}
for name, ranks in rankings.items():
    per_query[name] = {
        "ndcg10": [ndcg_at_k(r, g, 10) for r, g in zip(ranks, gold_sets)],
        "recall10": [recall_at_k(r, g, 10) for r, g in zip(ranks, gold_sets)],
        "recall50": [recall_at_k(r, g, 50) for r, g in zip(ranks, gold_sets)],
        "mrr10": [mrr_at_k(r, g, 10) for r, g in zip(ranks, gold_sets)],
    }

rng = np.random.default_rng(13)


def paired_test(a, b, rounds=10000):
    diff = np.array(a) - np.array(b)
    observed = diff.mean()
    signs = rng.choice([-1, 1], size=(rounds, diff.shape[0]))
    null = (signs * diff).mean(axis=1)
    p = (np.abs(null) >= abs(observed)).mean()
    boot = rng.choice(diff, size=(2000, diff.shape[0]), replace=True).mean(axis=1)
    return float(observed), float(p), [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def holm(pvalues):
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


summary = {"n_queries": len(queries), "n_chunks": len(corpus), "n_documents": len({d["id"].split("::")[0] for d in corpus}), "dense_models": {s: DENSE_MODELS[s]["model"] + "@" + DENSE_MODELS[s]["revision"] for s in dense_names}, "timing": timing, "systems": {}, "by_category": {}, "comparisons": {}, "category_comparisons": {}}
for name, metrics in per_query.items():
    summary["systems"][name] = {m: round(float(np.mean(v)), 4) for m, v in metrics.items()}
categories = sorted(set(q["category"] for q in queries))
for cat in categories:
    idx = [i for i, q in enumerate(queries) if q["category"] == cat]
    summary["by_category"][cat] = {"n": len(idx), **{name: round(float(np.mean([per_query[name]["ndcg10"][i] for i in idx])), 4) for name in per_query}}

pairs = [("bm25_zemberek", "bm25_surface"), ("bm25_trunc5", "bm25_surface"), ("bm25_zemberek", "bm25_trunc5")]
for short in dense_names:
    pairs += [("dense_" + short, "bm25_zemberek"), (f"hybrid_{short}_zemberek", "dense_" + short), (f"hybrid_{short}_zemberek", f"hybrid_{short}_surface"), (f"hybrid_{short}_trunc5", f"hybrid_{short}_surface")]
if "e5" in dense_names and "tre5" in dense_names:
    pairs += [("dense_tre5", "dense_e5"), ("hybrid_tre5_zemberek", "hybrid_e5_zemberek")]
raw = []
for a, b in pairs:
    diff, p, ci = paired_test(per_query[a]["ndcg10"], per_query[b]["ndcg10"])
    raw.append((f"{a} - {b}", diff, p, ci))
for (label, diff, p, ci), p_holm in zip(raw, holm([r[2] for r in raw])):
    summary["comparisons"][label] = {"delta_ndcg10": round(diff, 4), "p_randomization": round(p, 4), "p_holm": round(p_holm, 4), "ci95": [round(x, 4) for x in ci]}

category_raw = []
for cat in categories:
    idx = [i for i, q in enumerate(queries) if q["category"] == cat]
    for short in dense_names:
        a, b = f"hybrid_{short}_zemberek", "dense_" + short
        diff, p, ci = paired_test([per_query[a]["ndcg10"][i] for i in idx], [per_query[b]["ndcg10"][i] for i in idx])
        category_raw.append((f"{cat}: {a} - {b}", diff, p, ci))
for (label, diff, p, ci), p_holm in zip(category_raw, holm([r[2] for r in category_raw])):
    summary["category_comparisons"][label] = {"delta_ndcg10": round(diff, 4), "p_randomization": round(p, 4), "p_holm": round(p_holm, 4), "ci95": [round(x, 4) for x in ci]}

json.dump(summary, open(results_dir / "pilot_summary.json", "w"), ensure_ascii=False, indent=1)
np.savez_compressed(results_dir / "per_query_ndcg10.npz", ids=np.array([q["id"] for q in queries]), categories=np.array([q["category"] for q in queries]), **{name: np.array(m["ndcg10"], dtype=np.float32) for name, m in per_query.items()})
print(json.dumps(summary, ensure_ascii=False, indent=1))
