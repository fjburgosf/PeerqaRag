"""Etapa de recuperación del estudio de ablación (RQ1).

Uso:
    python scripts/10_retrieval_ablation.py --source mteb --out results/exploratory/pilot_mteb

Para cada configuración y cada alcance (dentro del artículo y todo el corpus) calcula, por pregunta, el recall
de evidencia con presupuesto fijo de contexto, el recall de los 5 primeros, MRR@10, nDCG@10 y hit@5. Guarda un
CSV por pregunta y un resumen. No usa modelos de lenguaje generativos y es determinista.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_lib as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def select_context(ranked: list[int], chunks: list[L.Chunk], by_pos: dict, neighbors: int, budget: int):
    """Recorre la lista ordenada y arma el contexto hasta el presupuesto de palabras. Con vecinos, cada fragmento
    se entrega junto con sus `neighbors` fragmentos adyacentes del mismo artículo."""
    used, units = set(), []
    words = 0
    for cid in ranked:
        c = chunks[cid]
        group = [cid]
        if neighbors:
            group = [by_pos[(c.paper_id, p)] for p in range(c.pos - neighbors, c.pos + neighbors + 1) if (c.paper_id, p) in by_pos]
        new = [g for g in group if g not in used]
        if not new:
            continue
        w = sum(len(chunks[g].text.split()) for g in new)
        if units and words + w > budget:
            break
        used.update(new)
        units.append(frozenset().union(*(chunks[g].sent_ids for g in new)))
        words += w
    return units, words


def top_units(ranked: list[int], chunks, by_pos, neighbors: int, n: int):
    units, used = [], set()
    for cid in ranked:
        c = chunks[cid]
        group = [cid]
        if neighbors:
            group = [by_pos[(c.paper_id, p)] for p in range(c.pos - neighbors, c.pos + neighbors + 1) if (c.paper_id, p) in by_pos]
        new = [g for g in group if g not in used]
        if not new:
            continue
        used.update(new)
        units.append(frozenset().union(*(chunks[g].sent_ids for g in new)))
        if len(units) == n:
            break
    return units


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["mteb", "official"], required=True)
    ap.add_argument("--config", default=str(ROOT / "configs/retrieval_ablation.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*", help="subconjunto de configuraciones")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "data/interim/emb_cache"

    if args.source == "mteb":
        papers, queries = L.load_mteb(ROOT / "data/raw/mteb_peerqa")
    else:
        papers, queries = L.load_official(ROOT / "data/raw/peerqa/v1.0", "answerable_mapped")
    print(f"artículos={len(papers)} preguntas={len(queries)}", flush=True)

    configs = {k: v for k, v in cfg["configs"].items() if not args.only or k in args.only}
    chunk_sets: dict[str, list[L.Chunk]] = {}
    for name in sorted({c["chunker"] for c in configs.values()}):
        chunk_sets[name] = L.build_chunks(papers, cfg["chunkers"][name])
        w = [len(c.text.split()) for c in chunk_sets[name]]
        print(f"segmentación {name}: {len(w)} fragmentos, mediana {np.median(w):.0f} palabras", flush=True)

    # embeddings de fragmentos y preguntas por (segmentación, modelo)
    embs, qembs = {}, {}
    qtexts = [q.text for q in queries]
    for name, c in configs.items():
        key = (c["chunker"], c["embedder"])
        if key in embs or c["w_dense"] == 0:
            continue
        t0 = time.time()
        em = cfg["embedders"][c["embedder"]]
        embs[key] = L.embed([ch.text for ch in chunk_sets[c["chunker"]]], em["name"], cache, max_seq_length=em["max_seq_length"])
        qembs[c["embedder"]] = L.embed(qtexts, em["name"], cache, is_query=True, max_seq_length=em["max_seq_length"])
        print(f"embeddings {key}: {time.time() - t0:.0f} s", flush=True)

    # BM25 por artículo y global, por segmentación
    from rank_bm25 import BM25Okapi

    bm25_paper, bm25_all = {}, {}
    for name, chunks in chunk_sets.items():
        toks = [L.tokenize(ch.text) for ch in chunks]
        bm25_all[name] = BM25Okapi(toks)
        per = {}
        for pid in papers:
            ids = [ch.cid for ch in chunks if ch.paper_id == pid]
            per[pid] = (ids, BM25Okapi([toks[i] for i in ids]))
        bm25_paper[name] = per

    ce = None
    if any(c["rerank"] for c in configs.values()):
        from sentence_transformers import CrossEncoder

        ce = CrossEncoder(cfg["cross_encoder"], device="cpu")
    ce_cache: dict = {}

    rows = []
    for name, c in configs.items():
        chunks = chunk_sets[c["chunker"]]
        by_pos = {(ch.paper_id, ch.pos): ch.cid for ch in chunks}
        paper_ids = {pid: [ch.cid for ch in chunks if ch.paper_id == pid] for pid in papers}
        t0 = time.time()
        for qi, q in enumerate(queries):
            qtok = L.tokenize(q.text)
            for scope in ("paper", "corpus"):
                lists, weights = [], []
                if scope == "paper":
                    cand = paper_ids[q.paper_id]
                    if c["w_dense"] > 0:
                        e = embs[(c["chunker"], c["embedder"])][cand] @ qembs[c["embedder"]][qi]
                        lists.append([cand[i] for i in np.argsort(-e, kind="stable")])
                        weights.append(c["w_dense"])
                    if c["w_bm25"] > 0:
                        ids, bm = bm25_paper[c["chunker"]][q.paper_id]
                        s = bm.get_scores(qtok)
                        lists.append([ids[i] for i in np.argsort(-s, kind="stable")])
                        weights.append(c["w_bm25"])
                else:
                    n = cfg["corpus_top"]
                    if c["w_dense"] > 0:
                        e = embs[(c["chunker"], c["embedder"])] @ qembs[c["embedder"]][qi]
                        lists.append(list(np.argsort(-e, kind="stable")[:n]))
                        weights.append(c["w_dense"])
                    if c["w_bm25"] > 0:
                        s = bm25_all[c["chunker"]].get_scores(qtok)
                        lists.append(list(np.argsort(-s, kind="stable")[:n]))
                        weights.append(c["w_bm25"])
                ranked = [int(x) for x in L.rrf_fuse(lists, weights)]
                if c["rerank"]:
                    head = ranked[: cfg["rerank_top"]]
                    key = (c["chunker"], q.qid, tuple(head))
                    if key not in ce_cache:
                        ce_cache[key] = ce.predict([[q.text, chunks[i].text] for i in head], show_progress_bar=False)
                    sc = ce_cache[key]
                    head = [head[i] for i in np.argsort(-np.asarray(sc), kind="stable")]
                    ranked = head + ranked[cfg["rerank_top"]:]
                rel_flags = [bool(chunks[i].sent_ids & q.relevant) for i in ranked]
                n_rel = sum(1 for i in (paper_ids[q.paper_id] if scope == "paper" else range(len(chunks))) if chunks[i].sent_ids & q.relevant)
                units, words = select_context(ranked, chunks, by_pos, c["neighbors"], cfg["budget_words"])
                t5 = top_units(ranked, chunks, by_pos, c["neighbors"], 5)
                rows.append({
                    "config": name, "family": c["family"], "scope": scope, "qid": q.qid, "paper_id": q.paper_id,
                    "n_evidence": len(q.relevant), "n_relevant_chunks": n_rel,
                    "recall_budget": L.evidence_recall(units, q.relevant), "context_words": words,
                    "recall_top5": L.evidence_recall(t5, q.relevant),
                    **L.ranking_metrics(rel_flags, n_rel),
                })
        print(f"{name}: {time.time() - t0:.0f} s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_query.csv", index=False)
    summ = (df.groupby(["scope", "family", "config"])[["recall_budget", "recall_top5", "mrr@10", "ndcg@10", "hit@5", "context_words"]]
            .mean().round(4).reset_index())
    summ.to_csv(out / "summary.csv", index=False)
    import importlib.metadata as md

    L.save_json({
        "source": args.source, "n_papers": len(papers), "n_queries": len(queries), "config_file": args.config,
        "python": platform.python_version(),
        "packages": {p: md.version(p) for p in ["sentence-transformers", "torch", "rank-bm25", "langchain-text-splitters", "numpy", "pandas"]},
        "chunks": {k: len(v) for k, v in chunk_sets.items()},
    }, out / "run_info.json")
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
