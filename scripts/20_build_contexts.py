"""Contextos de la etapa de generación (RQ2).

Uso:
    python scripts/20_build_contexts.py --configs C0 C4 --out data/processed/contexts_v1

Recupera, dentro del artículo de cada pregunta, los pasajes de cada configuración con el mismo procedimiento de
`10_retrieval_ablation.py` (fusión RRF, reordenamiento, vecinos y presupuesto fijo de palabras) y los guarda
como JSONL, uno por configuración. Incluye las 136 preguntas con evidencia anotada y las 46 preguntas sin
respuesta en el artículo. Para las primeras vuelve a calcular el recall de evidencia y comprueba que coincide
con el de la etapa de recuperación.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_lib as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/peerqa/v1.0"


def select_groups(ranked, chunks, by_pos, neighbors, budget):
    """Igual que `select_context` de la etapa de recuperación, pero devuelve los grupos de fragmentos."""
    used, groups, words = set(), [], 0
    for cid in ranked:
        c = chunks[cid]
        group = [cid]
        if neighbors:
            group = [by_pos[(c.paper_id, p)] for p in range(c.pos - neighbors, c.pos + neighbors + 1) if (c.paper_id, p) in by_pos]
        new = [g for g in group if g not in used]
        if not new:
            continue
        w = sum(len(chunks[g].text.split()) for g in new)
        if groups and words + w > budget:
            break
        used.update(new)
        groups.append(sorted(new, key=lambda g: chunks[g].pos))
        words += w
    return groups, words


def clean(x) -> str | None:
    s = "" if x is None else str(x).strip()
    return None if s in ("", "nan", "None") else s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["C0", "C4", "C5"])
    ap.add_argument("--config", default=str(ROOT / "configs/retrieval_ablation.json"))
    ap.add_argument("--retrieval-run", default=str(ROOT / "results/primary/retrieval_official_v1"))
    ap.add_argument("--out", default=str(ROOT / "data/processed/contexts_v1"))
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "data/interim/emb_cache"

    papers, ans = L.load_official(RAW, "answerable_mapped")
    _, una = L.load_official(RAW, "unanswerable")
    queries = [(q, "answerable") for q in ans] + [(q, "unanswerable") for q in una]
    qa = {}
    for line in open(RAW / "qa.jsonl", encoding="utf-8"):
        r = json.loads(line)
        qa[r["question_id"]] = r
    aug = {}
    for line in open(RAW / "qa-augmented-answers.jsonl", encoding="utf-8"):
        r = json.loads(line)
        aug[r["question_id"]] = r["augmented_answer_free_form"]
    print(f"preguntas: {len(ans)} con evidencia, {len(una)} sin respuesta", flush=True)

    from rank_bm25 import BM25Okapi
    from sentence_transformers import CrossEncoder

    ce = CrossEncoder(cfg["cross_encoder"], device="cpu")
    ref = pd.read_csv(Path(args.retrieval_run) / "per_query.csv")
    ref = ref[ref.scope == "paper"].set_index(["config", "qid"])["recall_budget"]

    for name in args.configs:
        c = cfg["configs"][name]
        chunks = L.build_chunks(papers, cfg["chunkers"][c["chunker"]])
        by_pos = {(ch.paper_id, ch.pos): ch.cid for ch in chunks}
        paper_ids = {pid: [ch.cid for ch in chunks if ch.paper_id == pid] for pid in papers}
        em = cfg["embedders"][c["embedder"]]
        E = L.embed([ch.text for ch in chunks], em["name"], cache, max_seq_length=em["max_seq_length"])
        QE = L.embed([q.text for q, _ in queries], em["name"], cache, is_query=True, max_seq_length=em["max_seq_length"])
        toks = [L.tokenize(ch.text) for ch in chunks]
        bm = {pid: BM25Okapi([toks[i] for i in ids]) for pid, ids in paper_ids.items()}

        mismatches, rows = 0, []
        for qi, (q, subset) in enumerate(queries):
            cand = paper_ids[q.paper_id]
            lists, weights = [], []
            if c["w_dense"] > 0:
                e = E[cand] @ QE[qi]
                lists.append([cand[i] for i in np.argsort(-e, kind="stable")])
                weights.append(c["w_dense"])
            if c["w_bm25"] > 0:
                s = bm[q.paper_id].get_scores(L.tokenize(q.text))
                lists.append([cand[i] for i in np.argsort(-s, kind="stable")])
                weights.append(c["w_bm25"])
            ranked = [int(x) for x in L.rrf_fuse(lists, weights)]
            if c["rerank"]:
                head = ranked[: cfg["rerank_top"]]
                sc = ce.predict([[q.text, chunks[i].text] for i in head], show_progress_bar=False)
                ranked = [head[i] for i in np.argsort(-np.asarray(sc), kind="stable")] + ranked[cfg["rerank_top"]:]
            groups, words = select_groups(ranked, chunks, by_pos, c["neighbors"], cfg["budget_words"])
            units = [frozenset().union(*(chunks[g].sent_ids for g in grp)) for grp in groups]
            rec = None
            if subset == "answerable":
                rec = L.evidence_recall(units, q.relevant)
                if abs(rec - ref.loc[(name, q.qid)]) > 1e-9:
                    mismatches += 1
            r = qa[q.qid]
            rows.append({
                "qid": q.qid, "subset": subset, "config": name, "paper_id": q.paper_id, "question": q.text,
                "passages": [" ".join(chunks[g].text for g in grp) for grp in groups],
                "passage_sent_ids": [sorted(u) for u in units],
                "context_words": words, "recall_budget": rec,
                "evidence_sentences": [m["sentence"] for m in (r.get("answer_evidence_mapped") or [])],
                "reference_free_form": clean(r.get("answer_free_form")),
                "reference_augmented": clean(aug.get(q.qid)),
            })
        with open(out / f"contexts_{name}.jsonl", "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rows)} contextos, mediana {np.median([r['context_words'] for r in rows]):.0f} palabras, "
              f"recall distinto al de la etapa de recuperación en {mismatches} preguntas", flush=True)
        if mismatches:
            raise SystemExit(f"{name}: los contextos no reproducen la etapa de recuperación")


if __name__ == "__main__":
    main()
