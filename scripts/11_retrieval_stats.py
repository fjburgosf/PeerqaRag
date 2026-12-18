"""Comparaciones pareadas planeadas de la etapa de recuperación (RQ1).

Uso:
    python scripts/11_retrieval_stats.py --run results/exploratory/pilot_mteb

Para cada par planeado (pasos de la escalera y quitar uno desde C5) y cada alcance, calcula la diferencia media
por pregunta, el IC del 95 % por bootstrap por conglomerados (remuestreo de artículos, 10 000 réplicas, semilla
fija) y la prueba de rangos con signo de Wilcoxon, con corrección de Holm dentro de cada familia.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PAIRS = {
    "ladder": [("C0", "C1"), ("C1", "C2"), ("C2", "C3"), ("C3", "C4"), ("C4", "C5"), ("C0", "C5")],
    "loo": [("C5-chunking", "C5"), ("C5-embedding", "C5"), ("C5-weights", "C5"), ("C5-rerank", "C5"), ("C5-neighbors", "C5")],
}
METRICS = ["recall_budget", "recall_top5", "ndcg@10", "mrr@10"]
B = 10_000
SEED = 20261215


def cluster_bootstrap(d: pd.Series, groups: pd.Series, rng: np.random.Generator) -> tuple[float, float]:
    g = pd.DataFrame({"d": d.values, "g": groups.values})
    sums = g.groupby("g")["d"].agg(["sum", "count"])
    s, n = sums["sum"].to_numpy(), sums["count"].to_numpy()
    idx = rng.integers(0, len(s), size=(B, len(s)))
    means = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    m, out, prev = len(p), [0.0] * len(p), 0.0
    for r, i in enumerate(order):
        val = min(1.0, (m - r) * p[i])
        prev = max(prev, val)
        out[i] = prev
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = Path(args.run)
    df = pd.read_csv(run / "per_query.csv")
    rng = np.random.default_rng(SEED)
    rows = []
    for scope in ("paper", "corpus"):
        sub = df[df.scope == scope]
        wide = {m: sub.pivot(index="qid", columns="config", values=m) for m in METRICS}
        paper = sub.drop_duplicates("qid").set_index("qid")["paper_id"]
        for fam, pairs in PAIRS.items():
            for m in METRICS:
                fam_rows = []
                for a, b in pairs:
                    if a not in wide[m] or b not in wide[m]:
                        continue
                    d = (wide[m][b] - wide[m][a]).dropna()
                    lo, hi = cluster_bootstrap(d, paper.loc[d.index], rng)
                    try:
                        p = float(wilcoxon(d, zero_method="wilcox").pvalue) if (d != 0).any() else 1.0
                    except ValueError:
                        p = 1.0
                    fam_rows.append({"scope": scope, "family": fam, "metric": m, "from": a, "to": b,
                                     "n": int(d.size), "mean_from": wide[m][a].loc[d.index].mean(),
                                     "mean_to": wide[m][b].loc[d.index].mean(), "diff": d.mean(),
                                     "ci95_lo": lo, "ci95_hi": hi, "p_wilcoxon": p,
                                     "n_better": int((d > 0).sum()), "n_worse": int((d < 0).sum())})
                for r, ph in zip(fam_rows, holm([r["p_wilcoxon"] for r in fam_rows])):
                    r["p_holm"] = ph
                rows.extend(fam_rows)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(run / "paired_comparisons.csv", index=False)
    print(out[out.metric == "recall_budget"].to_string(index=False))


if __name__ == "__main__":
    main()
