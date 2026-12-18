"""Recalcula los contrastes pareados y la concordancia sin ejecutar los modelos."""
import itertools
import math
import runpy
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parents[1]
STATS = runpy.run_path(str(ROOT / "scripts/11_retrieval_stats.py"))
METRICS = ("faithfulness", "answer_relevancy")

def pairs(frame, metric, models, population):
    data = frame.pivot(index="qid", columns=["model", "config"], values=metric)
    articles = frame.drop_duplicates("qid").set_index("qid").paper_id
    comparisons = {"C4-C0": [((m, "C0"), (m, "C4")) for m in models],
                   "C4": [((a, "C4"), (b, "C4")) for a, b in itertools.combinations(models, 2)]}
    for family, contrasts in comparisons.items():
        rows = []
        for a, b in contrasts:
            delta = (data[b] - data[a]).dropna()
            groups = articles.loc[delta.index]
            lo = hi = p = np.nan
            if groups.nunique() >= 2:
                rng = np.random.default_rng(STATS["SEED"])
                lo, hi = STATS["cluster_bootstrap"](delta, groups, rng)
            if len(delta) and delta.ne(0).any():
                p = float(wilcoxon(delta, alternative="two-sided", zero_method="wilcox").pvalue)
            rows.append(dict(subset=population, metric=metric, family=family, a="/".join(a), b="/".join(b),
                             eligible=len(data), n=len(delta), papers=groups.nunique(),
                             mean_a=data[a].loc[delta.index].mean(), mean_b=data[b].loc[delta.index].mean(),
                             diff=delta.mean(), ci95_lo=lo, ci95_hi=hi, p=p,
                             positive=int((delta > 0).sum()), negative=int((delta < 0).sum()),
                             zero=int((delta == 0).sum())))
        adjusted = STATS["holm"]([r["p"] if math.isfinite(r["p"]) else 1.0 for r in rows])
        for r, adj in zip(rows, adjusted):
            r["p_holm"] = adj if math.isfinite(r["p"]) else np.nan
            r["passes_both"] = bool(adj < .05 and (r["ci95_lo"] > 0 or r["ci95_hi"] < 0))
            yield r


def agreement(scores):
    for scope in ("subset", "repeat"):
        for metric in METRICS:
            matched = [(scores["all"][idx][metric], r[metric]) for idx, r in scores[scope].items()
                       if r[metric] is not None and scores["all"][idx][metric] is not None]
            rho = mae = np.nan
            if matched:
                x, y = np.array(matched).T
                mae = np.abs(y - x).mean()
                if np.ptp(x) and np.ptp(y):
                    rho = spearmanr(x, y).statistic
            yield dict(scope=scope, metric=metric, expected=len(scores[scope]), n=len(matched),
                       spearman=rho, mae=mae)



def calculate(folder, out, reference=True):
    frame = pd.read_csv(folder / "per_answer.csv", float_precision="round_trip")
    data = pd.read_csv(folder / "scores.csv", float_precision="round_trip")
    keys = ["model", "config", "qid"]
    def check(ok, msg):
        if not ok:
            raise ValueError(msg)
    check(len(frame) == 1456 and not frame.duplicated(keys).any(), "Respuestas incompletas")
    check(not data.duplicated(["scope"] + keys).any(), "Puntuaciones duplicadas")
    check(np.isfinite(data[list(METRICS)]).all().all(), "Faltan puntuaciones")
    scores = {k: group.set_index(keys)[list(METRICS)].to_dict("index") for k, group in data.groupby("scope")}
    if reference:
        check({k:len(v) for k,v in scores.items()} == {"all":881, "subset":294, "repeat":100}, "Cobertura incorrecta")
    check(scores["repeat"].keys() <= scores["subset"].keys() <= scores["all"].keys(), "Subconjuntos incorrectos")
    eligible = frame[(frame.subset=="answerable") & (frame.abstain==0)]
    check(set(eligible.set_index(keys).index) == scores["all"].keys(), "Selección principal incorrecta")
    models = ["G1", "G2", "G3", "G4"]
    results = []
    for subset, f in frame.groupby("subset"):
        for m in ["abstain", "exact"]:
            results.extend(pairs(f, m, models, subset))
    results.extend(pairs(frame.dropna(subset=["rougeL"]), "rougeL", models, "answerable_reference"))
    rated = frame[frame.subset=="answerable"].merge(data[data.scope=="all"], on=keys, how="left", validate="1:1")
    for m in METRICS:
        results.extend(pairs(rated, m, models, "answerable"))
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [("paired_comparisons",pd.DataFrame(results)), ("agreement",pd.DataFrame(agreement(scores)))]:
        table.to_csv(out / (name+".csv"),index=False)
        if reference:
            pd.testing.assert_frame_equal(table, pd.read_csv(folder / (name+".csv")), check_exact=False, rtol=1e-8, atol=1e-10)
    print(f"{len(results)} contrastes, 4 medidas de concordancia y {len(data)} evaluaciones.")


if __name__ == "__main__":
    calculate(ROOT / "measurements/answers", ROOT / "results/check")
