"""Convierte las salidas de una ejecución nueva en medidas por pregunta."""
import argparse
import json
from pathlib import Path

import pandas as pd
from rouge_score.rouge_scorer import RougeScorer

import ablation_lib as lib
from analyze import ROOT, calculate


def normalized(s):
    return " ".join(s.casefold().split()).strip(" \"'“”‘’.,;:!?…")


def score(source, target, contexts):
    cfg = json.loads((ROOT/"configs/generation_kaggle.json").read_bytes())
    refs = {(r["config"],r["qid"]):r for name in cfg["retrieval_configs"]
            for r in map(json.loads,(contexts/f"contexts_{name}.jsonl").read_bytes().splitlines())}
    scorer = RougeScorer(["rougeL"], use_stemmer=False)
    rows = []
    data = lib.latest_generation(source/"generation_v1/raw")
    if set(data) != {(m,c,q) for m in cfg["models"] for c,q in refs}:
        raise ValueError("La corrida de generación está incompleta")
    for (m,c,q),item in sorted(data.items()):
        ref = refs[c,q]
        if item["status"] != "ok" or item.get("flags") or not item["answer"].strip():
            raise ValueError(f"Revisar {m}, {c}, {q}")
        answer = item["answer"]
        text = ref["reference_free_form"] if ref["subset"]=="answerable" else None
        rows.append(dict(model=m,config=c,qid=q,paper_id=ref["paper_id"],subset=ref["subset"],
                         abstain=int(lib.is_abstention(answer)),
                         exact=int(normalized(answer)==normalized(cfg["abstention_sentence"])),
                         rougeL=scorer.score(text,answer)["rougeL"].fmeasure if text else None))
    scores = []
    for scope in ("all","subset","repeat"):
        judge="phi4-14b" if scope=="subset" else "mistral-small3.2-24b"
        path=source/"judge_v1"/f"{judge}_{scope}.jsonl"
        latest={}
        for r in map(json.loads,path.read_bytes().splitlines()):
            latest[r["generator"], r["config"], r["qid"]] = r
        for (m,c,q),r in latest.items():
            if any(r[k+"_status"]!="ok" for k in ("faithfulness","answer_relevancy")):
                raise ValueError(f"Revisar métrica de {scope}, {m}, {c}, {q}")
            scores.append(dict(scope=scope,model=m,config=c,qid=q,faithfulness=r["faithfulness"],
                               answer_relevancy=r["answer_relevancy"]))
    target.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(target/"per_answer.csv",index=False)
    pd.DataFrame(scores).to_csv(target/"scores.csv",index=False)
    calculate(target,target,reference=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,default=ROOT/"results/primary")
    ap.add_argument("--contexts",type=Path,default=ROOT/"data/processed/contexts_v1")
    args=ap.parse_args()
    score(args.source,ROOT/"results/replication",args.contexts)
