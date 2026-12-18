"""Evaluación de respuestas con RAGAS y jueces locales (RQ2 y RQ3).

Uso (con el servidor de Ollama activo y el modelo juez descargado):
    python scripts/30_judge_ragas.py --judge mistral-small3.2-24b --scope all
    python scripts/30_judge_ragas.py --judge phi4-14b --scope subset
    python scripts/30_judge_ragas.py --judge mistral-small3.2-24b --scope repeat
    python scripts/30_judge_ragas.py --judge mistral-small3.2-24b --scope all --limit 8   # prueba

Métricas: faithfulness y answer relevancy de RAGAS (versión fijada), con el mismo modelo de embeddings para los
dos jueces. Se evalúan solo las respuestas a preguntas con evidencia anotada que no son la frase de abstención;
la abstención se analiza aparte. La recuperación se mide con la evidencia anotada (etapa 1), no con las métricas
de contexto de RAGAS.

Alcances:
    all     todas las respuestas evaluables (juez principal)
    subset  las mismas 50 preguntas por configuración para todos los generadores, elegidas por un hash con sal
            fija antes de ver resultados (juez secundario y muestra para la valoración humana)
    repeat  100 ítems del subconjunto, evaluados otra vez con el mismo juez (prueba y reprueba)

Cada evaluación queda en `<out>/<juez>_<alcance>.jsonl`. Un fallo del juez (respuesta que no se puede leer como
JSON, error del servidor) queda registrado con su mensaje y el valor vacío; nunca se convierte en cero.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # sin telemetría de RAGAS

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ablation_lib as L  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def h(salt: str, *parts: str) -> str:
    return hashlib.sha1("|".join((salt,) + parts).encode("utf-8")).hexdigest()


def select_items(cfg: dict, scope: str, gens: dict, contexts: dict) -> list[dict]:
    salt = cfg["subset"]["salt"]
    answerable = sorted({qid for (_, qid), c in contexts.items() if c["subset"] == "answerable"})
    keep_q = None
    if scope in ("subset", "repeat"):
        keep_q = set(sorted(answerable, key=lambda q: h(salt, q))[: cfg["subset"]["qids_per_config"]])
    items = []
    for (model, config, qid), r in sorted(gens.items()):
        c = contexts.get((config, qid))
        if c is None or c["subset"] != "answerable" or (keep_q is not None and qid not in keep_q):
            continue
        if r["status"] != "ok" or L.is_abstention(r.get("answer")):
            continue
        items.append({"generator": model, "config": config, "qid": qid, "question": c["question"],
                      "answer": r["answer"], "passages": c["passages"]})
    if scope == "repeat":
        # El orden hash original usó los nombres de los modelos. Se congelan las claves del estudio.
        import csv
        with (ROOT / "measurements/answers/scores.csv").open(encoding="utf8") as f:
            keys = {(r["model"], r["config"], r["qid"]) for r in csv.DictReader(f) if r["scope"] == "repeat"}
        items = [r for r in items if (r["generator"], r["config"], r["qid"]) in keys]
        if len(items) != cfg["repeat_n"]:
            raise ValueError("La réplica no cubre los 100 casos de la repetición original")
    return items


async def run(cfg: dict, judge_key: str, items: list[dict], out_path: Path) -> None:
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

    j = cfg["judges"][judge_key]
    client = AsyncOpenAI(base_url=cfg["api_base"], api_key="ollama", timeout=900, max_retries=1)
    llm = llm_factory(j["tag"], client=client, temperature=cfg["temperature"], max_tokens=cfg["max_tokens"],
                      seed=cfg["seed"])
    device = "cuda" if _cuda() else "cpu"
    emb = HuggingFaceEmbeddings(model=cfg["embeddings"], device=device)
    faith = Faithfulness(llm=llm)
    relev = AnswerRelevancy(llm=llm, embeddings=emb, strictness=cfg["answer_relevancy_strictness"])
    sem = asyncio.Semaphore(cfg["workers"])
    lock = asyncio.Lock()
    t0 = time.time()
    done = 0

    async def one(it: dict, f) -> None:
        nonlocal done
        async with sem:
            rec = {"judge": judge_key, "judge_tag": j["tag"], "generator": it["generator"], "config": it["config"],
                   "qid": it["qid"]}
            for name, metric, kw in (
                ("faithfulness", faith, {"retrieved_contexts": it["passages"]}),
                ("answer_relevancy", relev, {}),
            ):
                s = time.time()
                try:
                    v = (await metric.ascore(user_input=it["question"], response=it["answer"], **kw)).value
                    v = float(v)
                    rec[name] = None if math.isnan(v) else v
                    rec[name + "_status"] = "nan" if math.isnan(v) else "ok"
                except Exception as e:  # noqa: BLE001 - fallo del juez: se registra, no se imputa
                    rec[name] = None
                    rec[name + "_status"] = "error"
                    rec[name + "_error"] = f"{type(e).__name__}: {e}"[:500]
                rec[name + "_latency_s"] = round(time.time() - s, 2)
            rec["timestamp_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            async with lock:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done += 1
                if done % 20 == 0 or done == len(items):
                    el = time.time() - t0
                    print(f"  {done}/{len(items)} ({el:.0f} s; {el / done:.1f} s por respuesta)", flush=True)

    with open(out_path, "a", encoding="utf-8") as f:
        await asyncio.gather(*(one(it, f) for it in items))


def _cuda() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/judges_kaggle.json"))
    ap.add_argument("--judge", required=True)
    ap.add_argument("--scope", choices=["all", "subset", "repeat"], required=True)
    ap.add_argument("--out", default=str(ROOT / "results/primary/judge_v1"))
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gens = L.latest_generation(ROOT / cfg["generation_dir"] / "raw")
    contexts = {}
    for f in sorted((ROOT / cfg["contexts_dir"]).glob("contexts_*.jsonl")):
        for line in open(f, encoding="utf-8"):
            c = json.loads(line)
            contexts[(c["config"], c["qid"])] = c
    items = select_items(cfg, args.scope, gens, contexts)
    out_path = out / f"{args.judge}_{args.scope}.jsonl"
    done = set()
    if out_path.exists():
        for line in open(out_path, encoding="utf-8"):
            r = json.loads(line)
            if r.get("faithfulness_status") != "error" and r.get("answer_relevancy_status") != "error":
                done.add((r["generator"], r["config"], r["qid"]))
    todo = [it for it in items if (it["generator"], it["config"], it["qid"]) not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"juez {args.judge}, alcance {args.scope}: {len(items)} evaluables, {len(todo)} pendientes", flush=True)
    import importlib.metadata as md

    with open(out / "run_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "judge": args.judge, "scope": args.scope, "limit": args.limit, "n_todo": len(todo),
                            "ragas": md.version("ragas"), "instructor": md.version("instructor"),
                            "openai": md.version("openai"), "config": cfg}, ensure_ascii=False) + "\n")
    if todo:
        asyncio.run(run(cfg, args.judge, todo, out_path))


if __name__ == "__main__":
    main()
