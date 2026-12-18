"""Generación a partir de contextos fijos mediante Ollama."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FINAL = {"ok", "truncated", "empty"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_items(cfg: dict, limit: int | None) -> list[dict]:
    items = []
    for name in cfg["retrieval_configs"]:
        rows = [json.loads(x) for x in open(ROOT / cfg["contexts_dir"] / f"contexts_{name}.jsonl", encoding="utf-8")]
        if limit:
            rows = [r for r in rows if r["subset"] == "answerable"][:limit] + [r for r in rows if r["subset"] == "unanswerable"][:1]
        items += rows
    return items


def build_messages(cfg: dict, item: dict) -> list[dict]:
    passages = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(item["passages"], 1))
    user = cfg["user_template"].format(question=item["question"], passages=passages,
                                       abstention_sentence=cfg["abstention_sentence"])
    return [{"role": "system", "content": cfg["system_prompt"]}, {"role": "user", "content": user}]


def prompt_hash(messages: list[dict]) -> str:
    return hashlib.sha1(json.dumps(messages, ensure_ascii=False).encode("utf-8")).hexdigest()


def http_json(url: str, payload: dict | None = None, timeout: int = 900) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


# ------------------------------------------------------------------------------------------------- Ollama
def ollama_call(cfg: dict, m: dict, messages: list[dict]) -> dict:
    payload = {"model": m["tag"], "messages": messages, "stream": False, "keep_alive": "30m",
               "options": {"temperature": cfg["temperature"], "seed": cfg["seed"], "num_ctx": cfg["num_ctx"],
                           "num_predict": cfg["max_tokens"]}}
    if "think" in m:
        payload["think"] = m["think"]
    t0 = time.time()
    r = http_json(cfg["api_base"] + "/api/chat", payload)
    msg = r.get("message") or {}
    content = (msg.get("content") or "").strip()
    n_prompt = r.get("prompt_eval_count")
    flags = []
    if n_prompt is not None and n_prompt >= cfg["num_ctx"] - 16:
        flags.append("prompt_may_be_truncated")
    finish = r.get("done_reason")
    return {
        "status": "ok" if content and finish != "length" else ("truncated" if content else "empty"),
        "answer": content or None, "finish_reason": finish, "reasoning": msg.get("thinking"),
        "model_returned": r.get("model"), "provider": "ollama-local",
        "usage": {"prompt_tokens": n_prompt, "completion_tokens": r.get("eval_count"),
                  "total_duration_s": round((r.get("total_duration") or 0) / 1e9, 2),
                  "load_duration_s": round((r.get("load_duration") or 0) / 1e9, 2)},
        "flags": flags, "latency_s": round(time.time() - t0, 2),
    }


def ollama_model_info(cfg: dict, models: dict) -> dict:
    tags = {m["name"]: m for m in http_json(cfg["api_base"] + "/api/tags").get("models", [])}
    version = http_json(cfg["api_base"] + "/api/version").get("version")
    info = {"ollama_version": version, "models": {}}
    for key, m in models.items():
        t = tags.get(m["tag"]) or {}
        info["models"][key] = {"tag": m["tag"], "digest": t.get("digest"), "size": t.get("size"),
                               "details": t.get("details")}
    return info


def call(client, cfg: dict, key: str, m: dict, item: dict) -> dict:
    messages = build_messages(cfg, item)
    rec = {"model_key": key, "model_requested": m.get("tag") or m.get("id"), "config": item["config"],
           "qid": item["qid"], "subset": item["subset"], "prompt_sha1": prompt_hash(messages)}
    for attempt in range(1, cfg["max_retries"] + 1):
        try:
            res = ollama_call(cfg, m, messages)
            rec.update(res)
            rec["attempts"] = attempt
            rec.pop("error", None)
            if res["status"] == "empty" and attempt < cfg["max_retries"]:
                time.sleep(3 * attempt)
                continue
            break
        except Exception as e:  # noqa: BLE001 - cualquier fallo se registra sin guardarlo como respuesta
            rec.update({"status": "error", "answer": None, "error": f"{type(e).__name__}: {e}"[:500], "attempts": attempt})
            time.sleep(min(60, 5 * 2 ** (attempt - 1)))
    rec["timestamp_utc"] = now()
    return rec


def dry_run(cfg: dict, items: list[dict], models: dict, out: Path) -> None:
    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    n_in = [sum(len(enc.encode(m["content"])) for m in build_messages(cfg, it)) for it in items]
    report = (f"llamadas por modelo: {len(items)}; modelos: {len(models)}; llamadas totales: {len(items) * len(models)}\n"
              f"tokens de entrada por llamada (o200k, aprox.): mediana {sorted(n_in)[len(n_in) // 2]}, máximo {max(n_in)}\n"
              f"tokens de entrada por modelo: {sum(n_in):,}")
    if cfg.get("backend") == "ollama" and max(n_in) * 1.3 + cfg["max_tokens"] > cfg["num_ctx"]:
        report += "\nADVERTENCIA: el prompt más largo más max_tokens podría no caber en num_ctx"
    print(report)
    (out / "dry_run_estimate.txt").write_text(report + "\n", encoding="utf-8")
    ex = {"answerable": next(i for i in items if i["subset"] == "answerable"),
          "unanswerable": next(i for i in items if i["subset"] == "unanswerable")}
    (out / "prompt_examples.json").write_text(
        json.dumps({k: {"config": v["config"], "qid": v["qid"], "messages": build_messages(cfg, v)} for k, v in ex.items()},
                   ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/generation_kaggle.json"))
    ap.add_argument("--out", default=str(ROOT / "results/primary/generation_v1"))
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--limit", type=int, help="solo N preguntas con evidencia y 1 sin respuesta por configuración")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out = Path(args.out)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    models = {k: v for k, v in cfg["models"].items() if not args.models or k in args.models}
    items = load_items(cfg, args.limit)
    print(f"ítems: {len(items)} ({', '.join(cfg['retrieval_configs'])}); modelos: {', '.join(models)}", flush=True)
    if args.dry_run:
        dry_run(cfg, items, models, out)
        return

    client = None
    info = {"started_utc": now(), "python": platform.python_version(), "backend": cfg["backend"],
            "config_file": Path(args.config).name, "config_sha1": hashlib.sha1(Path(args.config).read_bytes()).hexdigest(),
            "limit": args.limit}
    installed = {m["digest"]:m["name"] for m in http_json(cfg["api_base"] + "/api/tags")["models"]}
    for key, model in models.items():
        model["tag"] = os.environ.get("MODEL_" + key) or installed.get(model["digest"])
        if not model["tag"]:
            raise SystemExit(f"Defina MODEL_{key} con la etiqueta indicada en el suplemento.")
    info.update(ollama_model_info(cfg, models))
    for key, model in models.items():
        if info["models"][key]["digest"] != model["digest"]:
            raise SystemExit(f"Identificador distinto o modelo no instalado: {key}")
    with open(out / "run_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(info, ensure_ascii=False) + "\n")

    lock = threading.Lock()
    for key, m in models.items():
        path = out / "raw" / f"{key}.jsonl"
        done = set()
        if path.exists():
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                if r["status"] in FINAL:
                    done.add((r["config"], r["qid"]))
        todo = [it for it in items if (it["config"], it["qid"]) not in done]
        print(f"{key}: {len(todo)} pendientes de {len(items)}", flush=True)
        counts: dict[str, int] = {}
        t0 = time.time()
        with ThreadPoolExecutor(cfg["workers"]) as ex, open(path, "a", encoding="utf-8") as f:
            futs = [ex.submit(call, client, cfg, key, m, it) for it in todo]
            for n, fut in enumerate(as_completed(futs), 1):
                rec = fut.result()
                with lock:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                counts[rec["status"]] = counts.get(rec["status"], 0) + 1
                if n % 25 == 0 or n == len(todo):
                    el = time.time() - t0
                    print(f"  {n}/{len(todo)} {counts} ({el:.0f} s; {el / n:.1f} s por respuesta)", flush=True)


if __name__ == "__main__":
    main()
