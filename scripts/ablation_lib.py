"""Biblioteca de la etapa de recuperación del estudio de ablación sobre PeerQA.

Cada artículo se representa como una lista ordenada de oraciones con identificador. Los fragmentos
(chunks) guardan qué oraciones cubren, de modo que la relevancia de un fragmento se deriva de la evidencia
anotada (qrels) sin comparar cadenas.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if os.environ.get("RAG_KEEP_ENV") != "1":
    for _var, _sub in {"HF_HOME": "data/models/huggingface", "TORCH_HOME": "data/models/torch",
                       "SENTENCE_TRANSFORMERS_HOME": "data/models/sentence_transformers",
                       "NLTK_DATA": "data/models/nltk_data",
                       "TMP": ".cache/tmp", "TEMP": ".cache/tmp", "TMPDIR": ".cache/tmp"}.items():
        os.environ[_var] = str(PROJECT_ROOT / _sub)
        (PROJECT_ROOT / _sub).mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

TOKEN_RE = re.compile(r"[a-z0-9]+")


# --------------------------------------------------------------------------------------------- datos
@dataclass
class Paper:
    paper_id: str
    sent_ids: list[str]
    sents: list[str]


@dataclass
class Query:
    qid: str
    text: str
    paper_id: str
    relevant: set[str] = field(default_factory=set)  # ids de oraciones de evidencia


@dataclass
class Chunk:
    cid: int
    paper_id: str
    pos: int  # posición del fragmento dentro del artículo
    text: str
    sent_ids: frozenset[str]


def load_mteb(root: Path) -> tuple[dict[str, Paper], list[Query]]:
    """Carga la copia mteb/PeerQA (piloto). Las unidades del corpus tienen id `<paper>_<idx>`."""
    import pandas as pd

    c = pd.read_parquet(root / "PeerQA-corpus/test-00000-of-00001.parquet")
    q = pd.read_parquet(root / "PeerQA-queries/test-00000-of-00001.parquet")
    r = pd.read_parquet(root / "PeerQA-qrels/test-00000-of-00001.parquet")
    c["paper"] = c["id"].str.rsplit("_", n=1).str[0]
    c["idx"] = c["id"].str.rsplit("_", n=1).str[1].astype(int)
    c = c.sort_values(["paper", "idx"])
    papers = {
        pid: Paper(pid, g["id"].tolist(), [t.strip() for t in g["text"].tolist()])
        for pid, g in c.groupby("paper", sort=True)
    }
    rel = r.groupby("query-id")["corpus-id"].apply(set).to_dict()
    queries = []
    for _, row in q.sort_values("id").iterrows():
        ids = rel.get(row["id"], set())
        pids = {i.rsplit("_", 1)[0] for i in ids}
        if len(pids) != 1:
            continue
        queries.append(Query(row["id"], row["text"], pids.pop(), set(ids)))
    return papers, queries


def load_official(root: Path, subset: str = "answerable_mapped") -> tuple[dict[str, Paper], list[Query]]:
    """Carga PeerQA v1.0 oficial (`qa.jsonl`, `papers.jsonl`). La evidencia relevante son los `idx` de
    `answer_evidence_mapped`, que indexan las unidades de texto de `papers.jsonl` de cada artículo.

    subset:
      answerable_mapped  preguntas con answerable_mapped = True y artículo disponible (muestra principal)
      unanswerable       preguntas con answerable = False y artículo disponible (abstención)
    """
    rows = [json.loads(line) for line in open(root / "papers.jsonl", encoding="utf-8")]
    by_paper: dict[str, list] = {}
    for r in rows:
        by_paper.setdefault(r["paper_id"], []).append(r)
    papers = {}
    for pid, rs in sorted(by_paper.items()):
        rs.sort(key=lambda r: int(r["idx"]))
        keep = [r for r in rs if r["content"] and r["content"] != "None"]
        papers[pid] = Paper(pid, [f"{pid}_{int(r['idx'])}" for r in keep], [r["content"].strip() for r in keep])
    queries = []
    for line in open(root / "qa.jsonl", encoding="utf-8"):
        q = json.loads(line)
        if q["paper_id"] not in papers:
            continue
        if subset == "answerable_mapped":
            if q["answerable_mapped"] is not True:
                continue
            rel = {f"{q['paper_id']}_{int(i)}" for m in q["answer_evidence_mapped"] for i in m["idx"]}
            rel &= set(papers[q["paper_id"]].sent_ids)
            if not rel:
                continue
        elif subset == "unanswerable":
            if q["answerable"] is not False:
                continue
            rel = set()
        else:
            raise ValueError(subset)
        queries.append(Query(q["question_id"], q["question"], q["paper_id"], rel))
    queries.sort(key=lambda x: x.qid)
    return papers, queries


# ---------------------------------------------------------------------------------------- segmentación
def chunk_by_chars(paper: Paper, size: int = 512, overlap: int = 150, min_cover: float = 0.5) -> list[tuple[str, frozenset]]:
    """RecursiveCharacterTextSplitter sobre el texto unido; una oración pertenece a un fragmento si al menos
    `min_cover` de sus caracteres caen dentro de él."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    text_parts, spans, pos = [], [], 0
    for sid, s in zip(paper.sent_ids, paper.sents):
        if not s:
            continue
        spans.append((sid, pos, pos + len(s)))
        text_parts.append(s)
        pos += len(s) + 1
    full = " ".join(text_parts)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=overlap, separators=["\n\n", "\n", ". ", " ", ""], add_start_index=True
    )
    out = []
    for d in splitter.create_documents([full]):
        a = d.metadata["start_index"]
        b = a + len(d.page_content)
        cover = frozenset(
            sid for sid, s0, s1 in spans if (min(b, s1) - max(a, s0)) >= min_cover * (s1 - s0) and s1 > s0
        )
        out.append((d.page_content, cover))
    return out


def chunk_by_sentences(paper: Paper, max_words: int) -> list[tuple[str, frozenset]]:
    """Agrupa oraciones consecutivas (las del corpus, ya segmentadas) hasta `max_words` palabras, sin cortar
    oraciones y sin solapamiento."""
    out, cur_t, cur_i, n = [], [], [], 0
    for sid, s in zip(paper.sent_ids, paper.sents):
        if not s:
            continue
        w = len(s.split())
        if cur_t and n + w > max_words:
            out.append((" ".join(cur_t), frozenset(cur_i)))
            cur_t, cur_i, n = [], [], 0
        cur_t.append(s)
        cur_i.append(sid)
        n += w
    if cur_t:
        out.append((" ".join(cur_t), frozenset(cur_i)))
    return out


def build_chunks(papers: dict[str, Paper], spec: dict) -> list[Chunk]:
    chunks: list[Chunk] = []
    for pid in sorted(papers):
        p = papers[pid]
        if spec["type"] == "chars":
            parts = chunk_by_chars(p, spec["size"], spec["overlap"])
        elif spec["type"] == "sentences":
            parts = chunk_by_sentences(p, spec["max_words"])
        else:
            raise ValueError(spec)
        for i, (t, ids) in enumerate(parts):
            chunks.append(Chunk(len(chunks), pid, i, t, ids))
    return chunks


# ------------------------------------------------------------------------------------------- índices
def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


_MODELS: dict = {}


def _cache_path(cache_dir: Path, model_name: str) -> Path:
    return cache_dir / f"{model_name.replace('/', '__')}.npz"


def embed(texts: list[str], model_name: str, cache_dir: Path, batch_size: int = 16, is_query: bool = False,
          max_seq_length: int | None = None, save_every: int = 512) -> np.ndarray:
    """Embeddings normalizados con caché incremental por texto (clave: SHA-1 del texto). Guarda el avance cada
    `save_every` textos, de modo que una ejecución interrumpida se retoma sin repetir trabajo. Ningún modelo
    usado aquí aplica instrucciones distintas a preguntas y documentos, así que `is_query` solo se registra."""
    import time as _t

    cache_dir.mkdir(parents=True, exist_ok=True)
    f = _cache_path(cache_dir, model_name)
    cache: dict[str, np.ndarray] = {}
    if f.exists():
        # Cerrar el archivo antes de reescribirlo: en Windows un .npz abierto no se puede reemplazar.
        with np.load(f) as z:
            cache = dict(zip(z["keys"].tolist(), z["vecs"]))
    keys = [hashlib.sha1(t.encode("utf-8")).hexdigest() for t in texts]
    missing = sorted({k: t for k, t in zip(keys, texts) if k not in cache}.items())
    if missing:
        from sentence_transformers import SentenceTransformer

        if model_name not in _MODELS:
            m = SentenceTransformer(model_name, device="cpu")
            if max_seq_length:
                m.max_seq_length = max_seq_length
            _MODELS[model_name] = m
        m = _MODELS[model_name]
        print(f"  {model_name}: {len(missing)} textos nuevos (de {len(texts)}), max_seq_length={m.max_seq_length}", flush=True)
        t0 = _t.time()
        for s in range(0, len(missing), save_every):
            part = missing[s: s + save_every]
            v = m.encode([t for _, t in part], batch_size=batch_size, normalize_embeddings=True,
                         show_progress_bar=False, convert_to_numpy=True)
            for (k, _), vec in zip(part, v):
                cache[k] = vec.astype(np.float32)
            tmp = f.with_name(f.stem + ".tmp.npz")
            np.savez(tmp, keys=np.array(list(cache.keys())), vecs=np.stack(list(cache.values())))
            tmp.replace(f)
            done = min(s + save_every, len(missing))
            print(f"    {done}/{len(missing)} ({_t.time() - t0:.0f} s)", flush=True)
    return np.stack([cache[k] for k in keys])


def rrf_fuse(rank_lists: list[list[int]], weights: list[float], k: int = 60) -> list[int]:
    """Fusión recíproca de rangos ponderada (misma fórmula que EnsembleRetriever de LangChain)."""
    score: dict[int, float] = {}
    for lst, w in zip(rank_lists, weights):
        for r, cid in enumerate(lst):
            score[cid] = score.get(cid, 0.0) + w / (k + r + 1)
    return [cid for cid, _ in sorted(score.items(), key=lambda x: (-x[1], x[0]))]


# ------------------------------------------------------------------------------------------- métricas
def evidence_recall(selected_sets: list[frozenset], relevant: set[str]) -> float:
    if not relevant:
        return float("nan")
    cov = set().union(*selected_sets) if selected_sets else set()
    return len(cov & relevant) / len(relevant)


def ranking_metrics(ranked_rel: list[bool], n_relevant_chunks: int, k: int = 10) -> dict:
    rr = 0.0
    for i, r in enumerate(ranked_rel[:k]):
        if r:
            rr = 1.0 / (i + 1)
            break
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(ranked_rel[:k]) if r)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(n_relevant_chunks, k)))
    return {"mrr@10": rr, "ndcg@10": dcg / idcg if idcg > 0 else float("nan"), "hit@5": float(any(ranked_rel[:5]))}


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------------------------------- generación
ABSTENTION_PREFIX = "the provided excerpts do not contain"


def is_abstention(answer: str | None) -> bool:
    """La respuesta es la frase fija de abstención del prompt (se admiten comillas, mayúsculas y puntuación)."""
    if not answer:
        return False
    s = re.sub(r"\s+", " ", answer.strip().strip('"\'“”*').lower())
    return s.startswith(ABSTENTION_PREFIX)


def latest_generation(raw_dir: Path) -> dict[tuple[str, str, str], dict]:
    """Último registro de cada (generador, configuración, pregunta) de los archivos `raw/<generador>.jsonl`."""
    out = {}
    for f in sorted(Path(raw_dir).glob("*.jsonl")):
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            out[(r["model_key"], r["config"], r["qid"])] = r
    return out
