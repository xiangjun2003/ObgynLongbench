"""
embedding_server — 高并发 EHR embedding 检索服务

启动:
  python embedding_server.py --port 8901 --cache output/embedding_cache.pkl

生产部署 (gunicorn 多 worker):
  gunicorn embedding_server:app -w 4 -b 0.0.0.0:8901 --timeout 120

API:
  POST /retrieve  — embedding 检索（支持 recency 加权）
  GET  /info      — 缓存状态
  GET  /health    — 健康检查
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from pathlib import Path

import httpx
import numpy as np
from flask import Flask, jsonify, request

app = Flask(__name__)

_cache: dict = {}
_embed_client: httpx.Client | None = None
_embed_model: str = "text-embedding-3-small"


def _init_cache(cache_path: str):
    global _cache
    t0 = time.time()
    with open(cache_path, "rb") as f:
        _cache = pickle.load(f)
    elapsed = time.time() - t0
    total_chunks = sum(len(v["chunks"]) for v in _cache.values())
    print(f"[embedding_server] 缓存加载完成: {len(_cache)} exams, "
          f"{total_chunks} chunks, 耗时 {elapsed:.1f}s")


def _init_embed_client():
    global _embed_client
    base = (os.environ.get("EMBEDDING_BASE_URL")
            or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
    key = (os.environ.get("EMBEDDING_API_KEY")
           or os.environ.get("LLM_API_KEY", ""))
    if not base:
        print("[embedding_server] 警告: 未设置 EMBEDDING_BASE_URL，"
              "query embedding 将不可用")
        return
    if base.endswith("/v1"):
        base = base[:-3]
    _embed_client = httpx.Client(
        base_url=base,
        headers={"Authorization": f"Bearer {key}"},
        timeout=60,
    )
    print(f"[embedding_server] Embedding API: {base}")


def _get_query_embedding(query: str) -> list[float] | None:
    if _embed_client is None:
        return None
    try:
        resp = _embed_client.post("/v1/embeddings", json={
            "model": _embed_model,
            "input": [query],
        })
        resp.raise_for_status()
        data = resp.json()
        return data["data"][0]["embedding"]
    except Exception:
        return None


def _cosine_sim_batch(q_emb: np.ndarray, doc_embs: np.ndarray) -> np.ndarray:
    """向量化余弦相似度，q_emb: (D,), doc_embs: (N, D) -> (N,)"""
    q_norm = np.linalg.norm(q_emb)
    if q_norm < 1e-12:
        return np.zeros(len(doc_embs))
    doc_norms = np.linalg.norm(doc_embs, axis=1)
    doc_norms = np.maximum(doc_norms, 1e-12)
    return doc_embs @ q_emb / (doc_norms * q_norm)


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "cached_exams": len(_cache)})


@app.route("/info", methods=["GET"])
def info():
    total_chunks = sum(len(v["chunks"]) for v in _cache.values())
    return jsonify({
        "cached_exams": len(_cache),
        "total_chunks": total_chunks,
        "embed_model": _embed_model,
        "embed_api_available": _embed_client is not None,
    })


@app.route("/retrieve", methods=["POST"])
def retrieve():
    body = request.get_json(force=True)
    exam_id = body.get("exam_id", "")
    query = body.get("query", "")
    top_k = int(body.get("top_k", 10))
    recency_alpha = float(body.get("recency_alpha", 0.0))

    if not exam_id or not query:
        return jsonify({"error": "missing exam_id or query"}), 400

    cached = _cache.get(exam_id)
    if cached is None:
        return jsonify({"error": "exam_not_found", "exam_id": exam_id}), 404

    chunks = cached["chunks"]
    embeddings = cached["embeddings"]
    demographics = cached.get("demographics", "")

    if not chunks or embeddings is None or len(embeddings) == 0:
        return jsonify({
            "chunks": [],
            "demographics": demographics,
            "total_chunks": 0,
            "method": "empty",
        })

    q_emb_raw = _get_query_embedding(query)
    if q_emb_raw is None:
        return jsonify({"error": "query_embedding_failed"}), 503

    q_emb = np.array(q_emb_raw, dtype=np.float32)
    scores = _cosine_sim_batch(q_emb, embeddings)

    if recency_alpha > 0 and len(chunks) > 1:
        n = len(chunks)
        weights = np.array([1.0 + recency_alpha * (i / (n - 1))
                            for i in range(n)], dtype=np.float32)
        scores = scores * weights

    top_indices = np.argsort(-scores)[:top_k]
    result_chunks = [chunks[int(i)] for i in top_indices]

    return jsonify({
        "chunks": result_chunks,
        "demographics": demographics,
        "total_chunks": len(chunks),
        "method": "embedding" + ("_recency" if recency_alpha > 0 else ""),
    })


def main():
    parser = argparse.ArgumentParser(description="EHR Embedding 检索服务")
    parser.add_argument("--port", type=int, default=8901,
                        help="服务端口 (default: 8901)")
    parser.add_argument("--host", default="0.0.0.0",
                        help="绑定地址 (default: 0.0.0.0)")
    parser.add_argument("--cache", default="",
                        help="缓存文件路径 (default: output/embedding_cache.pkl)")
    parser.add_argument("--embed-model", default="text-embedding-3-small",
                        help="Embedding 模型名 (default: text-embedding-3-small)")
    args = parser.parse_args()

    global _embed_model
    _embed_model = args.embed_model

    cache_path = args.cache or str(
        Path(__file__).resolve().parent / "output" / "embedding_cache.pkl")
    if not os.path.exists(cache_path):
        print(f"[ERROR] 缓存文件不存在: {cache_path}")
        print("请先运行 python precompute_embeddings.py")
        return

    _init_cache(cache_path)
    _init_embed_client()

    print(f"[embedding_server] 启动 http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
