"""
precompute_embeddings — 预计算所有 exam 的 chunk embeddings

用法:
  python precompute_embeddings.py \
      --model text-embedding-3-small \
      --batch-size 64 \
      --workers 8 \
      --output output/embedding_cache.pkl

产出:
  {exam_id: {"chunks": [...], "embeddings": np.ndarray, "demographics": str}}
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import numpy as np
from tqdm import tqdm

from exam_adapter_enhance import load_all_cases
from ehr_rag_index import chunk_ehr_by_day


def _make_embed_client() -> httpx.Client:
    base = (os.environ.get("EMBEDDING_BASE_URL")
            or os.environ.get("LLM_BASE_URL", "")).rstrip("/")
    key = (os.environ.get("EMBEDDING_API_KEY")
           or os.environ.get("LLM_API_KEY", ""))
    if not base:
        raise RuntimeError("请设置 EMBEDDING_BASE_URL 或 LLM_BASE_URL")
    if base.endswith("/v1"):
        base = base[:-3]
    return httpx.Client(
        base_url=base,
        headers={"Authorization": f"Bearer {key}"},
        timeout=120,
    )


def _get_embeddings_batch(client: httpx.Client, texts: list[str],
                          model: str, max_retries: int = 3) -> list[list[float]]:
    for attempt in range(max_retries):
        try:
            resp = client.post("/v1/embeddings",
                               json={"model": model, "input": texts})
            resp.raise_for_status()
            data = resp.json()
            return [item["embedding"]
                    for item in sorted(data["data"], key=lambda x: x["index"])]
        except Exception:
            if attempt < max_retries - 1:
                time.sleep(2 * (attempt + 1))
            else:
                raise


def _build_demographics(case: dict) -> str:
    ehr = case["ehr"]
    pid = ehr.get("patient_id", "?")
    age = ehr.get("maternal_age", "?")
    g = ehr.get("gravidity", "?")
    p = ehr.get("parity", "?")
    bmi = ehr.get("bmi") or "未知"
    return f"患者ID: {pid}，{age}岁，孕{g}产{p}，BMI {bmi}，截止日期: {case['cutoff']}"


def precompute(model: str = "text-embedding-3-small",
               batch_size: int = 64,
               workers: int = 8,
               output_path: str = "",
               max_retries: int = 3) -> str:
    cases = load_all_cases()
    print(f"加载 {len(cases)} 道题")

    if not output_path:
        out_dir = Path(__file__).resolve().parent / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        output_path = str(out_dir / "embedding_cache.pkl")

    existing: dict = {}
    if os.path.exists(output_path):
        with open(output_path, "rb") as f:
            existing = pickle.load(f)
        print(f"已有缓存: {len(existing)} 条，增量计算")

    to_compute: list[tuple[str, list[dict], str]] = []
    for c in cases:
        eid = c["exam_id"]
        if eid in existing:
            continue
        chunks = chunk_ehr_by_day(c)
        demo = _build_demographics(c)
        if not chunks:
            existing[eid] = {
                "chunks": [],
                "embeddings": np.zeros((0, 0), dtype=np.float32),
                "demographics": demo,
            }
            continue
        to_compute.append((eid, chunks, demo))

    if not to_compute:
        print("所有 exam 已在缓存中，无需计算")
        return output_path

    all_texts: list[str] = []
    index_map: list[tuple[str, int]] = []
    for eid, chunks, _ in to_compute:
        for i, chunk in enumerate(chunks):
            all_texts.append(chunk["text"])
            index_map.append((eid, i))

    total_chunks = len(all_texts)
    total_batches = (total_chunks + batch_size - 1) // batch_size
    print(f"待计算: {len(to_compute)} 个 exam, {total_chunks} 个 chunks")
    print(f"批大小: {batch_size}, 并发: {workers}, 模型: {model}")

    batches = [(i, all_texts[i * batch_size:(i + 1) * batch_size])
               for i in range(total_batches)]
    all_embeddings: list[list[float] | None] = [None] * total_chunks

    client = _make_embed_client()
    t0 = time.time()

    def _process(batch_info):
        idx, texts = batch_info
        embs = _get_embeddings_batch(client, texts, model,
                                     max_retries=max_retries)
        return idx, embs

    pbar = tqdm(total=total_chunks, desc="Embedding", unit="chunk")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_process, b): b[0] for b in batches}
        for fut in as_completed(futures):
            batch_idx, embs = fut.result()
            start = batch_idx * batch_size
            for j, emb in enumerate(embs):
                all_embeddings[start + j] = emb
            pbar.update(len(embs))
    pbar.close()
    client.close()

    exam_meta: dict[str, tuple[list[dict], str]] = {
        eid: (chunks, demo) for eid, chunks, demo in to_compute
    }
    exam_emb_map: dict[str, list] = {
        eid: [None] * len(chunks) for eid, chunks, _ in to_compute
    }

    for global_idx, (eid, chunk_idx) in enumerate(index_map):
        exam_emb_map[eid][chunk_idx] = all_embeddings[global_idx]

    for eid in exam_emb_map:
        chunks, demo = exam_meta[eid]
        existing[eid] = {
            "chunks": chunks,
            "embeddings": np.array(exam_emb_map[eid], dtype=np.float32),
            "demographics": demo,
        }

    with open(output_path, "wb") as f:
        pickle.dump(existing, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_mb = os.path.getsize(output_path) / 1024 / 1024
    elapsed = time.time() - t0
    print(f"完成: {len(existing)} 个 exam 已缓存")
    print(f"保存至: {output_path} ({size_mb:.1f} MB)")
    print(f"耗时: {elapsed:.1f}s")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="预计算 EHR chunk embeddings")
    parser.add_argument("--model", default="text-embedding-3-small",
                        help="Embedding 模型名 (default: text-embedding-3-small)")
    parser.add_argument("--batch-size", type=int, default=64,
                        help="每批发送的 chunk 数 (default: 64)")
    parser.add_argument("--workers", type=int, default=8,
                        help="并发线程数 (default: 8)")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="单批最大重试次数 (default: 3)")
    parser.add_argument("--output", default="",
                        help="输出文件路径 (default: output/embedding_cache.pkl)")
    args = parser.parse_args()
    precompute(
        model=args.model,
        batch_size=args.batch_size,
        workers=args.workers,
        output_path=args.output,
        max_retries=args.max_retries,
    )
