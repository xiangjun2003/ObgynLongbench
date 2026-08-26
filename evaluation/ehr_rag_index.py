"""
ehr_rag_index — EHR 分块 / 检索基础设施

将患者 EHR 事件按日期分块，支持 embedding 语义检索（通过 embedding_server）和 BM25 关键词匹配。

Embedding 检索流程:
  1. 预计算: python precompute_embeddings.py
  2. 启动服务: python embedding_server.py --port 8901
  3. 设置环境变量: EMBEDDING_SERVER_URL=http://localhost:8901
  4. 调用 retrieve() 自动 server→BM25 回退
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from typing import Any

import httpx

from ehr_narrativizer import (
    _collect_events,
    _format_dx_sentence,
    _format_labs_sentence,
    _format_meds_sentence,
    _format_notes_sentence,
    _format_procedures_sentence,
    _format_vitals_sentence,
    _ga_str,
)


def _bm25_score(query_tokens: set[str], doc_tokens: list[str],
                avg_dl: float, k1: float = 1.5, b: float = 0.75) -> float:
    dl = len(doc_tokens)
    score = 0.0
    tf_map: dict[str, int] = {}
    for t in doc_tokens:
        tf_map[t] = tf_map.get(t, 0) + 1
    for qt in query_tokens:
        tf = tf_map.get(qt, 0)
        if tf == 0:
            continue
        numerator = tf * (k1 + 1)
        denominator = tf + k1 * (1 - b + b * dl / max(avg_dl, 1))
        score += numerator / denominator
    return score


def _tokenize_chinese(text: str) -> list[str]:
    """简易中文分词：按标点/空格切分 + 2-gram。"""
    text = text.lower()
    segments = re.split(r'[\s,;，；。、：:！!？?\[\]【】（）()\-|/]+', text)
    tokens = []
    for seg in segments:
        if not seg:
            continue
        if re.match(r'^[a-zA-Z0-9]+$', seg):
            tokens.append(seg)
        else:
            tokens.append(seg)
            for i in range(len(seg) - 1):
                tokens.append(seg[i:i + 2])
    return tokens


# ── 分块 ────────────────────────────────────────────────────────────

_FORMAT_FN = {
    "vital": _format_vitals_sentence,
    "lab": _format_labs_sentence,
    "dx": _format_dx_sentence,
    "med": _format_meds_sentence,
    "procedure": _format_procedures_sentence,
    "note": _format_notes_sentence,
}
_ETYPE_ORDER = ("vital", "lab", "dx", "med", "procedure", "note")


def chunk_ehr_by_day(case: dict, max_chunk_chars: int = 10000) -> list[dict]:
    """将 EHR 按天聚合，再按 max_chunk_chars 拆分 / 合并为 chunk 列表。

    流程:
      1. 按天聚合事件，每个事件类型独立格式化为一段文本 (segment)
      2. 同一天内的 segment 拼接；若超过 max_chunk_chars 则在 segment
         边界拆分成多条 chunk
      3. 相邻天的小 chunk 合并，直到接近 max_chunk_chars

    Returns:
        list of {"day": str, "ga": str, "text": str, "event_count": int}
    """
    ehr = case["ehr"]
    all_events = _collect_events(ehr)

    by_day: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for di, t, etype, e in all_events:
        day = t[:10] if t and len(t) >= 10 else f"day_{di}"
        by_day[day][etype].append(e)

    raw_segments: list[dict] = []
    for day in sorted(by_day.keys()):
        events_by_type = by_day[day]
        first_event = None
        for evts in events_by_type.values():
            if evts:
                first_event = evts[0]
                break
        ga = _ga_str(first_event.get("ga_days")) if first_event else ""

        for etype in _ETYPE_ORDER:
            evts = events_by_type.get(etype, [])
            if not evts:
                continue
            fmt = _FORMAT_FN[etype]
            s = fmt(evts)
            if not s:
                continue
            if len(s) <= max_chunk_chars:
                raw_segments.append({
                    "day": day, "ga": ga, "text": s,
                    "event_count": len(evts),
                })
            else:
                n_splits = max(2, -(-len(s) // max_chunk_chars))
                batch_size = max(1, len(evts) // n_splits)
                for start in range(0, len(evts), batch_size):
                    batch = evts[start:start + batch_size]
                    batch_text = fmt(batch)
                    if not batch_text:
                        continue
                    raw_segments.append({
                        "day": day, "ga": ga, "text": batch_text,
                        "event_count": len(batch),
                    })

    if not raw_segments:
        return []

    merged: list[dict] = []
    cur_day = raw_segments[0]["day"]
    cur_ga = raw_segments[0]["ga"]
    cur_texts: list[str] = []
    cur_ec = 0
    cur_len = 0

    def _header(day: str, ga: str) -> str:
        label = day if not day.startswith("day_") else ""
        return f"[{(label + ' ' + ga).strip()}] "

    def _flush():
        nonlocal cur_texts, cur_ec, cur_len
        if not cur_texts:
            return
        merged.append({
            "day": cur_day,
            "ga": cur_ga,
            "text": _header(cur_day, cur_ga) + " ".join(cur_texts),
            "event_count": cur_ec,
        })
        cur_texts = []
        cur_ec = 0
        cur_len = 0

    header_len = len(_header(cur_day, cur_ga))
    cur_len = header_len

    for seg in raw_segments:
        seg_len = len(seg["text"])
        new_day = seg["day"] != cur_day

        if new_day:
            _flush()
            cur_day = seg["day"]
            cur_ga = seg["ga"]
            header_len = len(_header(cur_day, cur_ga))
            cur_len = header_len

        if cur_len + seg_len + 1 > max_chunk_chars and cur_texts:
            _flush()
            cur_day = seg["day"]
            cur_ga = seg["ga"]
            header_len = len(_header(cur_day, cur_ga))
            cur_len = header_len

        cur_texts.append(seg["text"])
        cur_ec += seg["event_count"]
        cur_len += seg_len + 1

    _flush()

    return merged


# ── 检索 ────────────────────────────────────────────────────────────

class EHRRetriever:
    """EHR 检索器：embedding 通过 server，BM25 本地计算。

    检索优先级:
      1. 调用 embedding_server（需设置 EMBEDDING_SERVER_URL）
      2. 若 server 不可用 / exam 未缓存 → 回退到 BM25
    """

    def __init__(self, chunks: list[dict], demographics: str = "",
                 exam_id: str = ""):
        self.chunks = chunks
        self.demographics = demographics
        self.exam_id = exam_id
        self._bm25_tokens: list[list[str]] | None = None

    def _ensure_bm25(self):
        if self._bm25_tokens is None:
            self._bm25_tokens = [_tokenize_chinese(c["text"]) for c in self.chunks]

    # ── Server 检索 ────────────────────────────────────────────

    def _retrieve_from_server(self, query: str, top_k: int = 10,
                              recency_alpha: float = 0.0) -> list[dict] | None:
        """调用 embedding_server 检索。成功返回 chunks，失败返回 None。"""
        server_url = os.environ.get("EMBEDDING_SERVER_URL", "").rstrip("/")
        if not server_url or not self.exam_id:
            return None
        try:
            resp = httpx.post(
                f"{server_url}/retrieve",
                json={
                    "exam_id": self.exam_id,
                    "query": query,
                    "top_k": top_k,
                    "recency_alpha": recency_alpha,
                },
                timeout=30,
            )
            if resp.status_code == 200:
                return resp.json()["chunks"]
            return None
        except Exception:
            return None

    # ── BM25 检索 ────────────────────────────────────────────

    def retrieve_bm25(self, query: str, top_k: int = 10) -> list[dict]:
        """BM25 关键词匹配检索。"""
        self._ensure_bm25()
        query_tokens = set(_tokenize_chinese(query))
        avg_dl = sum(len(t) for t in self._bm25_tokens) / max(len(self._bm25_tokens), 1)

        scored = []
        for i, chunk in enumerate(self.chunks):
            score = _bm25_score(query_tokens, self._bm25_tokens[i], avg_dl)
            scored.append((score, i, chunk))

        scored.sort(key=lambda x: -x[0])
        return [item[2] for item in scored[:top_k]]

    def retrieve_bm25_recency(self, query: str, top_k: int = 10,
                              alpha: float = 0.3) -> list[dict]:
        """BM25 检索 + 日期加权。"""
        self._ensure_bm25()
        query_tokens = set(_tokenize_chinese(query))
        avg_dl = sum(len(t) for t in self._bm25_tokens) / max(len(self._bm25_tokens), 1)
        weights = self._recency_weights(alpha)

        scored = []
        for i, chunk in enumerate(self.chunks):
            score = _bm25_score(query_tokens, self._bm25_tokens[i], avg_dl)
            scored.append((score * weights[i], i, chunk))

        scored.sort(key=lambda x: -x[0])
        return [item[2] for item in scored[:top_k]]

    # ── 日期加权 ────────────────────────────────────────────

    def _recency_weights(self, alpha: float = 0.3) -> list[float]:
        """线性日期权重：最旧 chunk 权重 1.0，最新 chunk 权重 1+alpha。"""
        n = len(self.chunks)
        if n <= 1:
            return [1.0] * n
        return [1.0 + alpha * (i / (n - 1)) for i in range(n)]

    # ── 统一接口 ────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 10, **kwargs) -> list[dict]:
        """自动选择检索方式：server embedding → BM25 回退。

        保留 **kwargs 以兼容旧调用签名 (embed_client, embed_model 等)。
        """
        result = self._retrieve_from_server(query, top_k)
        if result is not None:
            return result
        return self.retrieve_bm25(query, top_k)

    def retrieve_with_recency(self, query: str, top_k: int = 10,
                              alpha: float = 0.3, **kwargs) -> list[dict]:
        """带日期加权的检索：server embedding → BM25 回退。"""
        result = self._retrieve_from_server(query, top_k,
                                            recency_alpha=alpha)
        if result is not None:
            return result
        return self.retrieve_bm25_recency(query, top_k, alpha)


def build_retriever(case: dict) -> EHRRetriever:
    """为一个 case 构建 EHRRetriever。"""
    ehr = case["ehr"]
    pid = ehr.get("patient_id", "?")
    age = ehr.get("maternal_age", "?")
    g = ehr.get("gravidity", "?")
    p = ehr.get("parity", "?")
    bmi = ehr.get("bmi") or "未知"
    demo = f"患者ID: {pid}，{age}岁，孕{g}产{p}，BMI {bmi}，截止日期: {case['cutoff']}"

    chunks = chunk_ehr_by_day(case)
    exam_id = case.get("exam_id", "")
    return EHRRetriever(chunks, demographics=demo, exam_id=exam_id)
