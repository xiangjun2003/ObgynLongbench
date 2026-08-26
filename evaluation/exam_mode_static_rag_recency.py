"""
exam_mode_static_rag_recency — Static RAG + 日期加权

在 static_rag 基础上对检索结果施加日期权重：近期记录得分乘以更高权重。
权重线性递增：最旧 chunk 权重 1.0，最新 chunk 权重 1+alpha (默认 1.3)。
"""
from __future__ import annotations

from typing import Any

import httpx

from ehr_rag_index import build_retriever
from exam_adapter_base import format_question
from answer_parser import parse_answer as _parse_answer, chat_completion as _chat


def run_one(client: httpx.Client, model: str, case: dict,
            *, top_k: int = 10, recency_alpha: float = 0.3,
            sampling_params: dict | None = None,
            thinking: bool | None = None,
            model_cfg: dict | None = None,
            max_chars: int = 0) -> dict[str, Any]:
    retriever = build_retriever(case)
    question_stem = case["question_stem"]
    question = format_question(case)

    retrieved = retriever.retrieve_with_recency(
        question_stem, top_k=top_k, alpha=recency_alpha)

    context_parts = [f"## 患者基本信息\n{retriever.demographics}\n"]
    context_parts.append(f"## 检索到的相关病历片段（共{len(retrieved)}条，按相关性排序）\n")
    for i, chunk in enumerate(retrieved, 1):
        context_parts.append(f"{i}. {chunk['text']}")

    ehr_text = "\n".join(context_parts)
    if max_chars > 0 and len(ehr_text) > max_chars:
        ehr_text = ehr_text[:max_chars] + "\n\n[... 检索内容过长已截断 ...]"

    system = (
        "你是资深产科主治医师。以下是通过检索系统从患者完整病历中检索出的**与题目最相关的病历片段**。\n"
        "完整病历可能包含更多信息，但以下是检索系统认为最相关的内容。\n"
        "请根据提供的信息回答题目。如果检索到的信息不足以确定答案，请基于已有信息做出最佳判断。\n"
        "输出必须是**单行 JSON 对象**，不要有 markdown 代码块，键为："
        'chosen_option（字符串 "A"|"B"|"C"|"D"）、reasoning（简短中文理由）。'
    )
    user = f"{ehr_text}\n\n## 题目\n{question}\n\n请输出 JSON。"

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    max_tokens = 32768 if thinking else 8192

    try:
        data = _chat(client, model, messages, max_tokens=max_tokens,
                     sampling_params=sampling_params, thinking=thinking,
                     model_cfg=model_cfg)
    except Exception as exc:
        return {
            "chosen_option": "",
            "error": f"{type(exc).__name__}: {exc}",
            "tokens": {"input": 0, "output": 0, "total": 0},
        }

    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning_content = msg.get("reasoning_content") or ""
    letter, reasoning = _parse_answer(content, reasoning_content)

    u = data.get("usage") or {}
    return {
        "chosen_option": letter,
        "reasoning": reasoning[:4000],
        "tokens": {
            "input": int(u.get("prompt_tokens") or 0),
            "output": int(u.get("completion_tokens") or 0),
            "total": int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0),
        },
        "ehr_chars": len(ehr_text),
        "retrieved_chunks": len(retrieved),
        "total_chunks": len(retriever.chunks),
        "retrieval_method": "embedding" if any(
            c.get("text") for c in retrieved
        ) else "bm25",
        "_raw_api_response": data,
    }
