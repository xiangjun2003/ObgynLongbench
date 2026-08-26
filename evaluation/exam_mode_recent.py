"""
exam_mode_recent — recent7d / recent1d 模式
v2: 支持采样参数、thinking、完整 API 返回存储
"""
from __future__ import annotations

from typing import Any

import httpx

from exam_adapter_base import build_recent_input, format_question
from answer_parser import parse_answer as _parse_answer, chat_completion as _chat


def run_one(client: httpx.Client, model: str, case: dict,
            *, window_days: int = 7,
            sampling_params: dict | None = None,
            thinking: bool | None = None,
            model_cfg: dict | None = None,
            max_chars: int = 1_000_000) -> dict[str, Any]:
    """对一道题执行 recent 模式评测。"""
    ehr_text = build_recent_input(case, window_days=window_days, max_chars=max_chars)
    question = format_question(case)

    system = (
        f"你是资深产科主治医师。以下是患者的基础信息和**最近{window_days}天的电子病历事件**。\n"
        "更早的病历记录已省略，请仅根据提供的信息与题目作答。\n"
        "输出必须是**单行 JSON 对象**，不要有 markdown 代码块，键为："
        'chosen_option（字符串 "A"|"B"|"C"|"D"）、reasoning（简短中文理由）。'
    )
    user = f"## 病历摘录\n{ehr_text}\n\n## 题目\n{question}\n\n请输出 JSON。"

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
        "reasoning": reasoning,
        "tokens": {
            "input": int(u.get("prompt_tokens") or 0),
            "output": int(u.get("completion_tokens") or 0),
            "total": int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0),
        },
        "ehr_chars": len(ehr_text),
        "window_days": window_days,
        "_raw_api_response": data,
    }
