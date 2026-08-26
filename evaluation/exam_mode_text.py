"""
exam_mode_text — text 全量 EHR 模式
v2: 支持采样参数、thinking、完整 API 返回存储
"""
from __future__ import annotations

from typing import Any

import httpx

from exam_adapter_base import build_text_input, format_question
from answer_parser import parse_answer as _parse_answer, chat_completion as _chat


def run_one(client: httpx.Client, model: str, case: dict,
            sampling_params: dict | None = None,
            thinking: bool | None = None,
            model_cfg: dict | None = None,
            max_chars: int = 1_000_000) -> dict[str, Any]:
    """对一道题执行 text 模式评测，返回结果 dict。"""
    ehr_text = build_text_input(case, max_chars=max_chars)
    question = format_question(case)

    system = (
        "你是资深产科主治医师。请仅根据给出的电子病历摘录与题目作答。\n"
        "输出必须是**单行 JSON 对象**，不要有 markdown 代码块，键为："
        'chosen_option（字符串 "A"|"B"|"C"|"D"）、reasoning（简短中文理由）。'
    )
    user = f"## 病历摘录\n{ehr_text}\n\n## 题目\n{question}\n\n请输出 JSON。"

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    # thinking 开启时给更大的 max_tokens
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
        # 完整 API 返回（存到单独文件用）
        "_raw_api_response": data,
    }
