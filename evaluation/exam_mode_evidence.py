"""
exam_mode_evidence — evidence 关键证据模式
v2: 支持采样参数、thinking、完整 API 返回存储
"""
from __future__ import annotations

from typing import Any

import httpx

from exam_adapter_enhance import build_evidence_input, format_question
from answer_parser import parse_answer as _parse_answer, chat_completion as _chat


def run_one(client: httpx.Client, model: str, case: dict,
            sampling_params: dict | None = None,
            thinking: bool | None = None,
            model_cfg: dict | None = None) -> dict[str, Any]:
    """对一道题执行 evidence 模式评测。"""
    ehr_text = build_evidence_input(case)
    question = format_question(case)

    system = (
        "你是资深产科主治医师。以下是从患者电子病历中提取的**关键临床证据**。\n"
        "这些证据由另一位医师审阅病历后提炼，涵盖了与题目相关的核心信息。\n"
        "请仅根据这些证据与题目作答。\n"
        "输出必须是**单行 JSON 对象**，不要有 markdown 代码块，键为："
        'chosen_option（字符串 "A"|"B"|"C"|"D"）、reasoning（简短中文理由）。'
    )
    user = f"## 关键临床证据\n{ehr_text}\n\n## 题目\n{question}\n\n请输出 JSON。"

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
        "evidence_count": len(case.get("support_evidence", [])),
        "_raw_api_response": data,
    }
