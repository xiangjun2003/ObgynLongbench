"""
exam_mode_agent — Agent baseline

Agent 仅有 3 个通用工具（get_overview + search_ehr + submit_answer），
通过多轮迭代检索与推理回答问题。

- Agent: 3 个通用工具，依赖 Agent 自行构造查询并从检索结果中推理
"""
from __future__ import annotations

import json
import time
from typing import Any

import httpx

from ehr_rag_index import build_retriever, EHRRetriever
from exam_adapter_base import format_question
from answer_parser import (
    apply_thinking_chat_template_kwargs,
    chat_completions_post_path,
    parse_answer as _parse_answer,
)

# ── 工具定义 ────────────────────────────────────────────────────────

SUBMIT_ANSWER_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "submit_answer",
        "description": "提交最终单选题答案及推理过程。",
        "parameters": {
            "type": "object",
            "properties": {
                "chosen_option": {
                    "type": "string",
                    "enum": ["A", "B", "C", "D"],
                    "description": "选择的答案选项字母",
                },
                "reasoning": {
                    "type": "string",
                    "description": "推理过程，需引用关键证据",
                },
            },
            "required": ["chosen_option", "reasoning"],
        },
    },
}

SEARCH_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "search_ehr",
        "description": (
            "在患者完整病历中进行语义搜索，返回与查询最相关的病历片段。"
            "每次返回最多 top_k 条结果。可多次调用以不同关键词搜索。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索查询（自然语言），例如'血红蛋白化验结果'、'妊娠期糖尿病诊断'",
                },
                "top_k": {
                    "type": "integer",
                    "description": "返回结果数量，默认5，最大10",
                },
            },
            "required": ["query"],
        },
    },
}

OVERVIEW_TOOL: dict = {
    "type": "function",
    "function": {
        "name": "get_overview",
        "description": "获取患者的基本人口学信息和病历统计摘要。",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}

ALL_TOOLS = [OVERVIEW_TOOL, SEARCH_TOOL, SUBMIT_ANSWER_TOOL]


# ── 工具执行 ────────────────────────────────────────────────────────

def _exec_tool(tool_name: str, args: dict,
               retriever: EHRRetriever) -> str:

    if tool_name == "get_overview":
        extra = f"\n病历总天数: {len(retriever.chunks)}天的记录"
        total_events = sum(c["event_count"] for c in retriever.chunks)
        extra += f"\n总事件数: {total_events}"
        if retriever.chunks:
            first_day = retriever.chunks[0]["day"]
            last_day = retriever.chunks[-1]["day"]
            first_ga = retriever.chunks[0].get("ga", "")
            last_ga = retriever.chunks[-1].get("ga", "")
            extra += f"\n记录时间范围: {first_day}({first_ga}) ~ {last_day}({last_ga})"
        return retriever.demographics + extra

    if tool_name == "search_ehr":
        query = args.get("query", "")
        top_k = min(args.get("top_k", 5), 10)
        if not query:
            return "请提供搜索查询"

        results = retriever.retrieve(query, top_k=top_k)
        if not results:
            return f"未找到与「{query}」相关的病历记录"

        lines = [f"搜索「{query}」找到{len(results)}条相关记录:"]
        for i, chunk in enumerate(results, 1):
            lines.append(f"\n{i}. {chunk['text']}")
        return "\n".join(lines)

    if tool_name == "submit_answer":
        return json.dumps(args, ensure_ascii=False)

    return f"未知工具: {tool_name}"


# ── API 调用 ────────────────────────────────────────────────────────

def _chat(client: httpx.Client, model: str, messages: list[dict],
          tools: list[dict], max_tokens: int = 4096,
          sampling_params: dict | None = None,
          thinking: bool | None = None,
          model_cfg: dict | None = None) -> dict:
    payload: dict = {"model": model, "messages": messages, "tools": tools,
               "tool_choice": "auto", "max_tokens": max_tokens}
    if sampling_params:
        payload.update(sampling_params)
    apply_thinking_chat_template_kwargs(payload, thinking, model_cfg)
    last_exc = None
    for attempt in range(3):
        try:
            resp = client.post(chat_completions_post_path(client), json=payload)
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPStatusError, httpx.TimeoutException,
                httpx.ConnectError, httpx.RemoteProtocolError) as e:
            last_exc = e
            if isinstance(e, httpx.HTTPStatusError):
                code = int(e.response.status_code) if e.response else 500
                if code == 400:
                    err_text = str(e.response.text)
                    if "chat_template_kwargs" in err_text:
                        payload.pop("chat_template_kwargs", None)
                        if thinking is not None:
                            payload["enable_thinking"] = thinking
                        continue
                    if "enable_thinking" in err_text:
                        payload.pop("enable_thinking", None)
                        payload.pop("chat_template_kwargs", None)
                        continue
                if code < 500:
                    raise
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
    raise last_exc  # type: ignore


# ── 主函数 ────────────────────────────────────────────────────────

def run_one(client: httpx.Client, model: str, case: dict,
            *, max_turns: int = 20,
            sampling_params: dict | None = None,
            thinking: bool | None = None,
            model_cfg: dict | None = None,
            max_chars: int = 0) -> dict[str, Any]:
    retriever = build_retriever(case)
    pid = case["patient_id"]
    question = format_question(case)
    cutoff = case["cutoff"]
    tool_result_limit = (
        max(2000, (max_chars - 2000) // max_turns - 500)
        if max_chars > 0 else 16_000
    )

    _kw = dict(sampling_params=sampling_params, thinking=thinking, model_cfg=model_cfg)

    system = (
        "你是一位临床医师，需要回答一道基于患者电子病历的单选题。\n"
        "你可以使用以下工具查阅病历：\n"
        "- get_overview: 获取患者基本信息\n"
        "- search_ehr: 按关键词搜索病历片段（可多次调用不同关键词）\n"
        "- submit_answer: 提交最终答案\n\n"
        f"注意：仅可使用截至 {cutoff}（含）之前的记录。\n"
        "请先了解患者概况，再根据题目需要搜索相关信息，最后调用 submit_answer 提交答案。"
    )
    user_msg = f"{question}\n\n请先调用 get_overview 了解患者基本情况。"

    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]
    tool_calls_log: list[dict] = []
    acc_input = acc_output = 0

    for turn in range(max_turns):
        try:
            data = _chat(client, model, messages, ALL_TOOLS, **_kw)
        except Exception as exc:
            return {
                "chosen_option": "",
                "error": f"api_error_turn{turn}: {exc}",
                "tool_calls_log": tool_calls_log,
                "turns": turn,
                "tokens": {"input": acc_input, "output": acc_output,
                           "total": acc_input + acc_output},
            }

        u = data.get("usage") or {}
        acc_input += int(u.get("prompt_tokens") or 0)
        acc_output += int(u.get("completion_tokens") or 0)

        choice = data["choices"][0]
        msg = choice["message"]
        finish_reason = choice.get("finish_reason", "")

        if not msg.get("tool_calls"):
            content = msg.get("content") or ""
            messages.append({"role": "assistant", "content": content})
            if finish_reason == "stop" and turn > 0:
                messages.append({
                    "role": "user",
                    "content": "请调用 submit_answer 提交最终答案。",
                })
            continue

        messages.append(msg)
        for tc in msg["tool_calls"]:
            fn_name = tc["function"]["name"]
            try:
                fn_args = json.loads(tc["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                fn_args = {}

            tool_calls_log.append({"turn": turn, "tool": fn_name, "args": fn_args})

            if fn_name == "submit_answer":
                opt = str(fn_args.get("chosen_option", "")).upper().strip()
                if opt not in {"A", "B", "C", "D"}:
                    opt = ""
                return {
                    "chosen_option": opt,
                    "reasoning": str(fn_args.get("reasoning", "")),
                    "tool_calls_log": tool_calls_log,
                    "turns": turn + 1,
                    "tokens": {"input": acc_input, "output": acc_output,
                               "total": acc_input + acc_output},
                }

            tool_result = _exec_tool(fn_name, fn_args, retriever)
            if len(tool_result) > tool_result_limit:
                tool_result = tool_result[:tool_result_limit] + "\n\n[输出过长已截断]"

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": tool_result,
            })

    # 超出最大轮次，强制提交
    messages.append({
        "role": "user",
        "content": f"你已使用了 {max_turns} 轮。**必须立即调用 submit_answer**。",
    })
    try:
        data = _chat(client, model, messages, ALL_TOOLS, **_kw)
        u2 = data.get("usage") or {}
        acc_input += int(u2.get("prompt_tokens") or 0)
        acc_output += int(u2.get("completion_tokens") or 0)
        msg2 = data["choices"][0]["message"]
        for tc in (msg2.get("tool_calls") or []):
            if tc["function"]["name"] == "submit_answer":
                fa = json.loads(tc["function"]["arguments"] or "{}")
                opt = str(fa.get("chosen_option", "")).upper().strip()
                if opt in {"A", "B", "C", "D"}:
                    return {
                        "chosen_option": opt,
                        "reasoning": str(fa.get("reasoning", "")),
                        "tool_calls_log": tool_calls_log,
                        "turns": max_turns + 1,
                        "tokens": {"input": acc_input, "output": acc_output,
                                   "total": acc_input + acc_output},
                        "forced_submit": True,
                    }
    except Exception:
        pass

    return {
        "chosen_option": "",
        "error": f"no_submit_within_{max_turns}",
        "tool_calls_log": tool_calls_log,
        "turns": max_turns,
        "tokens": {"input": acc_input, "output": acc_output,
                   "total": acc_input + acc_output},
    }
