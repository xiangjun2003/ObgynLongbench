"""
exam_mode_rolling — 滚动摘要模式

将 EHR 按 7 天分段，依次调用 chat_completion：
  1. 每段新开独立对话，带上前一段的累积摘要 + 当前 7 天完整 EHR
  2. LLM 输出更新后的累积摘要（关键个人信息、重要指标、异常指标）
  3. 最后一段带上题目，输出与 text 模式一致的 JSON
  4. 单段过长时使用 text 模式的 head+tail 截断逻辑
"""
from __future__ import annotations

from typing import Any

import httpx

from exam_adapter_base import _collect_events, _fmt_event, _patient_overview, format_question
from answer_parser import parse_answer as _parse_answer, chat_completion_with_request as _chat_req


def _split_events_by_week(case: dict, window_days: int = 7
                          ) -> list[list[tuple[int, str, str, dict]]]:
    """将事件按固定天数窗口分组，返回按时间顺序排列的窗口列表。"""
    ehr = case["ehr"]
    all_events = _collect_events(ehr)
    if not all_events:
        return []

    min_day = all_events[0][0]
    windows: list[list] = []
    current: list = []
    window_start = min_day

    for di, t, etype, e in all_events:
        while di >= window_start + window_days:
            if current:
                windows.append(current)
                current = []
            window_start += window_days
        current.append((di, t, etype, e))

    if current:
        windows.append(current)
    return windows


def _build_window_text(events: list[tuple[int, str, str, dict]],
                       max_chars: int = 80_000) -> str:
    """为一个时间窗口的事件构建纯文本，过长时 head+tail 截断。"""
    lines = [f"{_fmt_event(e)} | event_type={etype}" for _, _, etype, e in events]
    body = "\n".join(lines)

    if max_chars > 0 and len(body) > max_chars:
        trunc_note = "\n\n[... 中间部分已省略，保留最近事件 ...]\n\n"
        avail = max_chars - len(trunc_note)
        tail_len = min(len(body), avail * 2 // 3)
        head_len = avail - tail_len
        body = body[:head_len] + trunc_note + body[-tail_len:]

    return body


def _window_date_range(events: list[tuple[int, str, str, dict]]) -> str:
    """返回窗口的日期范围描述。"""
    dates = [e[1][:10] for e in events if e[1] and len(e[1]) >= 10]
    if dates:
        return f"{min(dates)} ~ {max(dates)}"
    days = [e[0] for e in events]
    return f"day {min(days)} ~ {max(days)}"


_SUMMARIZE_SYSTEM = (
    "你是资深产科主治医师，正在分段阅读一位患者的电子病历。\n"
    "请根据【上次摘要】和【本段新增病历】，输出更新后的**累积摘要**，包含：\n"
    "1. 关键个人信息（年龄、孕产次、BMI、重要病史等）\n"
    "2. 重要临床指标及趋势（如血压、血糖、体重、实验室检查等）\n"
    "3. 异常指标与已确诊/疑似诊断\n"
    "4. 当前用药与重要操作\n"
    "摘要应简洁完整，不要遗漏之前已记录的重要信息。"
)

_FINAL_SYSTEM = (
    "你是资深产科主治医师。你已经分段阅读了患者的全部病历，"
    "下面是之前段落的累积摘要和最后一段新增病历。\n"
    "请根据所有信息回答题目。\n"
    "输出必须是**单行 JSON 对象**，不要有 markdown 代码块，键为："
    'chosen_option（字符串 "A"|"B"|"C"|"D"）、reasoning（简短中文理由）。'
)


def run_one(client: httpx.Client, model: str, case: dict,
            *,
            sampling_params: dict | None = None,
            thinking: bool | None = None,
            model_cfg: dict | None = None,
            window_days: int = 7,
            max_chars_per_window: int = 80_000) -> dict[str, Any]:
    """对一道题执行滚动摘要模式评测。"""
    overview = _patient_overview(case["ehr"], case["cutoff"])
    question = format_question(case)
    windows = _split_events_by_week(case, window_days=window_days)

    if not windows:
        return {
            "chosen_option": "",
            "error": "no_events",
            "tokens": {"input": 0, "output": 0, "total": 0},
        }

    _kw = dict(sampling_params=sampling_params, thinking=thinking, model_cfg=model_cfg)
    summary_max_tokens = 16384 if thinking else 4096
    final_max_tokens = 32768 if thinking else 8192

    total_input_tokens = 0
    total_output_tokens = 0
    raw_turns: list[dict[str, Any]] = []
    summaries: list[str] = []
    summary = ""
    num_windows = len(windows)

    for i, window_events in enumerate(windows):
        is_last = (i == num_windows - 1)
        date_range = _window_date_range(window_events)
        window_text = _build_window_text(window_events, max_chars=max_chars_per_window)

        if is_last:
            parts = []
            if summary:
                parts.append(f"## 之前病历的累积摘要\n{summary}")
            parts.append(f"## 最后一段病历（{date_range}，共{len(window_events)}条事件）\n{window_text}")
            parts.append(f"## 题目\n{question}")
            parts.append("请输出 JSON。")
            user_content = "\n\n".join(parts)

            messages = [
                {"role": "system", "content": _FINAL_SYSTEM},
                {"role": "user", "content": user_content},
            ]
            try:
                req, data = _chat_req(client, model, messages,
                                      max_tokens=final_max_tokens, **_kw)
            except Exception as exc:
                return {
                    "chosen_option": "",
                    "error": f"{type(exc).__name__}: {exc}",
                    "tokens": {"input": total_input_tokens,
                               "output": total_output_tokens,
                               "total": total_input_tokens + total_output_tokens},
                    "num_windows": num_windows,
                    "summaries": summaries,
                    "_raw_api_turns": raw_turns,
                }

            u = data.get("usage") or {}
            total_input_tokens += int(u.get("prompt_tokens") or 0)
            total_output_tokens += int(u.get("completion_tokens") or 0)

            msg = data["choices"][0]["message"]
            content = msg.get("content") or ""
            reasoning_content = msg.get("reasoning_content") or ""
            letter, reasoning = _parse_answer(content, reasoning_content)

            raw_turns.append({
                "turn_index": len(raw_turns),
                "phase": "rolling_final_answer",
                "is_final_turn": True,
                "api_request": req,
                "api_response": data,
            })
            return {
                "chosen_option": letter,
                "reasoning": reasoning,
                "tokens": {
                    "input": total_input_tokens,
                    "output": total_output_tokens,
                    "total": total_input_tokens + total_output_tokens,
                },
                "num_windows": num_windows,
                "summaries": summaries,
                "_raw_api_turns": raw_turns,
            }
        else:
            parts = [f"## 患者基本信息\n{overview}"]
            if summary:
                parts.append(f"## 上次累积摘要\n{summary}")
            parts.append(
                f"## 第{i+1}段病历（{date_range}，共{len(window_events)}条事件）\n{window_text}"
            )
            parts.append("请输出更新后的累积摘要。")
            user_content = "\n\n".join(parts)

            messages = [
                {"role": "system", "content": _SUMMARIZE_SYSTEM},
                {"role": "user", "content": user_content},
            ]
            try:
                req, data = _chat_req(client, model, messages,
                                      max_tokens=summary_max_tokens, **_kw)
            except Exception as exc:
                summary += f"\n[第{i+1}段摘要失败: {exc}]"
                summaries.append(f"[ERROR: {exc}]")
                continue

            u = data.get("usage") or {}
            total_input_tokens += int(u.get("prompt_tokens") or 0)
            total_output_tokens += int(u.get("completion_tokens") or 0)

            msg = data["choices"][0]["message"]
            summary = msg.get("content") or ""
            summaries.append(summary)
            raw_turns.append({
                "turn_index": len(raw_turns),
                "phase": f"rolling_summarize_{i + 1}",
                "is_final_turn": False,
                "api_request": req,
                "api_response": data,
            })

    return {
        "chosen_option": "",
        "error": "unexpected_end",
        "tokens": {"input": total_input_tokens,
                   "output": total_output_tokens,
                   "total": total_input_tokens + total_output_tokens},
        "_raw_api_turns": raw_turns,
    }
