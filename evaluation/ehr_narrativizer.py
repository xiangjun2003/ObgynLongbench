"""
ehr_narrativizer — 将结构化 EHR 事件转为自然语言临床叙述
"""
from __future__ import annotations

import re
from collections import defaultdict
from typing import Any


def _ga_str(ga_days: int | None) -> str:
    if ga_days is None:
        return ""
    w, d = divmod(ga_days, 7)
    return f"孕{w}+{d}周"


def _collect_events(ehr: dict) -> list[tuple[int, str, str, dict]]:
    result = []
    for etype, evts in (ehr.get("events") or {}).items():
        for e in evts:
            di = int(e.get("day_index") or 0)
            t = str(e.get("time") or "")
            result.append((di, t, etype, e))
    result.sort(key=lambda x: (x[0], x[1]))
    return result


def _format_vitals_sentence(vitals: list[dict]) -> str:
    parts = []
    for e in vitals:
        name = e.get("name", "")
        val = e.get("value_num")
        unit = e.get("unit", "")
        if val is not None and name:
            parts.append(f"{name}{val}{unit}")
    if not parts:
        return ""
    return "生命体征：" + "，".join(parts) + "。"


def _format_labs_sentence(labs: list[dict]) -> str:
    parts = []
    for e in labs:
        name = e.get("name", "")
        val = e.get("value_num")
        unit = e.get("unit", "")
        vt = e.get("value_text", "")
        if val is not None:
            parts.append(f"{name} {val}{unit}")
        elif vt:
            parts.append(f"{name}「{vt}」")
    if not parts:
        return ""
    return "化验检查：" + "；".join(parts) + "。"


def _format_dx_sentence(dxs: list[dict]) -> str:
    items = []
    for e in dxs:
        vt = (e.get("value_text") or "").strip()
        name = e.get("name", "")
        text = vt if vt else name
        if text and len(text) > 2:
            items.append(text)
    if not items:
        return ""
    return "诊断：" + "；".join(items) + "。"


def _format_meds_sentence(meds: list[dict]) -> str:
    items = []
    for e in meds:
        name = e.get("name", "")
        vt = (e.get("value_text") or "").strip()
        if name:
            items.append(f"{name}" + (f"（{vt}）" if vt else ""))
    if not items:
        return ""
    return "用药：" + "；".join(items) + "。"


def _format_notes_sentence(notes: list[dict]) -> str:
    parts = []
    for e in notes:
        vt = (e.get("value_text") or "").strip()
        name = e.get("name", "")
        if vt:
            parts.append(f"{name}：{vt}")
    if not parts:
        return ""
    return "\n".join(parts)


def _format_procedures_sentence(procs: list[dict]) -> str:
    items = []
    for e in procs:
        name = e.get("name", "")
        vt = (e.get("value_text") or "").strip()
        text = vt if vt else name
        if text:
            items.append(text)
    if not items:
        return ""
    return "检查/操作：" + "；".join(items) + "。"


def build_narrative(case: dict, *, max_chars: int = 0) -> str:
    """将 EHR 结构化事件转为自然语言临床叙述段落。max_chars=0 表示不截断。"""
    ehr = case["ehr"]
    cutoff = case["cutoff"]
    all_events = _collect_events(ehr)

    # 按日聚合
    by_day: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for di, t, etype, e in all_events:
        day = t[:10] if t and len(t) >= 10 else f"day_{di}"
        by_day[day][etype].append(e)

    # 基础信息段
    pid = ehr.get("patient_id", "?")
    age = ehr.get("maternal_age", "?")
    g = ehr.get("gravidity", "?")
    p = ehr.get("parity", "?")
    bmi = ehr.get("bmi") or "未知"

    header = (
        f"患者（ID: {pid}），{age}岁女性，孕{g}产{p}，BMI {bmi}。"
        f"以下为该患者截至{cutoff}的完整孕期病历记录。\n"
    )

    paragraphs = [header]

    for day in sorted(by_day.keys()):
        events_by_type = by_day[day]
        first_event = None
        for etype_events in events_by_type.values():
            if etype_events:
                first_event = etype_events[0]
                break
        ga = _ga_str(first_event.get("ga_days")) if first_event else ""
        date_str = day if not day.startswith("day_") else ""

        visit_header = f"【{date_str}"
        if ga:
            visit_header += f"，{ga}"
        visit_header += "】"

        sentences = []
        if "vital" in events_by_type:
            s = _format_vitals_sentence(events_by_type["vital"])
            if s:
                sentences.append(s)
        if "lab" in events_by_type:
            s = _format_labs_sentence(events_by_type["lab"])
            if s:
                sentences.append(s)
        if "dx" in events_by_type:
            s = _format_dx_sentence(events_by_type["dx"])
            if s:
                sentences.append(s)
        if "med" in events_by_type:
            s = _format_meds_sentence(events_by_type["med"])
            if s:
                sentences.append(s)
        if "procedure" in events_by_type:
            s = _format_procedures_sentence(events_by_type["procedure"])
            if s:
                sentences.append(s)
        if "note" in events_by_type:
            s = _format_notes_sentence(events_by_type["note"])
            if s:
                sentences.append(s)

        if sentences:
            paragraphs.append(f"{visit_header}\n{''.join(sentences)}")

    text = "\n\n".join(paragraphs)
    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars] + "\n\n[... 病历记录过长已截断 ...]"
    return text
