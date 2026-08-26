"""
exam_adapter_base — 将考试文件加载并适配为实验可用格式

核心功能：
  1. load_all_cases()  — 从 data_example/ 加载全部可用考试题
  2. gold_letter()      — 将 gold_option 文本匹配到选项位置 (A/B/C/D)
  3. build_text_input()  — text 模式：全量 EHR 纯文本
  4. build_recent_input() — recent7d / recent30d 模式：窗口内事件
  5. build_abnormal_input() — abnormal 模式：仅异常事件
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

# ── 数据目录 ──────────────────────────────────────────────────────────
EXAM_DIR = Path(__file__).resolve().parent / "data_example"

# ── 异常判定规则 ──────────────────────────────────────────────────

_ABNORMAL_VITAL_RULES: dict[str, tuple[float | None, float | None]] = {
    "收缩压": (None, 140),
    "舒张压": (None, 90),
    "体温": (36.0, 37.3),
    "心率": (60, 100),
}

_ABNORMAL_TEXT_KEYWORDS = re.compile(
    r"阳性|异常|增高|降低|升高|偏高|偏低|高风险|临界风险|"
    r"减少|减低|不规则|可疑|提示|考虑|不排除|待排|"
    r"缺损|畸形|积液|水肿|扩张|狭窄|增厚|钙化|"
    r"破膜|早破|脱垂|前置|低置|植入|"
    r"胎心异常|减速|窘迫|受限|过大|巨大儿"
)

_NORMAL_POSITIVE = re.compile(
    r"Rh\(D\).*阳性|Rh\(C\).*阳性|Rh\(E\).*阳性|"
    r"Rh\(e\).*阳性|Rh\(c\).*阳性|"
    r"乙肝.*表面抗体.*阳性|HBsAb.*阳性"
)


def _is_abnormal_vital(e: dict) -> bool:
    name = e.get("name", "")
    val = e.get("value_num")
    if val is None:
        return False
    for key, (lo, hi) in _ABNORMAL_VITAL_RULES.items():
        if key in name:
            if hi is not None and val >= hi:
                return True
            if lo is not None and val < lo:
                return True
    return False


def _is_abnormal_event(etype: str, e: dict) -> bool:
    """判断事件是否为异常事件。"""
    if etype == "vital":
        return _is_abnormal_vital(e)
    if etype in ("lab", "procedure"):
        combined = f"{e.get('name', '')} {e.get('value_text', '')} {e.get('search_text', '')}"
        if _NORMAL_POSITIVE.search(combined):
            return False
        if _ABNORMAL_TEXT_KEYWORDS.search(combined):
            return True
        if "参考值:" in e.get("search_text", "") and e.get("value_num") is not None:
            if re.search(r'[↑↓HL]', e.get("search_text", "")):
                return True
        return False
    if etype == "dx":
        name = str(e.get("name", ""))
        vt = str(e.get("value_text", ""))
        if any(kw in name for kw in ("出院", "死亡")):
            return False
        if re.match(r'^孕\d+周', vt) and len(vt) < 10:
            return False
        return len(vt) > 3
    if etype == "note":
        combined = f"{e.get('value_text', '')} {e.get('name', '')}"
        return bool(_ABNORMAL_TEXT_KEYWORDS.search(combined))
    if etype == "med":
        return True  # 所有用药保留
    return False


# ── 事件格式化 ────────────────────────────────────────────────────────

def _ga_str(ga_days: int | None) -> str:
    if ga_days is None:
        return "?"
    w, d = divmod(ga_days, 7)
    return f"孕{w}+{d}周"


def _fmt_event(e: dict) -> str:
    parts = []
    if e.get("time"):
        parts.append(str(e["time"])[:10])
    parts.append(_ga_str(e.get("ga_days")))
    parts.append(f"[{e.get('event_type', '?')}]")
    if e.get("event_name"):
        parts.append(e["event_name"])
    if e.get("name") and e["name"] != e.get("event_name"):
        parts.append(e["name"])
    if e.get("value_num") is not None:
        parts.append(f"={e['value_num']}")
        if e.get("unit"):
            parts.append(e["unit"])
    if e.get("value_text"):
        txt = e["value_text"][:150]
        if txt:
            parts.append(f"「{txt}」")
    return " | ".join(parts)


# ── 加载 ──────────────────────────────────────────────────────────────

def load_all_cases(exam_dir: str | Path | None = None) -> list[dict]:
    """加载 exam 目录中所有考试题，返回标准化 case 列表。

    文件命名格式：{patient_id}_{rule_id}.json（同一 patient 可有多题）。
    """
    target_dir = Path(exam_dir) if exam_dir else EXAM_DIR
    cases = []
    for fp in sorted(target_dir.glob("*.json")):
        if fp.name == "manifest.json":
            continue
        try:
            with open(fp) as f:
                raw = json.load(f)
        except (json.JSONDecodeError, IOError):
            continue

        ans = raw.get("_answer", {})
        # 优先读新格式的 gold_letter 字段
        gold = ans.get("gold_letter", "")
        if not gold or gold not in "ABCD":
            gold = _extract_gold_letter(raw)
        rule_id = raw.get("rule_id") or ans.get("rule_id", "unknown")

        case = {
            "exam_id": f"{raw['patient_id']}_{rule_id}",
            "patient_id": raw["patient_id"],
            "rule_id": rule_id,
            "cutoff": raw["cutoff"],
            "question_stem": raw["question_stem"],
            "options": raw["options"],
            "gold": gold,
            "gold_option_text": ans.get("gold_option", ""),
            "level": ans.get("level", "?"),
            "level_reason": ans.get("level_reason", ""),
            "branch": ans.get("branch", ""),
            "category": ans.get("category", ""),
            "ehr": raw.get("ehr", {}),
            "filename": fp.name,
        }
        cases.append(case)
    return cases


def _extract_gold_letter(raw: dict) -> str:
    """将 _answer.gold_option 文本匹配到 options 中的位置，返回 A/B/C/D。"""
    ans = raw.get("_answer", {})
    gold_text = str(ans.get("gold_option", "")).strip()
    options = raw.get("options", [])
    if not gold_text or not options:
        return ""

    letters = "ABCD"

    # 1) gold_text 以 "A. " / "B. " 等开头
    m = re.match(r'^([ABCD])[.、．\s]', gold_text)
    if m:
        idx = letters.index(m.group(1).upper())
        if idx < len(options):
            return letters[idx]

    # 2) gold_text 与某选项完全匹配（去掉前缀后）
    for i, opt in enumerate(options):
        # 选项可能带前缀 "A. xxx" 或不带
        opt_clean = re.sub(r'^[ABCD][.、．\s]+', '', opt).strip()
        if gold_text == opt_clean or gold_text == opt:
            return letters[i] if i < 4 else ""

    # 3) 最长公共子串匹配
    best_idx, best_score = -1, 0
    for i, opt in enumerate(options):
        opt_clean = re.sub(r'^[ABCD][.、．\s]+', '', opt).strip()
        # 计算重叠字符比例
        overlap = _text_overlap(gold_text, opt_clean)
        if overlap > best_score:
            best_score = overlap
            best_idx = i

    if best_score > 0.5 and best_idx >= 0 and best_idx < 4:
        return letters[best_idx]

    return ""


def _text_overlap(a: str, b: str) -> float:
    """计算两段文本的字符级 Jaccard 相似度。"""
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    inter = sa & sb
    union = sa | sb
    return len(inter) / len(union) if union else 0.0


# ── 题目格式化（供 LLM 输入用）──────────────────────────────────────

def format_question(case: dict) -> str:
    """格式化题目（题干 + 选项列表）。"""
    lines = [case["question_stem"], ""]
    letters = "ABCD"
    for i, opt in enumerate(case["options"]):
        prefix = f"{letters[i]}. " if not opt.startswith(letters[i]) else ""
        lines.append(f"{prefix}{opt}")
    return "\n".join(lines)


# ── 4 种静态 EHR 文本生成 ─────────────────────────────────────────────

def _collect_events(ehr: dict) -> list[tuple[int, str, str, dict]]:
    """从 filtered EHR 中收集所有事件，返回 (day_index, time, etype, event)。"""
    result = []
    for etype, evts in (ehr.get("events") or {}).items():
        for e in evts:
            di = int(e.get("day_index") or 0)
            t = str(e.get("time") or "")
            result.append((di, t, etype, e))
    result.sort(key=lambda x: (x[0], x[1]))
    return result


def _patient_overview(ehr: dict, cutoff: str) -> str:
    """构建患者基础信息概览。"""
    lines = [
        f"患者ID: {ehr.get('patient_id', '?')}",
        f"年龄: {ehr.get('maternal_age', '?')}岁",
        f"孕产次: G{ehr.get('gravidity', '?')}P{ehr.get('parity', '?')}",
        f"BMI: {ehr.get('bmi') or '未知'}",
        f"总事件数(截至{cutoff}): {ehr.get('total_events', 0)}",
    ]
    counts = ehr.get("event_type_counts", {})
    if counts:
        lines.append("各类事件数: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return "\n".join(lines)


def build_text_input(case: dict, *, max_chars: int = 180_000) -> str:
    """text 模式：全量 filtered EHR 纯文本。"""
    ehr = case["ehr"]
    cutoff = case["cutoff"]
    all_events = _collect_events(ehr)

    header_lines = [
        f"患者ID: {ehr.get('patient_id', '?')}",
        f"本摘录仅包含截至 {cutoff}（含）的病历事件。",
        f"总事件数(摘录内): {ehr.get('total_events', 0)}",
        "---",
    ]
    event_lines = []
    for _, _, etype, e in all_events:
        event_lines.append(f"{_fmt_event(e)} | event_type={etype}")

    header = "\n".join(header_lines)
    body = "\n".join(event_lines)
    text = header + "\n" + body

    if len(text) > max_chars:
        # 保留头部 + 尾部（最近事件更重要），丢弃中间
        trunc_note = "\n\n[... 中间部分已省略，保留最近事件 ...]\n\n"
        avail = max_chars - len(header) - len(trunc_note)
        tail_len = min(len(body), avail * 2 // 3)  # 尾部占 2/3
        head_len = avail - tail_len                  # 头部占 1/3
        text = header + "\n" + body[:head_len] + trunc_note + body[-tail_len:]
    return text


def build_recent_input(case: dict, *, window_days: int = 7, max_chars: int = 80_000) -> str:
    """recent7d / recent30d 模式：基础概览 + 窗口内事件。"""
    ehr = case["ehr"]
    cutoff = case["cutoff"]
    all_events = _collect_events(ehr)

    overview = _patient_overview(ehr, cutoff)

    # 找最大日期
    max_date = ""
    for _, t, _, _ in all_events:
        if t and len(t) >= 10:
            day = t[:10]
            if day > max_date:
                max_date = day

    if not max_date:
        return overview + "\n\n（无带日期的事件）"

    try:
        end_dt = datetime.strptime(max_date, "%Y-%m-%d")
        start_dt = end_dt - timedelta(days=window_days)
        start_date = start_dt.strftime("%Y-%m-%d")
    except ValueError:
        start_date = max_date

    recent = [(di, t, et, e) for di, t, et, e in all_events if t and len(t) >= 10 and t[:10] >= start_date]

    lines = [
        "## 患者基础信息",
        overview,
        "",
        f"本摘录仅包含截至 {cutoff}（含）的病历事件。",
        f"## 最近{window_days}天病历事件（{start_date} ~ {max_date}，共{len(recent)}条，全部{len(all_events)}条）",
        "---",
    ]
    event_lines = []
    for _, _, etype, e in recent:
        event_lines.append(f"{_fmt_event(e)} | event_type={etype}")

    header = "\n".join(lines)
    body = "\n".join(event_lines)
    text = header + "\n" + body

    if len(text) > max_chars:
        trunc_note = "\n\n[... 中间部分已省略，保留最近事件 ...]\n\n"
        avail = max_chars - len(header) - len(trunc_note)
        tail_len = min(len(body), avail * 2 // 3)
        head_len = avail - tail_len
        text = header + "\n" + body[:head_len] + trunc_note + body[-tail_len:]
    return text


def build_abnormal_input(case: dict, *, max_chars: int = 80_000) -> str:
    """abnormal 模式：基础概览 + 仅异常事件。"""
    ehr = case["ehr"]
    cutoff = case["cutoff"]
    all_events = _collect_events(ehr)

    overview = _patient_overview(ehr, cutoff)

    abnormal = []
    for di, t, etype, e in all_events:
        if _is_abnormal_event(etype, e):
            abnormal.append((di, t, etype, e))

    lines = [
        "## 患者概览",
        overview,
        "",
        f"本摘录仅包含截至 {cutoff}（含）的病历事件。",
        f"## 异常事件摘要（从{len(all_events)}条事件中筛选出{len(abnormal)}条异常）",
        "---",
    ]
    event_lines = []
    for _, _, etype, e in abnormal:
        event_lines.append(f"{_fmt_event(e)} | event_type={etype}")

    header = "\n".join(lines)
    body = "\n".join(event_lines)
    text = header + "\n" + body

    if len(text) > max_chars:
        trunc_note = "\n\n[... 中间部分已省略，保留最近事件 ...]\n\n"
        avail = max_chars - len(header) - len(trunc_note)
        tail_len = min(len(body), avail * 2 // 3)
        head_len = avail - tail_len
        text = header + "\n" + body[:head_len] + trunc_note + body[-tail_len:]
    return text


# ── 简单自检 ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    cases = load_all_cases()
    print(f"加载 {len(cases)} 道题")

    # gold 匹配统计
    matched = sum(1 for c in cases if c["gold"])
    print(f"Gold 成功匹配: {matched}/{len(cases)}")

    # L 分布
    from collections import Counter
    lc = Counter(c["level"] for c in cases)
    print(f"L 分布: {dict(sorted(lc.items()))}")

    # 演示一道题
    if cases:
        c = cases[0]
        print(f"\n=== 样例: {c['exam_id']} ===")
        print(f"Gold: {c['gold']}")
        print(f"Level: {c['level']}")
        q = format_question(c)
        print(f"Question:\n{q[:200]}...")
        txt = build_text_input(c)
        print(f"\nText input length: {len(txt)} chars")
        r7 = build_recent_input(c, window_days=7)
        print(f"Recent7d input length: {len(r7)} chars")
        r30 = build_recent_input(c, window_days=30)
        print(f"Recent30d input length: {len(r30)} chars")
        abn = build_abnormal_input(c)
        print(f"Abnormal input length: {len(abn)} chars")
