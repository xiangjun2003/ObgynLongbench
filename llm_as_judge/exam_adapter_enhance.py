"""
exam_adapter_enhance — 在基础版上增强：
1. _patient_overview 纳入初诊建卡 day0 事件（note/lab/vital/dx）
2. _is_abnormal_event 增加 lab 数值范围规则 + 唐筛风险比值正则
3. 新增 build_evidence_input 供 evidence 模式使用
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

# ── 数据目录 ──────────────────────────────────────────────────────────
_ROOT_DIR = Path(__file__).resolve().parent
EXAM_DIR = _ROOT_DIR / "data_example"

# ── 异常判定规则（增强版）────────────────────────────────────────

_ABNORMAL_VITAL_RULES: dict[str, tuple[float | None, float | None]] = {
    "收缩压": (None, 140),
    "舒张压": (None, 90),
    "体温": (36.0, 37.3),
    "心率": (60, 100),
}

# ── 关键 lab 数值范围异常规则 ─────────────────────────────────────
# 格式: name关键词 → (正常下限, 正常上限)  超范围即判定异常
_ABNORMAL_LAB_NUM_RULES: dict[str, tuple[float | None, float | None]] = {
    # 血红蛋白 (g/L) — 妊娠期贫血 < 110
    "血红蛋白": (110.0, None),
    "HGB": (110.0, None),
    "Hb": (110.0, None),
    # 血小板 (×10⁹/L) — < 100 为减少
    "血小板": (100.0, 300.0),
    "PLT": (100.0, 300.0),
    # 空腹血糖 (mmol/L) — 妊娠期 ≥ 5.1 异常
    "空腹血糖": (None, 5.1),
    "FPG": (None, 5.1),
    "葡萄糖": (None, 5.1),
    # 糖化血红蛋白
    "糖化血红蛋白": (None, 6.5),
    "HbA1c": (None, 6.5),
    # OGTT 1h ≥ 10.0, 2h ≥ 8.5
    "OGTT.*1.*h": (None, 10.0),
    "OGTT.*2.*h": (None, 8.5),
    # 总胆汁酸 (μmol/L) — ≥ 10 为异常
    "总胆汁酸": (None, 10.0),
    "TBA": (None, 10.0),
    # 谷丙转氨酶 (U/L) — > 40 异常
    "谷丙转氨酶": (None, 40.0),
    "ALT": (None, 40.0),
    # 谷草转氨酶 (U/L) — > 40 异常
    "谷草转氨酶": (None, 40.0),
    "AST": (None, 40.0),
    # 尿蛋白
    "尿蛋白": (None, 0.3),
    # 白蛋白 (g/L) — < 35 低白蛋白血症
    "白蛋白": (35.0, None),
    "ALB": (35.0, None),
    # 肌酐 (μmol/L)
    "肌酐": (None, 70.0),
    # D-二聚体 (mg/L FEU) — > 0.5 妊娠晚期常升高但需关注
    "D-二聚体": (None, 1.0),
    "D-Dimer": (None, 1.0),
    # TSH (mIU/L) — 妊娠期参考
    "TSH": (0.1, 4.0),
    "促甲状腺": (0.1, 4.0),
    # 铁蛋白 (μg/L) — < 20 铁缺乏
    "铁蛋白": (20.0, None),
}

# 编译 lab 数值规则（支持正则 key）
_COMPILED_LAB_NUM_RULES: list[tuple[re.Pattern, float | None, float | None]] = []
for _k, (_lo, _hi) in _ABNORMAL_LAB_NUM_RULES.items():
    _COMPILED_LAB_NUM_RULES.append((re.compile(_k, re.IGNORECASE), _lo, _hi))

# 唐筛风险比值正则 — 匹配 "1:XXX" 格式
_TANG_RISK_RE = re.compile(r'1\s*[:/：]\s*(\d+)')
_TANG_KEYWORDS = re.compile(r'唐氏|21-?三体|18-?三体|13-?三体|Down|Edward|Patau|神经管', re.I)
_TANG_HIGH_RISK_CUTOFF = 270  # 1:270 及以下为高风险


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


def _is_abnormal_lab_numeric(e: dict) -> bool:
    """基于数值范围判断 lab 异常。"""
    val = e.get("value_num")
    if val is None:
        return False
    name = e.get("name", "") + " " + e.get("event_name", "")
    for pattern, lo, hi in _COMPILED_LAB_NUM_RULES:
        if pattern.search(name):
            if hi is not None and val >= hi:
                return True
            if lo is not None and val < lo:
                return True
    return False


def _is_tang_screen_abnormal(e: dict) -> bool:
    """唐筛风险比值判断。"""
    combined = f"{e.get('name', '')} {e.get('value_text', '')} {e.get('search_text', '')}"
    # 先确认是唐筛相关项目
    if not _TANG_KEYWORDS.search(combined):
        return False
    # 查找风险比值 1:XXX
    m = _TANG_RISK_RE.search(combined)
    if m:
        denom = int(m.group(1))
        # 1:270 以下(含) 为高风险 or 临界风险(270-1000)
        if denom <= _TANG_HIGH_RISK_CUTOFF:
            return True
    # 文本关键词兜底
    if _ABNORMAL_TEXT_KEYWORDS.search(combined):
        return True
    return False


def _is_abnormal_event(etype: str, e: dict) -> bool:
    """判断事件是否为异常事件（增强版）。"""
    if etype == "vital":
        return _is_abnormal_vital(e)
    if etype in ("lab", "procedure"):
        combined = f"{e.get('name', '')} {e.get('value_text', '')} {e.get('search_text', '')}"
        if _NORMAL_POSITIVE.search(combined):
            return False
        # 先检查唐筛风险比值
        if _is_tang_screen_abnormal(e):
            return True
        # 再检查 lab 数值范围规则
        if etype == "lab" and _is_abnormal_lab_numeric(e):
            return True
        # 原有文本关键词
        if _ABNORMAL_TEXT_KEYWORDS.search(combined):
            return True
        # 原有 ↑↓HL 标记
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
    """加载 data_example 目录中所有考试题，返回标准化 case 列表。"""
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
            "support_evidence": ans.get("support_evidence", []),
            "precise_scrub_targets": ans.get("precise_scrub_targets", []),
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

    m = re.match(r'^([ABCD])[.、．\s]', gold_text)
    if m:
        idx = letters.index(m.group(1).upper())
        if idx < len(options):
            return letters[idx]

    for i, opt in enumerate(options):
        opt_clean = re.sub(r'^[ABCD][.、．\s]+', '', opt).strip()
        if gold_text == opt_clean or gold_text == opt:
            return letters[i] if i < 4 else ""

    best_idx, best_score = -1, 0
    for i, opt in enumerate(options):
        opt_clean = re.sub(r'^[ABCD][.、．\s]+', '', opt).strip()
        overlap = _text_overlap(gold_text, opt_clean)
        if overlap > best_score:
            best_score = overlap
            best_idx = i

    if best_score > 0.5 and best_idx >= 0 and best_idx < 4:
        return letters[best_idx]

    return ""


def _text_overlap(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    sa, sb = set(a), set(b)
    inter = sa & sb
    union = sa | sb
    return len(inter) / len(union) if union else 0.0


# ── 题目格式化 ────────────────────────────────────────────────────────

def format_question(case: dict) -> str:
    lines = [case["question_stem"], ""]
    letters = "ABCD"
    for i, opt in enumerate(case["options"]):
        prefix = f"{letters[i]}. " if not opt.startswith(letters[i]) else ""
        lines.append(f"{prefix}{opt}")
    return "\n".join(lines)


# ── 收集事件 ─────────────────────────────────────────────────────────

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


# ── 增强版 _patient_overview ─────────────────────────────────────

def _collect_day0_events(ehr: dict) -> list[tuple[str, dict]]:
    """收集所有 day_index==0 的事件（初诊建卡当天）。"""
    day0 = []
    for etype, evts in (ehr.get("events") or {}).items():
        for e in evts:
            if e.get("day_index") == 0:
                day0.append((etype, e))
    return day0


def _format_day0_summary(day0_events: list[tuple[str, dict]]) -> list[str]:
    """将初诊建卡 day0 事件格式化为概览行。"""
    lines = []

    # 分类收集
    vitals = []
    notes = []
    labs_abnormal = []
    labs_key = []  # 关键 lab (无论正常异常)
    diagnoses = []

    _KEY_LAB_NAMES = re.compile(
        r"血红蛋白|HGB|Hb|血小板|PLT|血型|ABO|Rh|"
        r"空腹血糖|FPG|葡萄糖|肝功|ALT|AST|"
        r"肌酐|尿蛋白|白蛋白|ALB|甲状腺|TSH|"
        r"HIV|梅毒|RPR|TPHA|乙肝|HBs|丙肝|HCV",
        re.IGNORECASE,
    )

    for etype, e in day0_events:
        if etype == "vital":
            name = e.get("name", "")
            val = e.get("value_num")
            unit = e.get("unit", "")
            if val is not None and name:
                vitals.append(f"{name}={val}{unit}")
        elif etype == "note":
            vt = (e.get("value_text") or "").strip()
            name = e.get("name", "")
            if vt:
                # 保留重要的评估信息
                lines.append(f"  初诊评估 [{name}]: {vt[:200]}")
        elif etype == "lab":
            name = e.get("name", "")
            val = e.get("value_num")
            vt = e.get("value_text", "")
            unit = e.get("unit", "")
            # 检查是否异常
            is_abn = _is_abnormal_lab_numeric(e)
            text_abn = bool(_ABNORMAL_TEXT_KEYWORDS.search(
                f"{name} {vt} {e.get('search_text', '')}"))
            if is_abn or text_abn:
                if val is not None:
                    labs_abnormal.append(f"{name}={val}{unit}⚠")
                else:
                    labs_abnormal.append(f"{name}: {vt[:60]}⚠")
            elif _KEY_LAB_NAMES.search(name):
                if val is not None:
                    labs_key.append(f"{name}={val}{unit}")
                elif vt:
                    labs_key.append(f"{name}: {vt[:40]}")
        elif etype == "dx":
            vt = (e.get("value_text") or "").strip()
            if vt and len(vt) > 3:
                diagnoses.append(vt[:80])

    # 组装
    if vitals:
        lines.insert(0, f"  初诊体征: {', '.join(vitals)}")
    if labs_abnormal:
        lines.append(f"  初诊异常化验: {', '.join(labs_abnormal)}")
    if labs_key:
        lines.append(f"  初诊关键化验: {', '.join(labs_key[:10])}")
    if diagnoses:
        lines.append(f"  初诊诊断: {'; '.join(diagnoses[:5])}")

    return lines


def _patient_overview(ehr: dict, cutoff: str) -> str:
    """构建患者基础信息概览（含初诊建卡信息）。"""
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

    # 添加初诊建卡信息
    day0_events = _collect_day0_events(ehr)
    if day0_events:
        lines.append("")
        lines.append("### 初诊建卡信息")
        day0_lines = _format_day0_summary(day0_events)
        lines.extend(day0_lines)

    return "\n".join(lines)


# ── 4 种 EHR 文本生成 ────────────────────────────────────────────────

def build_text_input(case: dict, *, max_chars: int = 1_000_000) -> str:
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


def build_recent_input(case: dict, *, window_days: int = 7, max_chars: int = 1_000_000) -> str:
    """recent7d / recent30d 模式：基础概览 + 窗口内事件。"""
    ehr = case["ehr"]
    cutoff = case["cutoff"]
    all_events = _collect_events(ehr)

    overview = _patient_overview(ehr, cutoff)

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


def build_abnormal_input(case: dict, *, max_chars: int = 1_000_000) -> str:
    """abnormal 模式：基础概览 + 仅异常事件（增强异常判定）。"""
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


# ── evidence 模式 ────────────────────────────────────────────────

_DATE_RE = re.compile(r'\d{4}-\d{2}-\d{2}')


def _scrub_evidence(
    evidence_list: list[str],
    cutoff: str,
    scrub_targets: list[dict],
) -> tuple[list[str], int, int]:
    """对 support_evidence 执行 cutoff 截断 + scrub target 过滤。

    Returns:
        (filtered_evidence, n_cutoff_dropped, n_scrub_dropped)
    """
    # 预编译 scrub match_hints（≥3字符才有效）
    scrub_hints = []
    for st in scrub_targets:
        mh = str(st.get("match_hint", "")).strip()
        if len(mh) >= 3:
            scrub_hints.append(mh)

    filtered = []
    n_cutoff = 0
    n_scrub = 0

    for ev in evidence_list:
        # 1) POST_CUTOFF 检查：evidence 中的任何日期 > cutoff → 丢弃
        dates = _DATE_RE.findall(ev)
        if any(d > cutoff for d in dates):
            n_cutoff += 1
            continue

        # 2) SCRUB_LEAK 检查：evidence 包含任何 scrub target 的 match_hint → 丢弃
        scrub_hit = False
        for hint in scrub_hints:
            if hint in ev:
                scrub_hit = True
                break
        if scrub_hit:
            n_scrub += 1
            continue

        filtered.append(ev)

    return filtered, n_cutoff, n_scrub


def build_evidence_input(case: dict) -> str:
    """evidence 模式：仅使用 grounding agent 提取的 support_evidence。

    关键安全措施：
    1. 过滤掉包含 cutoff 后日期的 evidence 条目
    2. 过滤掉包含 scrub target match_hint 的 evidence 条目
    确保与其他模式（text/recent/abnormal/agent）的信息边界一致。
    """
    ehr = case["ehr"]
    cutoff = case["cutoff"]
    raw_evidence: list[str] = case.get("support_evidence", [])
    scrub_targets: list[dict] = case.get("precise_scrub_targets", [])

    # 执行过滤
    support_evidence, n_cutoff, n_scrub = _scrub_evidence(
        raw_evidence, cutoff, scrub_targets
    )

    # 基础人口学（不含 day0 详细事件，仅最简信息）
    demo_lines = [
        f"患者ID: {ehr.get('patient_id', '?')}",
        f"年龄: {ehr.get('maternal_age', '?')}岁",
        f"孕产次: G{ehr.get('gravidity', '?')}P{ehr.get('parity', '?')}",
        f"BMI: {ehr.get('bmi') or '未知'}",
        f"截止日期: {cutoff}",
    ]

    lines = [
        "## 患者基本信息",
        "\n".join(demo_lines),
        "",
        f"## 关键临床证据（共{len(support_evidence)}条）",
        "以下为从病历中提取的与本题相关的关键证据：",
        "---",
    ]
    for i, ev in enumerate(support_evidence, 1):
        lines.append(f"{i}. {ev}")

    if not support_evidence:
        lines.append("（无可用证据）")

    return "\n".join(lines)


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

    # support_evidence 统计
    has_se = sum(1 for c in cases if c.get("support_evidence"))
    print(f"有 support_evidence 的题目: {has_se}/{len(cases)}")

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
        abn = build_abnormal_input(c)
        print(f"Abnormal input length: {len(abn)} chars")
        ev = build_evidence_input(c)
        print(f"Evidence input length: {len(ev)} chars")
        print(f"\n--- Evidence 模式输入样例 ---")
        print(ev[:500])
