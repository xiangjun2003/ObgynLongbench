#!/usr/bin/env python3
"""
LLM-as-judge（抽样版）：评估 reasoning 对 support_evidence 的利用程度（0–5 分）。

支持：
  --sample N   从 results 中无放回随机抽 N 条
  --seed S     固定随机种子（默认 42）
  --temperature 默认 0（覆盖 model_config）

环境变量：`LLM_BASE_URL`、`LLM_API_KEY`（或 OPENAI_*）。

用法示例：
  python llm_as_judge_support_evidence_sample.py \\
    --results-json data_example/text_example-model_nothink_full_example.json \\
    --exam-dir data_example \\
    --judge-model claude-sonnet-5 \\
    --temperature 0 \\
    --concurrency 20

Judge 额外读取评测结果 JSON（`--results-json`）：每题的 chosen_option / reasoning。
题目与 support_evidence 仍从 `--exam-dir` 对齐 exam_id。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None  # type: ignore[misc, assignment]

from answer_parser import (
    chat_completion,
    get_sampling_params,
    load_model_config,
    strip_thinking,
)
from exam_adapter_enhance import build_evidence_input, format_question, load_all_cases

ROOT = Path(__file__).resolve().parent

_EVIDENCE_COUNT_RE = re.compile(r"关键临床证据（共(\d+)条）")


def _parse_judge_json(text: str) -> dict[str, Any]:
    raw = strip_thinking((text or "").strip())
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {"parse_error": "not_dict", "_raw": text}
    except json.JSONDecodeError:
        # Fallback: extract first {...} block
        m = re.search(r"\{[\s\S]*\}", raw)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
        return {"parse_error": "json_decode_error", "_raw_snippet": raw[:800]}


def _normalize_util_score(parsed: dict[str, Any]) -> None:
    """就地裁剪 support_evidence_utilization_score 到 0–5 整数。"""
    k = "support_evidence_utilization_score"
    v = parsed.get(k)
    if v is None:
        return
    try:
        x = float(v)
    except (TypeError, ValueError):
        return
    iv = int(round(x))
    iv = max(0, min(5, iv))
    parsed[k] = iv


def _has_valid_util_score(judge: dict[str, Any] | None) -> bool:
    """True iff judge has a usable integer score in 0–5 (no error / parse failure)."""
    if not isinstance(judge, dict):
        return False
    if judge.get("error") or judge.get("skipped"):
        return False
    parsed = judge.get("judge_parsed")
    if not isinstance(parsed, dict) or parsed.get("parse_error"):
        return False
    v = parsed.get("support_evidence_utilization_score")
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    iv = int(round(float(v)))
    return 0 <= iv <= 5


def _filtered_evidence_count(case: dict) -> int:
    md = build_evidence_input(case)
    m = _EVIDENCE_COUNT_RE.search(md)
    return int(m.group(1)) if m else 0


_JUDGE_SYSTEM = """You are an independent clinical case-item LLM judge.

Your task: using ONLY the question stem/options, the numbered key clinical evidence list, and the candidate's reasoning text below, rate how substantively the candidate's **reasoning draws on items in that evidence list** (explicitly or implicitly—labs, course, orders, dates, etc.).

Rules:
- Do NOT require the candidate to restate every evidence item; focus on decision-relevant evidence in the reasoning chain.
- If the filtered evidence count is 0, assign score **0** per the user message.
- Output a single JSON object (no markdown fences) parseable by json.loads.
- `support_evidence_utilization_score` must be an integer **0–5**.
- All string fields in the JSON must be in **English**.
"""


_JUDGE_USER_TEMPLATE = """## Question stem and options
{question}

## Key clinical evidence for this item (post-filter; same as at exam time; **{n_evidence}** items)
Indices match the numbered list below. In `matched_evidence_indices`, list **1-based** indices of items substantively used in the reasoning.

{evidence_md}

---

## Candidate response (model under evaluation)
chosen_option: {pred_letter}
reasoning:
{pred_reasoning}

---

## Rubric: support_evidence_utilization_score (integer 0–5)

- **5**: Reasoning clearly weaves **multiple decision-relevant** evidence items into the main argument; specific clinical facts tie to the conclusion (not vague platitudes).
- **4**: **Most** relevant items are used; strong alignment with the list; minor items may be omitted.
- **3**: **Some** items used, but important ones missing or only generic references ("labs", "chart") without substantive alignment.
- **2**: Touches only one minor point, or relies on inference poorly aligned with the list.
- **1**: Almost no substantive use of the list (or contradicts evidence while forcing a choice).
- **0**: No use of the list (generic/off-chart reasoning), or **n_evidence = 0** and reasoning does not reasonably ground on the stem / is pure speculation.

If **n_evidence = 0**: `support_evidence_utilization_score` must be **0**; `matched_evidence_indices` = `[]`; note in `rubric_note` that no filtered evidence items were available.

---

Return JSON with **only** these keys:
- `support_evidence_utilization_score`: integer 0–5
- `matched_evidence_indices`: array of integers (1-based indices used; `[]` if none)
- `rubric_note`: string, one sentence rationale (≤200 chars, English)
- `summary`: string, 2–5 sentences in English on alignment between reasoning and evidence
"""


def _pick_letter(s: Any) -> str:
    ch = str(s or "").strip().upper()
    return ch[:1] if ch[:1] in "ABCD" else ""


def _one_judge_task(
    client: httpx.Client,
    judge_model: str,
    *,
    sampling: dict[str, Any],
    thinking_arg: bool | None,
    model_cfg: dict[str, Any] | None,
    case: dict,
    pred_item: dict,
    max_tokens: int,
    max_retries: int = 5,
    retry_sleep_s: float = 1.5,
) -> dict[str, Any]:
    qs = format_question(case)
    ev_md = build_evidence_input(case)
    n_ev = _filtered_evidence_count(case)

    letter = _pick_letter(pred_item.get("chosen_option"))
    reason = str(pred_item.get("reasoning") or pred_item.get("reason", "") or "")

    user = _JUDGE_USER_TEMPLATE.format(
        question=qs,
        n_evidence=n_ev,
        evidence_md=ev_md,
        pred_letter=letter or "?",
        pred_reasoning=reason or "(empty)",
    )
    msgs = [{"role": "system", "content": _JUDGE_SYSTEM}, {"role": "user", "content": user}]

    attempts = max(1, int(max_retries) + 1)
    last: dict[str, Any] = {
        "exam_id": case.get("exam_id"),
        "error": "no_attempt",
    }
    t0 = time.time()
    for attempt in range(1, attempts + 1):
        try:
            resp = chat_completion(
                client,
                judge_model,
                msgs,
                max_tokens=max_tokens,
                sampling_params=sampling,
                thinking=thinking_arg,
                model_cfg=model_cfg,
            )
            chs = resp.get("choices") or []
            if not chs:
                last = {
                    "exam_id": case.get("exam_id"),
                    "error": "empty choices in chat/completions response",
                    "response_keys": sorted(resp.keys()),
                    "n_attempts": attempt,
                }
            else:
                msg = chs[0].get("message") or {}
                judge_text = (msg.get("content") or "").strip()
                judge_rc = (msg.get("reasoning_content") or "").strip()
                to_parse = judge_text if judge_text else judge_rc
                parsed = _parse_judge_json(to_parse)
                _normalize_util_score(parsed)
                u = resp.get("usage") or {}
                latency = round(time.time() - t0, 3)
                last = {
                    "exam_id": case.get("exam_id"),
                    "latency_s": latency,
                    "n_attempts": attempt,
                    "judge_usage": {
                        "prompt_tokens": int(u.get("prompt_tokens") or 0),
                        "completion_tokens": int(u.get("completion_tokens") or 0),
                    },
                    "judge_parsed": parsed,
                    "judge_raw_content": judge_text[:20000],
                    "support_evidence_count_filtered": n_ev,
                }
                if _has_valid_util_score(last):
                    return last
                last["error"] = (
                    f"invalid_or_unparsed_score: {parsed.get('parse_error') or 'missing_score'}"
                )
        except Exception as exc:  # noqa: BLE001
            last = {
                "exam_id": case.get("exam_id"),
                "error": f"{type(exc).__name__}: {exc}",
                "n_attempts": attempt,
            }

        if attempt < attempts:
            time.sleep(retry_sleep_s * attempt)
    return last


def _fmt_log_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _judge_progress_bucket(j: dict[str, Any]) -> str:
    if isinstance(j.get("latency_s"), (float, int)):
        return "llm"
    if j.get("skip_reason") == "correct_vs_gold":
        return "ok"
    if j.get("skip_reason") == "missing_or_invalid_gold":
        return "badgold"
    if j.get("error"):
        return "err"
    return "other"


def run() -> None:
    p = argparse.ArgumentParser(
        description="LLM judge：reasoning 对 support_evidence 的利用程度（0–5）"
    )
    p.add_argument("--results-json", required=True, type=Path, help="run_eval 产出的 *.json")
    p.add_argument("--exam-dir", type=Path, default=ROOT / "data_example", help="题目 JSON 目录（默认 data_example/）")
    p.add_argument("--judge-model", required=True, help="评审 served model 名，如 DeepSeek-V4-Flash")
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="输出路径（默认 output/judge_support_evidence_<stem>_<model>_<ts>.json）",
    )
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 条（0=全部；在 sample 之前截断）")
    p.add_argument(
        "--sample",
        type=int,
        default=0,
        help="无放回随机抽取 N 条（0=不抽；在 --limit 之后执行）",
    )
    p.add_argument("--seed", type=int, default=42, help="--sample 的随机种子（默认 42）")
    p.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="评审采样温度（默认 0，覆盖 model_config 中的 temperature）",
    )
    p.add_argument(
        "--max-retries",
        type=int,
        default=5,
        help="单条无效（API/解析失败）时额外重试次数（默认 5，即最多 6 次调用）",
    )
    p.add_argument(
        "--require-valid-score",
        action="store_true",
        default=True,
        help="结束后对仍无效的行再修一轮直到全部有效或耗尽重试（默认开）",
    )
    p.add_argument(
        "--no-require-valid-score",
        dest="require_valid_score",
        action="store_false",
        help="关闭结束后的补救重试",
    )
    p.add_argument("--concurrency", type=int, default=20, help="线程并发")
    p.add_argument("--max-tokens", type=int, default=1024)
    _pe_def = int(os.environ.get("JUDGE_PROGRESS_EVERY", "50"))
    p.add_argument(
        "--progress-every",
        type=int,
        default=_pe_def,
        help="Additionally log a line every N completed rows (0=off). Env: JUDGE_PROGRESS_EVERY.",
    )
    p.add_argument(
        "--no-progress-bar",
        action="store_true",
        help="Disable tqdm progress bar (periodic log lines still follow --progress-every).",
    )
    thinking_g = p.add_mutually_exclusive_group()
    thinking_g.add_argument("--thinking", action="store_true", default=None)
    thinking_g.add_argument("--no-thinking", dest="thinking", action="store_false", default=None)
    p.add_argument(
        "--only-incorrect",
        action="store_true",
        help="仅对错题调用评审（省 token）",
    )
    args = p.parse_args()

    base_url = (
        os.environ.get("LLM_BASE_URL")
        or os.environ.get("OPENAI_API_BASE")
        or "http://localhost:8000/v1"
    )
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or "dummy"

    out_path = args.output
    if out_path is None:
        ROOT.joinpath("output").mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = args.results_json.stem
        out_path = ROOT / "output" / f"judge_support_evidence_{stem}_{args.judge_model}_{ts}.json"

    data = json.loads(args.results_json.read_text(encoding="utf-8"))
    results_all: list[dict] = list(data.get("results") or [])
    n_before_filter = len(results_all)
    if args.limit > 0:
        results_all = results_all[: args.limit]
    sampled_indices: list[int] | None = None
    if args.sample > 0:
        if args.sample > len(results_all):
            print(
                f"[{_fmt_log_ts()}] [judge_support_evidence] warning: "
                f"--sample={args.sample} > available={len(results_all)}; using all",
                flush=True,
            )
        k = min(args.sample, len(results_all))
        rng = random.Random(args.seed)
        sampled_indices = sorted(rng.sample(range(len(results_all)), k))
        results_all = [results_all[i] for i in sampled_indices]

    eval_meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
    eval_model = str(eval_meta.get("model") or args.results_json.stem)
    eval_mode = str(eval_meta.get("mode") or "")
    pbar_desc = f"judge_se | eval={eval_model[:28]}"
    print(
        f"[{_fmt_log_ts()}] [judge_support_evidence] "
        f"eval_model={eval_model} | eval_mode={eval_mode or '—'} | "
        f"judge_model={args.judge_model} | input={args.results_json.name} | "
        f"rows={len(results_all)} (pool={n_before_filter}"
        f"{f', limit={args.limit}' if args.limit > 0 else ''}"
        f"{f', sample={args.sample}, seed={args.seed}' if args.sample > 0 else ''})",
        flush=True,
    )

    cases_list = load_all_cases(args.exam_dir)
    by_eid = {c["exam_id"]: c for c in cases_list}

    model_cfg = load_model_config(args.judge_model)
    sampling = get_sampling_params(model_cfg, args.thinking)
    sampling = dict(sampling or {})
    sampling["temperature"] = float(args.temperature)
    print(
        f"[{_fmt_log_ts()}] [judge_support_evidence] sampling={sampling}",
        flush=True,
    )

    judged: list[dict] = []
    total_n = len(results_all)
    progress_every = max(0, int(args.progress_every))
    use_pbar = not args.no_progress_bar and tqdm is not None and total_n > 0
    if not args.no_progress_bar and tqdm is None and total_n > 0:
        print(
            f"[{_fmt_log_ts()}] [judge_support_evidence] tqdm not installed; "
            "pip install tqdm for a progress bar, or use --progress-every logs only.",
            flush=True,
        )

    def _worker(it: dict) -> dict[str, Any]:
        eid = it.get("exam_id")
        base = dict(it)
        c = by_eid.get(eid)
        if not c:
            base["judge"] = {
                "exam_id": eid,
                "error": "exam_dir 中无对应 exam.json（exam_id 无法匹配 load_all_cases）",
            }
            return base

        g_res = _pick_letter(it.get("gold"))
        g_case = _pick_letter(c.get("gold"))
        gold_l = g_res or g_case
        pred_l = _pick_letter(it.get("chosen_option"))

        if not gold_l:
            base["judge"] = {
                "skipped": True,
                "skip_reason": "missing_or_invalid_gold",
                "exam_id": eid,
            }
            return base

        if args.only_incorrect and pred_l == gold_l:
            base["judge"] = {"skipped": True, "skip_reason": "correct_vs_gold"}
            return base

        jr = _one_judge_task(
            client,
            args.judge_model,
            sampling=sampling,
            thinking_arg=args.thinking,
            model_cfg=model_cfg,
            case=c,
            pred_item=it,
            max_tokens=args.max_tokens,
            max_retries=args.max_retries,
        )
        base["judge"] = jr
        return base

    with httpx.Client(
        base_url=base_url.rstrip("/"),
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=httpx.Timeout(600.0, connect=60.0),
    ) as client:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
            futs = {ex.submit(_worker, it): it for it in results_all}
            done_n = 0
            prog_ct: dict[str, int] = {"llm": 0, "ok": 0, "badgold": 0, "err": 0, "other": 0}
            t_prog = time.perf_counter()
            pbar = None
            if use_pbar:
                pbar = tqdm(
                    total=total_n,
                    desc=pbar_desc,
                    unit="row",
                    dynamic_ncols=True,
                    file=sys.stderr,
                )
            try:
                for fut in as_completed(futs):
                    it = futs[fut]
                    try:
                        row = fut.result()
                        judged.append(row)
                    except Exception as exc:  # noqa: BLE001
                        row = {
                            **it,
                            "judge": {
                                "exam_id": it.get("exam_id"),
                                "error": f"futures_exc: {exc}",
                            },
                        }
                        judged.append(row)

                    done_n += 1
                    bk = _judge_progress_bucket(row.get("judge") or {})
                    prog_ct[bk] = prog_ct.get(bk, 0) + 1

                    if pbar is not None:
                        pbar.set_postfix(
                            llm=prog_ct["llm"],
                            skip_ok=prog_ct["ok"],
                            err=prog_ct["err"],
                            refresh=False,
                        )
                        pbar.update(1)

                    if progress_every > 0 and (
                        done_n % progress_every == 0 or done_n == total_n
                    ):
                        elapsed = time.perf_counter() - t_prog
                        pct = 100.0 * done_n / total_n if total_n else 100.0
                        print(
                            f"[{_fmt_log_ts()}] [judge_support_evidence] {done_n}/{total_n} "
                            f"({pct:.1f}%) elapsed={elapsed:.1f}s | "
                            f"LLM={prog_ct['llm']} skip_correct={prog_ct['ok']} "
                            f"bad_gold={prog_ct['badgold']} err={prog_ct['err']} other={prog_ct['other']}",
                            flush=True,
                        )
            finally:
                if pbar is not None:
                    pbar.close()

        # Repair pass: retry any rows still missing a valid score
        if args.require_valid_score:
            repair_round = 0
            while True:
                bad_idx = [
                    i
                    for i, r in enumerate(judged)
                    if not (r.get("judge") or {}).get("skipped")
                    and not _has_valid_util_score(r.get("judge"))
                    and by_eid.get(r.get("exam_id"))
                    and (
                        _pick_letter(r.get("gold"))
                        or _pick_letter((by_eid.get(r.get("exam_id")) or {}).get("gold"))
                    )
                ]
                if not bad_idx:
                    break
                repair_round += 1
                if repair_round > max(1, args.max_retries):
                    print(
                        f"[{_fmt_log_ts()}] [judge_support_evidence] repair exhausted "
                        f"with {len(bad_idx)} invalid rows remaining",
                        flush=True,
                    )
                    break
                print(
                    f"[{_fmt_log_ts()}] [judge_support_evidence] repair round "
                    f"{repair_round}: retry {len(bad_idx)} invalid rows",
                    flush=True,
                )

                def _repair_one(i: int) -> tuple[int, dict[str, Any]]:
                    it = judged[i]
                    c = by_eid[it.get("exam_id")]
                    jr = _one_judge_task(
                        client,
                        args.judge_model,
                        sampling=sampling,
                        thinking_arg=args.thinking,
                        model_cfg=model_cfg,
                        case=c,
                        pred_item=it,
                        max_tokens=args.max_tokens,
                        max_retries=args.max_retries,
                    )
                    return i, jr

                with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
                    for fut in as_completed({ex.submit(_repair_one, i): i for i in bad_idx}):
                        i, jr = fut.result()
                        judged[i]["judge"] = jr

    judged.sort(key=lambda x: str(x.get("exam_id", "")))

    jd = [_r.get("judge") or {} for _r in judged]
    n_llm_calls = sum(1 for j in jd if isinstance(j.get("latency_s"), (float, int)))
    n_skip_correct = sum(j.get("skip_reason") == "correct_vs_gold" for j in jd)
    n_skip_badgold = sum(j.get("skip_reason") == "missing_or_invalid_gold" for j in jd)

    strat = "only_incorrect_calls_llm" if args.only_incorrect else "all_rows_call_llm"

    n_valid = sum(1 for j in jd if _has_valid_util_score(j))
    n_invalid = sum(
        1
        for j in jd
        if not j.get("skipped") and not _has_valid_util_score(j)
    )

    out_blob = {
        "meta": {
            "task": "support_evidence_utilization_0_to_5",
            "script": "llm_as_judge_support_evidence_sample.py",
            "results_source": str(args.results_json.resolve()),
            "exam_dir": str(Path(args.exam_dir).resolve()),
            "judge_model": args.judge_model,
            "base_url": base_url,
            "thinking": args.thinking,
            "temperature": float(args.temperature),
            "sampling_params": sampling,
            "max_retries": int(args.max_retries),
            "require_valid_score": bool(args.require_valid_score),
            "strategy": strat,
            "only_incorrect_flag": bool(args.only_incorrect),
            "limit": int(args.limit),
            "sample": int(args.sample),
            "seed": int(args.seed) if args.sample > 0 else None,
            "sampled_indices": sampled_indices,
            "n_pool_rows": n_before_filter,
            "n_input_rows": len(results_all),
            "n_llm_calls": n_llm_calls,
            "n_valid_scores": n_valid,
            "n_invalid_scores": n_invalid,
            "n_skipped_correct": n_skip_correct,
            "n_skipped_missing_gold": n_skip_badgold,
            "missing_case_count": sum(
                1
                for r in judged
                if str((r.get("judge") or {}).get("error", "")).startswith("exam_dir")
            ),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "eval_results_meta_snapshot": data.get("meta"),
        },
        "results": judged,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_blob, ensure_ascii=False, indent=2), encoding="utf-8")
    n_miss = sum(
        1
        for r in judged
        if str((r.get("judge") or {}).get("error", "")).startswith("exam_dir")
    )
    print(f"[{_fmt_log_ts()}] 已写入: {out_path}", flush=True)
    print(
        f"[{_fmt_log_ts()}]   行数={len(judged)} | 有效分={n_valid} | 无效={n_invalid} | "
        f"LLM行={n_llm_calls} | 跳过(答对)={n_skip_correct} | gold 无效={n_skip_badgold} | "
        f"exam 未匹配={n_miss}",
        flush=True,
    )
    if args.require_valid_score and n_invalid > 0:
        print(
            f"[{_fmt_log_ts()}] ERROR: require_valid_score but {n_invalid} rows still invalid",
            flush=True,
        )
        sys.exit(2)


if __name__ == "__main__":
    run()
