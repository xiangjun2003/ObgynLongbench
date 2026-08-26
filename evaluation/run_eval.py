#!/usr/bin/env python3
"""
run_eval.py — 服务器端评测脚本 v2

基于新版模块化架构，集成：
- 官方采样参数（从 modelconfig/model_config.json 自动读取）
- thinking 开关（--thinking / --no-thinking）
- 上下文截断（基于模型 max_input_tokens）
- 完整 API 返回存储（单独的 raw 文件）

用法:
    export LLM_BASE_URL=http://localhost:8000/v1
    export LLM_API_KEY=dummy

    # 使用官方推荐参数，thinking 关
    python run_eval.py --mode evidence --model Qwen3-4B --concurrency 30 --no-thinking

    # 使用官方推荐参数，thinking 开
    python run_eval.py --mode evidence --model Qwen3-4B --concurrency 30 --thinking

    # 全部保留模式一起跑
    python run_eval.py --mode all --model Qwen3.5-4B --concurrency 30

    # 按「最近 N 周」截取病历（window_days = N×7），大小写不敏感，输出文件名用 recent{N}w
    python run_eval.py --mode recent1w --model Qwen3.5-4B --concurrency 30
    python run_eval.py --mode recent7w --model Qwen3.5-4B --concurrency 30
"""
from __future__ import annotations

import argparse
import json
import re
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import httpx

from exam_adapter_enhance import load_all_cases
from answer_parser import load_model_config, get_sampling_params, parse_answer

import exam_mode_text
import exam_mode_recent
import exam_mode_evidence
import exam_mode_agent
import exam_mode_static_rag
import exam_mode_static_rag_recency
import exam_mode_image
import exam_mode_rolling

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = Path(os.environ.get("EVAL_OUTPUT_DIR", "")) if os.environ.get("EVAL_OUTPUT_DIR") else ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RECENT_WEEK_MODE_RE = re.compile(r"^recent(\d+)w$", re.IGNORECASE)

KEEP_EVAL_MODES = [
    "evidence",
    "text",
    "recent1d",
    "image",
    "static_rag",
    "static_rag_recency",
    "rolling",
    "agent",
]

# 固定 mode 名（不含 recent{N}w 族）
STATIC_EVAL_MODES = frozenset([*KEEP_EVAL_MODES, "all"])


def canonicalize_eval_mode(mode: str) -> str:
    """recent1w / Recent7W → recent1w / recent7w；其余仅 strip。"""
    s = mode.strip()
    m = RECENT_WEEK_MODE_RE.fullmatch(s)
    if not m:
        return s
    weeks = int(m.group(1))
    if weeks < 1:
        raise ValueError("--mode recent{N}w 要求 N 为 >=1 的整数，例如 recent1w")
    return f"recent{weeks}w"


def recent_week_window_days(mode: str) -> int | None:
    """若为 recent{N}w（已规范化为小写后缀 w），返回 N×7 天；否则 None。"""
    m = RECENT_WEEK_MODE_RE.fullmatch(mode.strip())
    if not m:
        return None
    weeks = int(m.group(1))
    if weeks < 1:
        return None
    return weeks * 7


# ── 客户端工厂 ────────────────────────────────────────────

def make_client(model: str = "") -> httpx.Client:
    if "gpt" in model.lower():
        base = os.environ.get("LLM_BASE_URL", "").rstrip("/")
        key = os.environ.get("LLM_API_KEY", "")
        timeout = float(os.environ.get("LLM_TIMEOUT_SEC", "600"))
    else:
        base = os.environ.get("TEST_LLM_BASE_URL", "").rstrip("/")
        key = os.environ.get("TEST_LLM_API_KEY", "")
        timeout = float(os.environ.get("TEST_LLM_TIMEOUT_SEC", "600"))
        if not base:
            base = os.environ.get("LLM_BASE_URL", "").rstrip("/")
            key = os.environ.get("LLM_API_KEY", "")
    if not base:
        base = "http://localhost:8000/v1"
    if base.endswith("/v1"):
        base = base[:-3]
    return httpx.Client(
        base_url=base,
        headers={"Authorization": f"Bearer {key}"},
        timeout=timeout,
    )


# ── 单题执行 ────────────────────────────────────────────────

def run_one_case(mode: str, model: str, case: dict, max_retries: int = 3,
                 sampling_params: dict | None = None,
                 thinking: bool | None = None,
                 model_cfg: dict | None = None,
                 max_chars: int = 1_000_000) -> dict:
    exam_id = case["exam_id"]
    last_error = ""

    for attempt in range(max_retries):
        client = make_client(model)
        try:
            kwargs = dict(
                sampling_params=sampling_params,
                thinking=thinking,
                model_cfg=model_cfg,
            )

            recent_week_days = recent_week_window_days(mode)

            if mode == "text":
                result = exam_mode_text.run_one(client, model, case, max_chars=max_chars, **kwargs)
            elif mode == "recent1d":
                result = exam_mode_recent.run_one(client, model, case, window_days=1,
                                                  max_chars=max_chars, **kwargs)
            elif recent_week_days is not None:
                result = exam_mode_recent.run_one(
                    client, model, case, window_days=recent_week_days,
                    max_chars=max_chars, **kwargs)
            elif mode == "evidence":
                result = exam_mode_evidence.run_one(client, model, case, **kwargs)
            elif mode == "agent":
                result = exam_mode_agent.run_one(client, model, case,
                                                max_chars=max_chars, **kwargs)
            elif mode == "static_rag":
                result = exam_mode_static_rag.run_one(client, model, case,
                                                      max_chars=max_chars, **kwargs)
            elif mode == "static_rag_recency":
                result = exam_mode_static_rag_recency.run_one(client, model, case,
                                                              max_chars=max_chars, **kwargs)
            elif mode == "image":
                result = exam_mode_image.run_one(client, model, case,
                                                 max_chars=max_chars, **kwargs)
            elif mode == "rolling":
                result = exam_mode_rolling.run_one(client, model, case,
                                                   max_chars_per_window=max_chars, **kwargs)
            else:
                return {"exam_id": exam_id, "error": f"unknown_mode:{mode}"}

            result["exam_id"] = exam_id
            result["patient_id"] = case["patient_id"]
            result["gold"] = case["gold"]
            result["level"] = case["level"]
            result["correct"] = (result.get("chosen_option", "") == case["gold"])
            result["attempt"] = attempt + 1

            if result.get("chosen_option"):
                return result
            if not result.get("error"):
                return result
            last_error = result.get("error", "")

        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        finally:
            client.close()

        if attempt < max_retries - 1:
            time.sleep(3 * (attempt + 1))

    return {
        "exam_id": exam_id,
        "patient_id": case["patient_id"],
        "gold": case["gold"],
        "level": case["level"],
        "chosen_option": "",
        "correct": False,
        "error": f"all_{max_retries}_attempts_failed: {last_error}",
        "attempt": max_retries,
    }


# ── 断点续跑：加载已有结果 ────────────────────────────────────

def load_existing_results(mode: str, model: str, thinking: bool | None) -> dict[str, dict]:
    """扫描 output/ 目录，找到该模型+模式已成功完成的结果。
    
    只从 _full_ 文件中恢复，忽略 _test_ 文件。
    
    Returns:
        dict: exam_id -> result dict (仅成功的)
    """
    think_label = "default" if thinking is None else ("think" if thinking else "nothink")
    safe_model = model.replace("/", "_").replace(".", "_")
    # 只匹配 _full_ 开头的文件
    prefix = f"{mode}_{safe_model}_{think_label}_full_"

    existing: dict[str, dict] = {}
    for fp in sorted(OUTPUT_DIR.glob(f"{prefix}*.json")):
        try:
            with open(fp) as f:
                data = json.load(f)
            for r in data.get("results", []):
                eid = r.get("exam_id", "")
                # 只保留成功的结果（有选项且无 error）
                if eid and r.get("chosen_option") and not r.get("error"):
                    existing[eid] = r
        except (json.JSONDecodeError, IOError):
            continue

    # 也从 raw 文件中恢复（以防结果文件没来得及写）。
    # 每条 exam 可能对应多行：仅采纳 is_final_turn（缺省 true）的最后一轮解析出选项的行。
    raw_dir = OUTPUT_DIR / "raw"
    if raw_dir.exists():
        for fp in sorted(raw_dir.glob(f"{prefix}*_raw.jsonl")):
            try:
                last_final_parsed: dict[str, tuple[str, str, dict]] = {}
                with open(fp) as f:
                    for line in f:
                        entry = json.loads(line.strip())
                        eid = entry.get("exam_id", "")
                        resp = entry.get("api_response")
                        if not eid or resp is None:
                            continue
                        is_final = entry.get("is_final_turn", True)
                        if not is_final:
                            continue
                        msg = resp.get("choices", [{}])[0].get("message", {})
                        content = msg.get("content", "") or ""
                        rc = msg.get("reasoning_content", "") or ""
                        letter, reasoning = parse_answer(content, rc)
                        if not letter:
                            for tc in msg.get("tool_calls") or []:
                                if (tc.get("function") or {}).get("name") != "submit_answer":
                                    continue
                                raw_args = (tc.get("function") or {}).get("arguments") or "{}"
                                try:
                                    ta = json.loads(raw_args)
                                except json.JSONDecodeError:
                                    continue
                                cand = str(ta.get("chosen_option", "")).strip().upper()[:1]
                                if cand in ("A", "B", "C", "D"):
                                    letter = cand
                                    reasoning = str(ta.get("reasoning") or reasoning or "")
                                    break

                        if not letter:
                            continue

                        u = resp.get("usage", {})
                        last_final_parsed[eid] = (
                            letter,
                            reasoning,
                            {
                                "input": u.get("prompt_tokens", 0),
                                "output": u.get("completion_tokens", 0),
                                "total": u.get("prompt_tokens", 0) + u.get("completion_tokens", 0),
                            },
                        )

                for eid, (letter, reasoning, tokens) in last_final_parsed.items():
                    if eid not in existing:
                        existing[eid] = {
                            "exam_id": eid,
                            "chosen_option": letter,
                            "reasoning": reasoning,
                            "tokens": tokens,
                            "_recovered_from_raw": True,
                        }
            except (json.JSONDecodeError, IOError):
                continue

    if existing:
        print(f"\n📋 从 _full_ 文件中恢复了 {len(existing)} 条已完成结果")

    return existing


# ── 批量并发执行 ────────────────────────────────────────────

def run_mode(mode: str, model: str, cases: list[dict],
             concurrency: int = 10,
             sampling_params: dict | None = None,
             thinking: bool | None = None,
             model_cfg: dict | None = None,
             max_chars: int = 1_000_000,
             is_test: bool = False) -> tuple[list[dict], str]:

    run_tag = "test" if is_test else "full"

    # 断点续跑：仅对 full 模式生效
    existing: dict[str, dict] = {}
    if not is_test:
        existing = load_existing_results(mode, model, thinking)

    # 分离：已完成 vs 待跑
    completed_results = []
    pending_cases = []
    for c in cases:
        eid = c["exam_id"]
        if eid in existing:
            r = existing[eid]
            # 补全可能缺失的字段
            r.setdefault("patient_id", c["patient_id"])
            r.setdefault("gold", c["gold"])
            r.setdefault("level", c["level"])
            r["correct"] = (r.get("chosen_option", "") == c["gold"])
            completed_results.append(r)
        else:
            pending_cases.append(c)

    total = len(cases)
    already_done = len(completed_results)
    to_run = len(pending_cases)

    results = list(completed_results)  # 从已有结果开始
    done = already_done
    t0 = time.time()
    consecutive_errors = 0

    think_label = "默认" if thinking is None else ("开" if thinking else "关")
    print(f"\n{'='*60}")
    print(f"模式: {mode} | 模型: {model} | 总题数: {total}")
    print(f"已完成: {already_done} | 待跑: {to_run} | 并发: {concurrency}")
    if sampling_params:
        print(f"采样参数: {sampling_params}")
    print(f"Thinking: {think_label} | max_chars: {max_chars:,}")
    print(f"{'='*60}")

    if to_run == 0:
        print("所有题目已完成，无需重跑")
        correct = sum(1 for r in results if r.get("correct"))
        print(f"\n完成 {mode}: {correct}/{total} ({correct/total*100:.1f}%)")
        return results, ""

    # 流式 raw 文件
    think_label_file = "default" if thinking is None else ("think" if thinking else "nothink")
    ts_start = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = model.replace("/", "_").replace(".", "_")
    raw_dir = OUTPUT_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_fp = raw_dir / f"{mode}_{safe_model}_{think_label_file}_{run_tag}_{ts_start}_raw.jsonl"
    raw_file = open(raw_fp, "w")
    print(f"Raw 流式写入: {raw_fp}")

    per_case_timeout = float(os.environ.get("EVAL_CASE_TIMEOUT", "900"))

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {
            pool.submit(run_one_case, mode, model, c, 3,
                        sampling_params, thinking, model_cfg, max_chars): c["exam_id"]
            for c in pending_cases
        }
        for fut in as_completed(futures):
            eid = futures[fut]
            done += 1
            try:
                r = fut.result(timeout=per_case_timeout)
            except TimeoutError:
                r = {"exam_id": eid, "error": f"timeout_{per_case_timeout}s",
                     "chosen_option": "", "correct": False}
            except Exception as exc:
                r = {"exam_id": eid, "error": str(exc), "chosen_option": "",
                     "correct": False}

            # 流式写入 raw：多轮模式每条 API 一行（含 api_request + api_response）；单轮仍为 exam_id + api_response
            raw_turns = r.pop("_raw_api_turns", None)
            exam_id_safe = r.get("exam_id", "")
            if raw_turns:
                for row in raw_turns:
                    raw_entry = dict(row)
                    raw_entry["exam_id"] = exam_id_safe
                    raw_file.write(json.dumps(raw_entry, ensure_ascii=False) + "\n")
            else:
                raw_response = r.pop("_raw_api_response", None)
                raw_entry: dict = {"exam_id": exam_id_safe, "api_response": raw_response}
                if raw_response is not None:
                    raw_entry.setdefault("is_final_turn", True)
                raw_file.write(json.dumps(raw_entry, ensure_ascii=False) + "\n")
            raw_file.flush()

            results.append(r)

            # 检测连续错误（可能是 vLLM 崩溃）
            if r.get("error"):
                consecutive_errors += 1
            else:
                consecutive_errors = 0

            correct_so_far = sum(1 for x in results if x.get("correct"))
            elapsed = time.time() - t0
            mark = "✓" if r.get("correct") else "✗"
            print(f"  [{done}/{total}] {eid}: "
                  f"{mark} "
                  f"(选{r.get('chosen_option','?')}/答{r.get('gold','?')}) "
                  f"累计={correct_so_far}/{done} "
                  f"耗时={elapsed:.0f}s")

            # 如果连续 10 个错误，可能 vLLM 已崩溃，提前退出
            if consecutive_errors >= 10:
                print(f"\n⚠ 连续 {consecutive_errors} 个错误，疑似 vLLM 崩溃，提前退出")
                # 取消剩余任务
                for f in futures:
                    f.cancel()
                break

    raw_file.close()
    elapsed = time.time() - t0
    correct = sum(1 for r in results if r.get("correct"))
    errors = sum(1 for r in results if r.get("error"))
    print(f"\n完成 {mode}: {correct}/{total} ({correct/total*100:.1f}%), "
          f"{errors} 错误, {elapsed:.0f}s")
    return results, str(raw_fp)


# ── 保存结果 ────────────────────────────────────────────────

def save_results(mode: str, model: str, results: list[dict],
                 thinking: bool | None = None,
                 sampling_params: dict | None = None,
                 raw_file_path: str = "",
                 is_test: bool = False):
    think_label = "default" if thinking is None else ("think" if thinking else "nothink")
    run_tag = "test" if is_test else "full"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_model = model.replace("/", "_").replace(".", "_")
    base_name = f"{mode}_{safe_model}_{think_label}_{run_tag}_{ts}"

    fp = OUTPUT_DIR / f"{base_name}.json"

    # 备份机制：如果同名文件已存在（极少发生，同一秒内），备份旧文件
    if fp.exists():
        backup_dir = OUTPUT_DIR / "backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_fp = backup_dir / f"{fp.name}.bak"
        fp.rename(backup_fp)
        print(f"⚠ 已备份旧文件: {backup_fp}")

    total = len(results)
    correct = sum(1 for r in results if r.get("correct"))
    by_level: dict[str, dict] = {}
    for r in results:
        lv = r.get("level", "?")
        if lv not in by_level:
            by_level[lv] = {"total": 0, "correct": 0}
        by_level[lv]["total"] += 1
        if r.get("correct"):
            by_level[lv]["correct"] += 1

    for lv in by_level:
        t = by_level[lv]["total"]
        c = by_level[lv]["correct"]
        by_level[lv]["accuracy"] = round(c / t * 100, 1) if t else 0

    total_tokens = sum(r.get("tokens", {}).get("total", 0) for r in results)

    output = {
        "meta": {
            "mode": mode,
            "model": model,
            "thinking": "default" if thinking is None else thinking,
            "sampling_params": sampling_params or {},
            "total": total,
            "correct": correct,
            "accuracy": round(correct / total * 100, 1) if total else 0,
            "by_level": by_level,
            "total_tokens": total_tokens,
            "timestamp": ts,
            "version": "v9.2+local",
            "raw_file": raw_file_path,
        },
        "results": results,
    }

    for r in output["results"]:
        r.pop("conversation", None)
        r.pop("tool_calls_log", None)

    with open(fp, "w") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"结果已保存: {fp}")
    return fp, output["meta"]


# ── 主函数 ────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Benchmark 评测 v2（官方采样参数 + thinking开关 + 完整返回存储）")
    mode_help = (
        "固定模式: evidence,text,recent1d,image,static_rag,static_rag_recency,"
        "rolling,agent,all；"
        "recent 按周: recent{N}w（如 recent1w=最近7天, recent7w=最近49天），大小写不敏感"
    )
    parser.add_argument("--mode", required=True, help=mode_help)
    parser.add_argument("--model", required=True,
                        help="模型名称（需与 --served-model-name 一致）")
    parser.add_argument("--concurrency", type=int, default=10, help="并发数")
    parser.add_argument("--limit", type=int, default=0, help="限制题数(0=全部)")
    parser.add_argument("--max-chars", type=int, default=0,
                        help="EHR文本最大字符数(0=从model_config自动推断)")
    parser.add_argument("--exam-dir", type=str, default=None,
                        help="题目 JSON 目录（默认 data_example/）")

    # thinking 开关：三态
    think_group = parser.add_mutually_exclusive_group()
    think_group.add_argument("--thinking", action="store_true", default=None,
                             help="启用思考模式")
    think_group.add_argument("--no-thinking", dest="thinking", action="store_false",
                             help="关闭思考模式")
    args = parser.parse_args()

    try:
        args.mode = canonicalize_eval_mode(args.mode)
    except ValueError as exc:
        parser.error(str(exc))

    if args.mode not in STATIC_EVAL_MODES and recent_week_window_days(args.mode) is None:
        parser.error(
            f"未知的 --mode: {args.mode!r}；"
            "固定模式见 --help，按周请用 recent1w / recent7w 等形式"
        )

    # 加载模型配置
    model_cfg = load_model_config(args.model)
    thinking = args.thinking

    # 确定采样参数
    sampling_params = get_sampling_params(model_cfg, thinking)

    # 确定 max_chars
    if args.max_chars > 0:
        max_chars = args.max_chars
    elif model_cfg and model_cfg.get("max_input_tokens"):
        max_chars = int(model_cfg["max_input_tokens"] * 1.5)
    else:
        max_chars = 1_000_000

    # 打印配置
    print(f"\n{'='*60}")
    print(f"模型: {args.model}")
    rwd = recent_week_window_days(args.mode)
    if rwd is not None:
        wk = rwd // 7
        print(f"Recent 窗口: {args.mode} → {wk} 周 = {rwd} 天")
    if model_cfg:
        print(f"上下文长度: {model_cfg.get('context_length', '?')} tokens")
        print(f"最大输入: {model_cfg.get('max_input_tokens', '?')} tokens")
        print(f"最大输出: {model_cfg.get('max_output_tokens', '?')} tokens")
    print(f"采样参数: {sampling_params}")
    think_str = "默认(不传)" if thinking is None else ("开启" if thinking else "关闭")
    think_supported = model_cfg.get("thinking", {}).get("supported", False) if model_cfg else False
    print(f"Thinking: {think_str} (模型{'支持' if think_supported else '不支持'})")
    print(f"Max chars: {max_chars:,}")
    print(f"完整 API 返回: 保存到 output/raw/ 目录")
    print(f"{'='*60}")

    exam_dir = Path(args.exam_dir) if args.exam_dir else None
    cases = load_all_cases(exam_dir=exam_dir)
    is_test = args.limit > 0
    if is_test:
        cases = cases[:args.limit]
    print(f"加载 {len(cases)} 道题 {'(测试模式)' if is_test else '(完整模式)'}")
    lc = Counter(c["level"] for c in cases)
    print(f"L 分布: {dict(sorted(lc.items()))}")

    modes = list(KEEP_EVAL_MODES) if args.mode == "all" else [args.mode]

    all_meta = {}
    for mode in modes:
        results, raw_fp = run_mode(mode, args.model, cases, args.concurrency,
                           sampling_params, thinking, model_cfg, max_chars, is_test)
        fp, meta = save_results(mode, args.model, results, thinking, sampling_params,
                                raw_fp, is_test)
        all_meta[mode] = meta

    if len(modes) > 1:
        print(f"\n{'='*60}")
        print("汇总")
        print(f"{'='*60}")
        print(f"\n{'Method':<20s} {'L1':>8s} {'L2':>8s} {'L3':>8s} {'Overall':>10s}")
        print("-" * 50)
        for mode, meta in all_meta.items():
            by_lv = meta["by_level"]
            l1 = by_lv.get("L1", {}).get("accuracy", "--")
            l2 = by_lv.get("L2", {}).get("accuracy", "--")
            l3 = by_lv.get("L3", {}).get("accuracy", "--")
            print(f"{mode:<20s} {l1:>8} {l2:>8} {l3:>8} {meta['accuracy']:>10}")


if __name__ == "__main__":
    main()
