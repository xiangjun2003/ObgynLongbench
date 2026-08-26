"""
共享的答案解析 + LLM 调用工具
v2: 支持官方采样参数、thinking 开关、model_config 自动加载
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

_JSON_OPT_RE = re.compile(r'"chosen_option"\s*:\s*"([ABCD])"', re.I)
_LETTER_RE = re.compile(r'^["\']?([ABCD])["\']?\s*$', re.I)
_THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL)

MODEL_CONFIG_PATH = Path(__file__).resolve().parent / "modelconfig" / "model_config.json"


# ── model_config 加载 ──────────────────────────────────────

def load_model_config(model_name: str) -> dict | None:
    """从 model_config.json 加载指定模型的配置。"""
    if not MODEL_CONFIG_PATH.exists():
        print(f"⚠ 未找到 {MODEL_CONFIG_PATH}，将使用默认参数")
        return None
    with open(MODEL_CONFIG_PATH) as f:
        all_cfg = json.load(f)
    models = all_cfg.get("models", {})
    if model_name in models:
        return models[model_name]
    for k, v in models.items():
        if k.lower() == model_name.lower():
            return v
    print(f"⚠ model_config.json 中未找到模型 '{model_name}'，将使用默认参数")
    return None


def apply_thinking_chat_template_kwargs(
    payload: dict, thinking: bool | None, model_cfg: dict | None
) -> None:
    """按 model_cfg 写入 chat_template_kwargs（与官方 OpenAI-compatible 扩展体一致）。

    支持：
    - Qwen：`enable_thinking`
    - Gemma：`thinking` 布尔
    - DeepSeek-V4：`thinking` + `reasoning_effort`（评测侧 --thinking 时默认 high）
    """
    if thinking is None or not model_cfg:
        return
    think_cfg = model_cfg.get("thinking", {})
    if not think_cfg.get("supported"):
        return
    param_key = think_cfg.get("param_key", "enable_thinking")
    if param_key == "enable_thinking":
        payload["chat_template_kwargs"] = {"enable_thinking": thinking}
    elif param_key == "thinking":
        payload["chat_template_kwargs"] = {"thinking": thinking}
    elif param_key == "deepseek_v4":
        tmpl: dict = {}
        if thinking is True:
            tmpl["thinking"] = True
            tmpl["reasoning_effort"] = think_cfg.get("reasoning_effort") or "high"
        else:
            tmpl["thinking"] = False
        payload["chat_template_kwargs"] = tmpl


def get_sampling_params(model_cfg: dict | None, thinking: bool | None) -> dict:
    """根据模型配置和 thinking 开关，返回采样参数。"""
    default = {"temperature": 0.7, "top_p": 0.95}
    if model_cfg is None:
        return default
    if thinking is True and "sampling_think" in model_cfg:
        params = dict(model_cfg["sampling_think"])
    elif thinking is False and "sampling_no_think" in model_cfg:
        params = dict(model_cfg["sampling_no_think"])
    else:
        params = dict(model_cfg.get("sampling", default))
    if params.get("top_k", -1) == -1:
        params.pop("top_k", None)
    if params.get("repetition_penalty", 1.0) == 1.0:
        params.pop("repetition_penalty", None)
    return params


# ── 答案解析 ──────────────────────────────────────────────

def strip_thinking(content: str) -> str:
    """去掉 <think>...</think> 标签（qwen3.5 等 thinking 模型）"""
    return _THINK_RE.sub('', content).strip()


def parse_answer(content: str, reasoning_content: str = "") -> tuple[str, str]:
    """解析 LLM 返回的答案，支持 JSON / 纯文本 / thinking 模型格式。

    Args:
        content: 模型主输出
        reasoning_content: vLLM reasoning_content 字段（thinking 内容）
    """
    # 提取 think 块内容
    think_text = reasoning_content.strip() if reasoning_content else ""
    raw = (content or "").strip()
    if not think_text and "<think>" in raw:
        m = re.search(r'<think>(.*?)</think>', raw, re.DOTALL)
        if m:
            think_text = m.group(1).strip()

    text = strip_thinking(raw).strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

    # 1) 尝试 JSON 解析
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            raw_opt = str(obj.get("chosen_option") or obj.get("answer") or "").strip().upper()
            if raw_opt[:1] in "ABCD":
                reasoning = str(obj.get("reasoning") or obj.get("reasoning_chain") or "")
                if not reasoning or reasoning in ("...", "…"):
                    reasoning = think_text
                return raw_opt[:1], reasoning
    except json.JSONDecodeError:
        pass

    # 2) 正则匹配 JSON 中的 chosen_option
    m = _JSON_OPT_RE.search(text)
    if m:
        return m.group(1).upper(), think_text or text

    # 3) 行首字母
    m2 = _LETTER_RE.search(text[:20])
    if m2:
        return m2.group(1).upper(), think_text or text

    # 4) 独立行字母
    for line in text.split('\n'):
        line = line.strip()
        if len(line) <= 3 and line.upper() in ('A', 'B', 'C', 'D'):
            return line.upper(), think_text or text

    return "", think_text or text


# ── LLM 调用 ──────────────────────────────────────────────

def openai_chat_completions_relative_path(base_url: str | httpx.URL) -> str:
    """返回对 OpenAI 兼容 chat completions 的 POST 路径（不含 host）。

    常见误用：`httpx.Client(base_url='http://host:port/v1')` 再 ``post('/v1/chat/completions')``，
    httpx 会合并成 ``/v1/v1/chat/completions`` → 404。若 base 的 path 以 ``/v1`` 结尾，应只 post
    ``/chat/completions``。
    """
    path = (urlparse(str(base_url)).path or "").rstrip("/")
    if path.endswith("/v1"):
        return "/chat/completions"
    return "/v1/chat/completions"


def chat_completions_post_path(client: httpx.Client) -> str:
    return openai_chat_completions_relative_path(client.base_url)


def build_chat_completion_payload(
    model: str,
    messages: list[dict],
    max_tokens: int = 8192,
    tools: list | None = None,
    temperature: float | None = None,
    sampling_params: dict | None = None,
    thinking: bool | None = None,
    model_cfg: dict | None = None,
) -> dict:
    """构造 /v1/chat/completions 请求体（与 chat_completion POST 一致）。"""
    payload: dict = {"model": model, "messages": messages, "max_tokens": max_tokens}

    if sampling_params:
        payload.update(sampling_params)
    if temperature is not None:
        payload["temperature"] = temperature
    elif os.environ.get("EXAM_TEMPERATURE") is not None:
        payload["temperature"] = float(os.environ["EXAM_TEMPERATURE"])

    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    apply_thinking_chat_template_kwargs(payload, thinking, model_cfg)

    return payload


def chat_completion_with_request(
    client: httpx.Client,
    model: str,
    messages: list[dict],
    max_tokens: int = 8192,
    tools: list | None = None,
    temperature: float | None = None,
    sampling_params: dict | None = None,
    thinking: bool | None = None,
    model_cfg: dict | None = None,
) -> tuple[dict, dict]:
    """调用 chat completions，返回 (请求体快照, 响应 JSON)。

    请求体快照为成功那一次 POST 时已序列化的 payload，便于写入 raw。
    """
    payload = build_chat_completion_payload(
        model, messages, max_tokens=max_tokens, tools=tools,
        temperature=temperature, sampling_params=sampling_params,
        thinking=thinking, model_cfg=model_cfg,
    )
    last_exc = None
    for attempt in range(3):
        try:
            request_snapshot = json.loads(json.dumps(payload))
            resp = client.post(chat_completions_post_path(client), json=payload)
            resp.raise_for_status()
            return request_snapshot, resp.json()
        except (httpx.HTTPStatusError, httpx.TimeoutException,
                httpx.ConnectError, httpx.RemoteProtocolError) as e:
            last_exc = e
            if isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500:
                if e.response.status_code == 400:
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
                raise
            if attempt < 2:
                time.sleep(5 * (attempt + 1))
    raise last_exc  # type: ignore


def chat_completion(client: httpx.Client, model: str, messages: list[dict],
                    max_tokens: int = 8192, tools: list | None = None,
                    temperature: float | None = None,
                    sampling_params: dict | None = None,
                    thinking: bool | None = None,
                    model_cfg: dict | None = None) -> dict:
    """统一的 chat completion 调用。

    Args:
        sampling_params: 官方推荐采样参数 dict
        thinking: True=开启thinking, False=关闭, None=不传
        model_cfg: 模型配置，用于确定 thinking param_key
    """
    _, data = chat_completion_with_request(
        client, model, messages, max_tokens=max_tokens, tools=tools,
        temperature=temperature, sampling_params=sampling_params,
        thinking=thinking, model_cfg=model_cfg,
    )
    return data
