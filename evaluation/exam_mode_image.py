"""
exam_mode_image — 将 EHR 文本渲染为图片，输入 VL 模型答题

设计逻辑：
  1. 用 exam_adapter_base 生成全量 EHR 纯文本
  2. 用 Pillow 将文本分页渲染为灰度 PNG 图片
  3. 以 base64 编码发送给 VL 模型（Qwen3-VL / Qwen3.5-VL）
  4. 题目 prompt 仍以文本形式发送

图片参数设计（针对 Qwen3-VL 系列）：
  - 默认页面大小 784×560 (28*28 × 28*20)
  - 每张图的 visual tokens = 28×20 = 560
  - 字体 16px，每页约 45 字符 × 28 行 ≈ 1260 字符
  - 100k token EHR (~50k 字符) → ~40 页 → ~22k visual tokens
  - 远低于 256 张图片上限和 100k 上下文限制
"""
from __future__ import annotations

import base64
import io
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import httpx

from exam_adapter_base import build_text_input, format_question
from answer_parser import parse_answer as _parse_answer, chat_completion as _chat

_FONT_CANDIDATES = [
    str(Path(__file__).resolve().parent / "fonts" / "NotoSansSC.ttf"),
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
]

_cached_font = None


def _get_font(size: int = 16):
    """加载支持中文的字体，优先从项目 fonts/ 目录。"""
    global _cached_font
    if _cached_font is not None and _cached_font[0] == size:
        return _cached_font[1]

    from PIL import ImageFont
    for fp in _FONT_CANDIDATES:
        if os.path.exists(fp):
            font = ImageFont.truetype(fp, size)
            _cached_font = (size, font)
            return font
    raise FileNotFoundError(
        f"未找到中文字体。请将 CJK 字体放置于以下路径之一：\n"
        + "\n".join(f"  - {p}" for p in _FONT_CANDIDATES)
    )


def _build_char_width_table(text: str, font) -> dict[str, float]:
    """预计算文本中所有唯一字符的像素宽度。"""
    return {ch: font.getlength(ch) for ch in set(text)}


def _wrap_text_to_lines(text: str, max_width: int, font) -> list[str]:
    """按字体实际像素宽度换行，保留原有换行符。

    使用预计算字符宽度表，O(n) 线性扫描。
    """
    cw = _build_char_width_table(text, font)
    result = []
    for paragraph in text.split("\n"):
        if not paragraph:
            result.append("")
            continue
        line_start = 0
        cur_width = 0.0
        for i, ch in enumerate(paragraph):
            w = cw.get(ch, font.getlength(ch))
            if cur_width + w > max_width and i > line_start:
                result.append(paragraph[line_start:i])
                line_start = i
                cur_width = w
            else:
                cur_width += w
        result.append(paragraph[line_start:])
    return result


def _render_single_page(args: tuple) -> bytes:
    """渲染单页（顶层函数，供 ProcessPoolExecutor 调用）。"""
    from PIL import Image, ImageDraw, ImageFont

    page_lines, page_width, page_height, font_size, margin, line_spacing = args
    line_height = font_size + line_spacing
    font = _get_font(font_size)

    img = Image.new("L", (page_width, page_height), 255)
    draw = ImageDraw.Draw(img)
    y = margin
    for line in page_lines:
        draw.text((margin, y), line, fill=0, font=font)
        y += line_height
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def render_text_to_images(
    text: str,
    page_width: int = 784,
    page_height: int = 560,
    font_size: int = 16,
    margin: int = 20,
    line_spacing: int = 4,
    max_images: int = 200,
    render_workers: int = 5,
) -> tuple[list[bytes], int]:
    """将长文本渲染为多页灰度 PNG 图片。

    不限制渲染页数，先完成全部分页，超出 max_images 时取
    前 max_images//3 页 + 分隔页 + 后 (max_images - max_images//3 - 1) 页。
    使用 render_workers 个线程并行渲染。

    Returns:
        (images, total_pages) — total_pages 为分页总数（选页前）
    """
    font = _get_font(font_size)
    usable_w = page_width - 2 * margin
    usable_h = page_height - 2 * margin

    line_height = font_size + line_spacing
    lines_per_page = usable_h // line_height

    all_lines = _wrap_text_to_lines(text, usable_w, font)

    page_groups: list[list[str]] = []
    for i in range(0, len(all_lines), lines_per_page):
        page_groups.append(all_lines[i : i + lines_per_page])

    total_pages = len(page_groups)

    if total_pages > max_images:
        head_n = max_images // 3
        tail_n = max_images - head_n - 1
        skipped = total_pages - head_n - tail_n
        sep_line = f"[... 中间 {skipped} 页已省略，保留最近病历 ...]"
        page_groups = page_groups[:head_n] + [[sep_line]] + page_groups[-tail_n:]

    render_args = [
        (pl, page_width, page_height, font_size, margin, line_spacing)
        for pl in page_groups
    ]

    images = [_render_single_page(a) for a in render_args]

    return images, total_pages


def _images_to_content(images: list[bytes], question_text: str) -> list[dict]:
    """构建 VL 模型的 multi-modal content 列表。"""
    content: list[dict] = []
    for img_bytes in images:
        b64 = base64.b64encode(img_bytes).decode("ascii")
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })
    content.append({"type": "text", "text": question_text})
    return content


def _compute_image_budget(
    model_cfg: dict | None,
    page_width: int,
    page_height: int,
    font_size: int,
    margin: int = 20,
    line_spacing: int = 4,
    hard_max: int = 200,
) -> tuple[int, int]:
    """根据模型上下文计算最大图片数和对应的最大字符数。

    Returns:
        (max_images, max_chars_for_ehr)
    """
    if model_cfg and model_cfg.get("max_input_tokens"):
        context_budget = int(model_cfg["max_input_tokens"])
    else:
        context_budget = 90_000

    visual_tokens_per_image = (page_width // 28) * (page_height // 28)
    prompt_reserve = 1500
    available = context_budget - prompt_reserve
    max_by_context = max(10, available // visual_tokens_per_image)
    effective_max = min(hard_max, max_by_context)

    usable_w = page_width - 2 * margin
    usable_h = page_height - 2 * margin
    avg_char_width = font_size * 0.7
    chars_per_line = int(usable_w / avg_char_width)
    lines_per_page = usable_h // (font_size + line_spacing)
    chars_per_page = chars_per_line * lines_per_page
    max_chars = effective_max * chars_per_page

    return effective_max, max_chars


def run_one(
    client: httpx.Client,
    model: str,
    case: dict,
    *,
    sampling_params: dict | None = None,
    thinking: bool | None = None,
    model_cfg: dict | None = None,
    max_chars: int = 0,
    page_width: int = 784,
    page_height: int = 560,
    font_size: int = 16,
    max_images: int = 200,
    render_workers: int = 5,
) -> dict[str, Any]:
    """对一道题执行 image 模式评测。"""
    budget_images, _ = _compute_image_budget(
        model_cfg, page_width, page_height, font_size, hard_max=max_images)

    ehr_text = build_text_input(case, max_chars=max_chars if max_chars > 0 else 10_000_000)
    question = format_question(case)

    images, total_pages = render_text_to_images(
        ehr_text,
        page_width=page_width,
        page_height=page_height,
        font_size=font_size,
        max_images=budget_images,
        render_workers=render_workers,
    )

    system = (
        "你是资深产科主治医师。以下图片是患者的电子病历记录（文本渲染为图片）。\n"
        "请仔细阅读所有图片中的病历内容，根据题目作答。\n"
        "输出必须是**单行 JSON 对象**，不要有 markdown 代码块，键为："
        'chosen_option（字符串 "A"|"B"|"C"|"D"）、reasoning（简短中文理由）。'
    )
    user_text = f"## 题目\n{question}\n\n请输出 JSON。"
    user_content = _images_to_content(images, user_text)

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]

    max_tokens = 32768 if thinking else 8192

    try:
        data = _chat(
            client, model, messages, max_tokens=max_tokens,
            sampling_params=sampling_params, thinking=thinking,
            model_cfg=model_cfg,
        )
    except Exception as exc:
        return {
            "chosen_option": "",
            "error": f"{type(exc).__name__}: {exc}",
            "tokens": {"input": 0, "output": 0, "total": 0},
        }

    msg = data["choices"][0]["message"]
    content_text = msg.get("content") or ""
    reasoning_content = msg.get("reasoning_content") or ""
    letter, reasoning = _parse_answer(content_text, reasoning_content)

    u = data.get("usage") or {}
    visual_tokens_est = len(images) * (page_width // 28) * (page_height // 28)
    return {
        "chosen_option": letter,
        "reasoning": reasoning,
        "tokens": {
            "input": int(u.get("prompt_tokens") or 0),
            "output": int(u.get("completion_tokens") or 0),
            "total": int(u.get("prompt_tokens") or 0) + int(u.get("completion_tokens") or 0),
        },
        "ehr_chars": len(ehr_text),
        "num_images": len(images),
        "total_pages": total_pages,
        "visual_tokens_est": visual_tokens_est,
        "_raw_api_response": data,
    }
