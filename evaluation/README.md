# evaluation

作答评测入口：`run_eval.py`。默认从 `data_example/` 读题。

## 模式

| `--mode` | 实现 | 上下文 |
|---|---|---|
| `text` | `exam_mode_text.py` | 全量可见 EHR |
| `recent1d` / `recent{N}w` | `exam_mode_recent.py` | 最近 1 天 / N 周 |
| `evidence` | `exam_mode_evidence.py` | 过滤后的 `support_evidence` |
| `image` | `exam_mode_image.py` | EHR 渲染为图，给 VL 模型 |
| `static_rag` | `exam_mode_static_rag.py` | 按题检索病历片段 |
| `static_rag_recency` | `exam_mode_static_rag_recency.py` | 检索 + 近因加权 |
| `rolling` | `exam_mode_rolling.py` | 按时间窗滚动摘要 |
| `agent` | `exam_mode_agent.py` | 工具：`get_overview` / `search_ehr` / `submit_answer` |
| `all` | — | 上面固定模式各跑一遍（不含 `recent{N}w`） |

## 运行

```bash
export LLM_BASE_URL=http://localhost:8000/v1
export LLM_API_KEY=dummy

python3 run_eval.py --mode text --model Qwen3.5-4B --concurrency 20 --no-thinking
python3 run_eval.py --mode recent1w --model Qwen3.5-4B --concurrency 20 --no-thinking
python3 run_eval.py --mode all --model Qwen3.5-4B --concurrency 20 --no-thinking
```

换正式题库：`--exam-dir /path/to/exams`。结果写到 `output/`，完整 API 返回在 `output/raw/`。

`static_rag` / `static_rag_recency` / `agent` 需要 embedding 检索：

```bash
python3 precompute_embeddings.py
python3 embedding_server.py --port 8901
export EMBEDDING_SERVER_URL=http://localhost:8901
```

## 代码结构

| 文件 | 作用 |
|---|---|
| `exam_adapter_base.py` | 读题、拼 text / recent 等 EHR 文本 |
| `exam_adapter_enhance.py` | 在 base 上增强异常判定，并提供 `build_evidence_input` |
| `answer_parser.py` | 采样参数、API 调用、答案解析 |
| `ehr_rag_index.py` / `ehr_narrativizer.py` | 分块与检索 |
| `precompute_embeddings.py` / `embedding_server.py` | RAG 缓存与检索服务 |
| `modelconfig/model_config.json` | 各模型上下文与采样配置 |
| `data_example/` | 示例题，`{patient_id}_{rule_id}.json` |

题目 JSON 中：`ehr.events` 仅为模型可见病历；诊断、医嘱等泄漏项放在 `_answer.precise_scrub_targets`，不进入可见 EHR。
