# llm_as_judge

评审入口：`llm_as_judge_support_evidence_sample.py`。

对照题目里的 `support_evidence`（经 cutoff / scrub 过滤），给考生 `reasoning` 打 **0–5** 分，看推理有没有真正用上这些证据。

## 输入

需要两份数据，按 `exam_id` 对齐：

| 来源 | 默认 | 内容 |
|---|---|---|
| `--exam-dir` | `data_example/` | 原题（题干、选项、`support_evidence`、scrub） |
| `--results-json` | 必填 | `run_eval` 产出：`chosen_option`、`reasoning` |

`data_example/` 里各有一份示例：

- `example-01_R-gdm-fpg.json`：题目
- `text_example-model_nothink_full_example.json`：对应的评测结果

评审模型看到的是：题干 + 选项、过滤后的关键证据、考生选项与推理。看不到被 scrub 的诊断 / 医嘱。

## 运行

```bash
export LLM_BASE_URL=http://localhost:8000/v1
export LLM_API_KEY=dummy

python3 llm_as_judge_support_evidence_sample.py \
  --results-json data_example/text_example-model_nothink_full_example.json \
  --exam-dir data_example \
  --judge-model claude-sonnet-5 \
  --temperature 0 \
  --concurrency 20
```

常用参数：`--sample N --seed 42` 抽样；`--only-incorrect` 只评错题；`--limit N` 截断前 N 条。默认温度 0。

输出默认写到 `output/judge_support_evidence_<stem>_<judge-model>_<时间戳>.json`。

## 代码结构

| 文件 | 作用 |
|---|---|
| `llm_as_judge_support_evidence_sample.py` | 评审入口 |
| `exam_adapter_enhance.py` | 读题、`build_evidence_input` |
| `answer_parser.py` | API 调用与解析 |
| `data_example/` | 示例题 + 示例评测结果 |
