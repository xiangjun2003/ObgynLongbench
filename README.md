# ObgynLongbench

妇产科长病历问答评测：先让模型在可见 EHR 上作答，再用 LLM-as-judge 衡量其推理有没有用上题目给出的关键证据。

```
ObgynLongbench/
├── evaluation/      # 作答评测
└── llm_as_judge/    # 证据利用度评审
```

## 两条流水线

1. **evaluation**：`run_eval.py --mode …` 读题目 JSON，按策略拼上下文，调用模型，写出带 `chosen_option` / `reasoning` 的结果。
2. **llm_as_judge**：`llm_as_judge_support_evidence_sample.py` 读评测结果 + 原题，对 `reasoning` 相对 `support_evidence` 打 0–5 分。

两边默认数据根目录都是各自的 `data_example/`。正式数据用 `--exam-dir`（评测）和 `--results-json` + `--exam-dir`（judge）指向即可。

## 题目约定

- 文件名：`{patient_id}_{rule_id}.json`
- 模型可见病历在 `ehr.events`；答案泄漏项（诊断、处置医嘱等）不进可见 EHR，记在 `_answer.precise_scrub_targets`
- `_answer.support_evidence` 是 evidence 模式与 judge 对照用的关键证据（会再按 cutoff / scrub 过滤）

示例题：`example-01_R-gdm-fpg.json`（虚构病历，非真实患者）。

## 环境

```bash
export LLM_BASE_URL=http://localhost:8000/v1   # 或兼容 OpenAI 的网关
export LLM_API_KEY=dummy
```

评测侧也可对非 GPT 模型使用 `TEST_LLM_BASE_URL` / `TEST_LLM_API_KEY`。

更细的模式列表与 judge 参数见：

- [evaluation/README.md](evaluation/README.md)
- [llm_as_judge/README.md](llm_as_judge/README.md)
