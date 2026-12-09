# scimmr.evaluation

`scimmr.evaluation` 负责消费 `scimmr.inference` 的运行结果，输出逐样本评测结果和聚合统计。

## 目录结构

- `cli.py`
  - `python -m scimmr.evaluation` 的入口。
- `core/`
  - `evaluation_loader.py`：把 QA 输出和 run 记录整理成评测样本。
  - `evaluation_runner.py`：串起评测主流程、落盘和聚合。
  - `evaluation_schemas.py`：评测数据结构。
  - `graders.py`：规则打分和 LLM judge。
  - `query_profile.py`：query profile 规则分类。
- `tests/`
  - 评测模块对应测试。

## 常用命令

```bash
python -m scimmr.evaluation evaluate \
  --input-dir data/output/run/<run_batch_name> \
  --skip-judge
```

只运行正确性与证据/claim 覆盖度评测：

```bash
python -m scimmr.evaluation evaluate \
  --input-dir data/output/run/<run_batch_name> \
  --judge-model "$JUDGE_MODEL" \
  --judge-base-url "$OPENAI_BASE_URL" \
  --judge-api-key "$OPENAI_API_KEY" \
  --judge-profile accuracy-coverage
```

默认输出目录为 `data/output/evaluation/<run_model>_<run_mode>_<judge_model_or_no_judge>_<timestamp>/<discipline>/<article>/`。

更多结构说明见 [CODE_LOGIC.md](./CODE_LOGIC.md)。
