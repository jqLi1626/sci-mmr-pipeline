# `scimmr.construction` 运行说明

`scimmr.construction` 负责论证图构建、QA 生成和可视化。模型运行和评测入口为：

- `python -m scimmr.inference run ...`
- `python -m scimmr.evaluation evaluate ...`

## 默认目录

- 输入根目录：`data/paper_inputs/`
- 输出根目录：`data/output/`

阶段输出布局：

```text
graph/<timestamp>/<discipline>/<article>/
qa/<timestamp>/<discipline>/<article>/
```

## 典型用法

### 1. 抽取 graph

```bash
python -m scimmr.construction extract \
  --input-dir data/paper_inputs/computer
```

### 2. 生成 QA

```bash
python -m scimmr.construction qa-build \
  --input-dir data/output/graph/<graph_timestamp>
```

### 3. 运行答题

```bash
python -m scimmr.inference run \
  --input-dir data/output/qa/<qa_timestamp> \
  --model "$RUN_MODEL" \
  --base-url "$OPENAI_BASE_URL" \
  --api-key "$OPENAI_API_KEY"
```

### 4. 运行评测

```bash
python -m scimmr.evaluation evaluate \
  --input-dir data/output/run/<run_batch_name> \
  --judge-model "$JUDGE_MODEL" \
  --judge-base-url "$OPENAI_BASE_URL" \
  --judge-api-key "$OPENAI_API_KEY"
```

只跑规则诊断：

```bash
python -m scimmr.evaluation evaluate \
  --input-dir data/output/run/<run_batch_name> \
  --skip-judge
```

## 输入粒度

这 4 个阶段命令都接受“一个目录”，并自动递归发现当前阶段的可运行目标。

例如：

- `extract` 可以从 `paper_inputs` 根目录、学科目录或单篇文章目录开始
- `qa-build` 可以从 `graph` 根目录、时间批次目录、学科目录或单篇文章目录开始
- `scimmr.inference run` 可以从 `qa` 根目录、时间批次目录、学科目录、文章目录或单个 candidate 目录开始
- `scimmr.evaluation evaluate` 可以从 `run` 根目录、时间批次目录、学科目录、文章目录或单个候选结果目录开始

## 说明

- `evaluate` 从 `run` 目录的 `run_record.json` 读取 `qa_json`。
- 原始论文和运行产物通过显式输入目录提供；公开仓库提供管线代码。
