# CLI 代码逻辑

## 1. 主目标

`scimmr/construction/cli/main.py` 负责建图和构造 QA：

1. `extract`
2. `qa-build`

另外还保留：

- `extract-viz`
- `viz`
- `qa-viz`
- manual reference 相关命令
- `title-override-review`
- `benchmark-subfigure-review`
- `audit-mix`

它的职责不是做业务推理，而是把“一个输入目录”收束成一批可运行目标，并把输出统一落到固定目录结构。

## 2. 默认目录规则

默认输入根目录：

```text
data/paper_inputs/
```

默认输出根目录：

```text
data/output/
```

两个构造阶段的默认布局：

```text
graph/<timestamp>/<discipline>/<article_dir>/
qa/<timestamp>/<discipline>/<article_dir>/
```

每次运行一个阶段，都会生成自己的新时间戳批次目录。

其中 `article_dir` 使用标题与 `article_id` 组合的稳定目录名：

- 先查 `article_title_manual_overrides.csv`
- 再查 article taxonomy 的 `title`
- 都拿不到有效标题时回退原始 `article_id`
- 若拿到标题，则目录写成 `sanitized_title__article_id__{article_id}`

这样目录对人可读，但代码仍能从固定 marker 后面恢复出真实 `article_id`。

## 3. CLI 里真正做的事

可以把主逻辑分成 4 层：

1. 路径规则
   - `_paper_inputs_root()`
   - `_default_output_root()`
   - `_stage_batch_root()`
   - `_default_stage_output_dir()`
2. 输入扫描
   - `_discover_extract_targets()`
   - `_discover_graph_targets()`
3. 单篇任务包装
   - `_run_extract_job()`
   - `_build_qa_json()`
4. 批量阶段命令
   - `cmd_extract()`
   - `cmd_qa_build()`
5. 本地审阅命令
   - `cmd_manual_ref_review()`
   - `cmd_title_override_review()`
   - `cmd_benchmark_subfigure_review()`

核心思路是：用户只给 `--input-dir`，CLI 自己递归找这一层能跑的实体。

## 4. 四个阶段分别如何识别输入

### `extract`

扫描 `content_list_v2.json`，支持从：

- `paper_inputs` 根目录
- 学科目录
- 单篇文章目录

推断出的单位是 `(discipline, article, content_list_path)`。

### `qa-build`

扫描 `argument_graph.json`，支持从：

- `graph` 根目录
- 某个时间批次目录
- 学科目录
- 单篇文章目录

推断出的单位是 `(discipline, article, graph_path)`。

显式传 `--references` 时，CLI 直接把这组 ref 透传给 pipeline；如果用户同时把 `--min-figures/--max-figures` 设成 `1`，单 ref 烟测应当允许通过，不应在 CLI 入口被强行抬回 `>=2`。

`qa-build` 支持 `--skip-standard-answer`：保留 question / rubric / rewrite 生成，但跳过 `llm_standard_answer` 与 trajectory 阶段，适合只抽样看题面时使用。

## 5. 对下游模块的接线关系

- `extract` 调 `core.graph.extract.run_argument_extract()`
- `qa-build` 调 `core.qa.pipeline.run_pipeline()`

因此 `scimmr.construction` 只统一 graph/qa 两个阶段的目录协议和批量调度。答题与评测已经分别交给 `scimmr.inference` 和 `scimmr.evaluation`。

## 6. QA 落盘特点

### QA

每篇文章目录下直接拆出 candidate 子目录：

```text
qa/<timestamp>/<discipline>/<article>/
  candidate_01/multihop_qa_output.json
  candidate_01/multihop_qa_output.html
```

## 7. 接口约束

`scimmr.construction` 暴露 graph/qa 构造命令；运行和评测分别由 `scimmr.inference` 与
`scimmr.evaluation` 提供。

输入和输出应遵循仓库定义的目录结构，再调用三个包各自的 CLI。

## 8. 本地审阅命令

### `manual-ref-review`

启动 PDF 框选标注服务，面向“补齐 manual reference candidates”。

### `title-override-review`

启动标题覆写审阅服务，面向 `article_title_manual_overrides.csv`：

- 逐条展示 `discipline/article_id/current_title/reason`
- 尝试根据 `source_markdown_path` 定位本地 PDF
- 无 PDF 时仍保留该条，但在页面中标红提示
- 保存时直接回写 CSV 的 `override_title` 列

### `benchmark-subfigure-review`

启动 benchmark 图片子图数标注服务，面向 `data/output/qa/benchmark` 这类目录：

- 递归按固定布局扫描 `benchmark/<discipline>/<article>/images/*.png`
- 单页展示图片，逐张填写 `subfigure_count`
- 保存时写入一个 JSON 标注文件；默认是 `<root>/subfigure_annotations.json`
