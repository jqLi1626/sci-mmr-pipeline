# Viz 模块代码逻辑

## 1. 模块目标

`core/viz/` 只负责把现有 JSON 结果渲染成 HTML，不负责改写 graph 或 QA 数据。

## 2. 文件分工

- `graph_html.py`
  - 渲染 `argument_graph.json`
  - 负责交互图、节点详情、gallery 等
- `qa_html.py`
  - 渲染 `multihop_qa_output.json`
  - 负责题面、标准答案、trajectory、子图和 ref gallery
  - 若缺少 `llm_standard_answer`，会回退读取 `gold_derivation.preferred_claim_trajectory`（再不行读 `preferred_claim_execution_plan`）来补页面展示所需的轨迹与最终 claim 文本
- `trajectory_review_html.py`
  - 渲染更偏“审阅”的 QA 页面
  - 聚焦 rubric、rewrite 过程、step 级证据对话
- `qa_common.py`
  - QA HTML 共享的小型 helper
- `edge_gallery.py`
  - 图边相关展示辅助

## 3. 设计边界

viz 层有三个原则：

- 输入只读
- 尽量直接消费最终 JSON，而不是重新推理业务语义
- 展示层允许做轻度格式整理，但不应偷偷修业务数据
- graph/qa JSON 里的相对路径（例如相对 `content_list_path`、`reference_media/...`）都应按“相对于当前 JSON 所在目录”解析

例如：

- alias 展示可以在页面上重新组织
- 图片可以转 data URL 嵌入
- 但不会在这里重新挑 candidate、重算 witness，或改写 QA 根级选择语义

## 4. 三类页面差异

### `graph_html.py`

适合看：

- 全图节点/边结构
- ref 节点和 evidence/claim 的连接关系
- 基础调试

### `qa_html.py`

适合看：

- 最终题面
- 当前默认入口 candidate 的标准答案
- reasoning trajectory
- 当前任务实际涉及的 ref gallery
- 图表内容本身与 step-level bbox overlay

### `trajectory_review_html.py`

适合看：

- planner 对话
- rubric 打分
- rewrite 尝试
- 每一步证据与标准答案摘要

它比普通 QA HTML 更偏内部审阅，不是对外展示页。
