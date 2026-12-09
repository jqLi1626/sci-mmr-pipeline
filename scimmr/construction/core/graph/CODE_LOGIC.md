# Graph 模块代码逻辑

## 1. 模块目标

`core/graph/` 负责把 `content_list_v2.json` 变成合格的 `argument_graph.json`。

主链路分成两轮：

1. 第一轮只抽语义图
   - 产出 `claim / evidence / figure_ref / table_ref / established_basis`
   - ref 先用临时 `graph_ref_*`
2. 第二轮把图里的 ref 绑定到真实候选图表
   - 当前主链只接受人工标注候选 `manual_reference_candidates`
   - unresolved ref 会触发整图重建，而不是带悬空 ref 落盘
   - 绑定成功后会把最终 ref 图像物化到文章输出目录下的 `reference_media/`
3. ref 绑定后做视觉 evidence 改写
   - 为每条 evidence 生成 `visual_evidence_text`
   - 保留 `visual_support_status` 作为轻量状态标记
   - 其他 visual rewrite 审计字段已不再写入主产物

## 2. 文件分工

- `extract.py`
  - 主编排文件。
  - 负责抽图、ref linking、视觉 evidence 改写、context 回填、产物落盘。
- `normalize.py`
  - 规范化和清洗图结构。
  - 包括边拆分、去重、节点清洗、无主 evidence 裁剪。
- `repair.py`
  - 修复不合法边关系。
  - 定位是“纠偏”，不是重新生成整图。
- `minimality.py`
  - 可选最小性审计。
  - 不属于默认主链路，但可以对图结构做额外审查。
- `prompts.py`
  - graph 侧 prompt wrapper。
  - 真正的学科 prompt 文本在 `prompts/<discipline>/graph.py`。

## 3. `extract.py` 的内部阶段

可以按下面顺序读：

1. 原始抽图
   - `extract_argument_graph_raw()`
2. ref 节点收集与上下文整理
   - `_graph_reference_nodes()`
   - `_graph_ref_context()`
   - `_graph_ref_payload()`
3. 批量文本匹配
   - `link_reference_nodes_batch_raw()`
   - `_normalize_reference_link_matches()`
   - `_sanitize_reference_links()`
4. 视觉复核
   - `_reference_link_needs_review()`
   - `_review_candidates_for_graph_ref()`
   - `review_reference_link_visual_raw()`
5. 最终 ref 合并回图
   - `_apply_reference_resolution()`
6. 视觉 evidence 改写
   - `rewrite_reference_evidence_visual_raw()`
   - `_rewrite_evidence_with_visual_references()`
   - 这里也按 graph 输出目录解析相对 `media_path`，不能把 `reference_media/...` 当成进程当前目录相对路径
7. 整体主循环
   - `_run_argument_extract_impl()`
   - `run_argument_extract()`

## 4. 图模块的关键约束

- `evidence -> proven_by -> ref` 是硬约束。
- `established_basis` 通过 `claim -> supported_by -> established_basis` 参与结论推导；每条视觉 evidence 对应一个图表来源。
- QA 只消费最终真实 ref，不消费临时 `graph_ref_*`。
- 最终 ref 节点以真实 candidate 信息为准：
  - `caption_text`
  - `doc_order`
  - `media_path`
  - `media_path` 优先序列化成相对文章输出目录的路径，例如 `reference_media/cand_003.png`
  - `content_list_path` 也按相对当前 graph 输出目录写入，避免 `argument_graph.json` 绑定作者本机绝对路径
  - `attributes.citation`
- 若多个 `graph_ref` 指向同一 candidate，需要 merge 成一个最终 ref 节点。
- 若 citation family 明显冲突，不允许直接吞掉，需要打回复核。
- citation family 目前会区分 `Table N` 与 `Extended Data Table N`，避免 extended data 表格被错误链接到主文 table。
- 文本 ref linking 只作为候选召回与初选；figure-grounded QA 侧真正使用的 evidence 文本优先来自 `visual_evidence_text`。
- 视觉 evidence 改写不直接删除 weak/unsupported evidence，以免破坏 claim 的组合支撑关系；后续 QA/candidate selection 可按 `visual_support_status` 再过滤。

## 5. 为什么 `extract.py` 很大

这个文件大，不是因为逻辑没拆，而是它承担了 graph stage 的完整事务边界：

- LLM 抽取
- deterministic candidate 准备
- 文本 linking
- 多模态复核
- unresolved ref 重试
- context 抽取
- token usage 汇总
- 产物与 debug 文件落盘

如果后面要继续拆，优先可以考虑按“ref linking 子流程”和“落盘/debug 子流程”拆分，而不是把纯 orchestrator 再细切成很多薄文件。
