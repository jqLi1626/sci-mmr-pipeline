# `scimmr.construction.tools`

`tools/` 只放围绕 Sci-MMR 论文主链路的轻量辅助命令。它们不负责核心编排，
也不要求把论文语料或运行产物提交到仓库。

## 公开保留的工具

| 工具 | 用途 |
| --- | --- |
| `export_reference_candidates.py` | 从解析后的论文输入导出人工图表/表格 grounding 材料。 |
| `standardize_other_inputs.py` | 将额外论文输入整理为统一的 `paper_inputs` 布局。 |
| `audit_content_list_types.py` | 检查解析结果中的 block 类型和媒体引用。 |
| `prepare_manual_ref_random_sample.py` | 为四个学科抽取可复核的人工 grounding 样本。 |
| `build_bench235_subgraph_source_locations.py` | 为论文的 235-task 发布清单补齐图、文本节点的来源位置，供 provenance 审计。 |
| `export_hf_release.py` | 将冻结的 235-task handoff 转成无本地路径的 JSONL 发布候选包，并分离公开任务字段与受限 gold/标注字段。 |
| `render_trajectory_rubric_review.py` | 将 QA 和运行轨迹渲染为离线人工复核页。 |
| `localize_output_media_paths.py` | 将历史产物中的媒体和 JSON 路径改为可迁移的相对路径。 |
| `check_model_availability.py` | 在开始批量运行前检查 OpenAI-compatible 模型端点。 |

## 与主链路的关系

```text
paper_inputs → export/reference review → extract → qa-build
                                             ↓
                              run (direct / agentic) → evaluate
```

`extract`、`qa-build`、`run` 和 `evaluate` 才是复现论文实验所需的稳定入口；
工具脚本只读写调用方显式指定的目录，默认不会触碰仓库外的历史数据。

`export_hf_release.py` 只在显式传入冻结 handoff ZIP 和输出目录时运行。它不改写
原始快照，也不把论文语料、PDF 或运行结果带入代码仓库；输出中的媒体和许可证状态
仍需逐来源审核。

数据与实验产物均通过调用方显式指定的目录提供，不随代码仓库发布。

## 维护约束

- 新工具必须服务论文中的输入、图构建、QA、模型运行或评测环节。
- 需要固定数据快照、历史时间戳或本地绝对路径的分析脚本放入本地归档。
- 当脚本被主 CLI 稳定依赖时，应迁入 `core/` 或 `shared/`，并补充对应测试。
