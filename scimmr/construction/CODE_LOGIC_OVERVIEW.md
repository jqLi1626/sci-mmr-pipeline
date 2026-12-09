# `scimmr.construction` 代码逻辑总览

本页介绍包的职责、主链路和模块入口。各模块的 `CODE_LOGIC.md` 描述实现细节。

## 1. 系统总目标

`scimmr.construction` 实现基于科学论文图文证据的数据构建流水线。

它的主链路只有四步：

1. 从 `content_list_v2.json` 抽取 `argument_graph.json`
2. 对图做规范化、修复和可选审计
3. 从图里选出适合出题的子图，构造 `multihop_qa_output.json`
4. 把 graph 或 QA 结果渲染成 HTML

整个包围绕两类主产物组织：

- `argument_graph.json`
- `multihop_qa_output.json`

## 2. 模块地图

- [ROOT_MODULES_CODE_LOGIC.md](./ROOT_MODULES_CODE_LOGIC.md)
  - 根级独立模块，尤其是人工 ref 标注与 bundle 工具
- [cli/CODE_LOGIC.md](./cli/CODE_LOGIC.md)
  - CLI 入口、路径推断、批处理和子命令分发
- [core/graph/CODE_LOGIC.md](./core/graph/CODE_LOGIC.md)
  - argument graph 抽取、ref linking、真实 ref 绑定与视觉 evidence 改写
- [core/qa/CODE_LOGIC.md](./core/qa/CODE_LOGIC.md)
  - 子图选择、trajectory、LLM 造题、rubric/rewrite
- [core/viz/CODE_LOGIC.md](./core/viz/CODE_LOGIC.md)
  - graph/qa/review HTML 渲染
- [shared/CODE_LOGIC.md](./shared/CODE_LOGIC.md)
  - LLM helper、content list、manual candidates 与保留中的共享辅助层
- [prompts/CODE_LOGIC.md](./prompts/CODE_LOGIC.md)
  - 学科化 prompt 合同与 registry
- [schemas/CODE_LOGIC.md](./schemas/CODE_LOGIC.md)
  - 结构化输出 schema
- [tools/CODE_LOGIC.md](./tools/CODE_LOGIC.md)
  - 导出、排查、审计类辅助脚本

## 3. 推荐阅读顺序

第一次看代码，建议按这个顺序：

1. `cli/CODE_LOGIC.md`
2. `core/graph/CODE_LOGIC.md`
3. `shared/CODE_LOGIC.md`
4. `core/qa/CODE_LOGIC.md`
5. `prompts/CODE_LOGIC.md`
6. `core/viz/CODE_LOGIC.md`

这样先抓主链路，再补 prompt、shared 和渲染细节。

## 4. 当前关键边界

- CLI 负责命令、路径和批次，不承载业务推理。
- `core/graph/` 负责建图，不负责 QA。
- `core/qa/` 负责造题，不负责 PDF 标注。
- `manual_ref_review.py` / `manual_ref_bundle.py` 负责人工候选标注与协作分发，不属于 graph/qa 主算法。
- `shared/` 放跨模块复用能力，不应继续堆 stage-specific 编排。

## 5. 与现有说明文件的关系

- [README.md](./README.md)
  - 包级运行和数据构造说明，概括人工图表锚点、argument graph、witness、QA 生成和主要产物。
- [PIPELINE.md](./PIPELINE.md)
  - 更偏运行说明和命令使用。
- [core/qa/README.md](./core/qa/README.md)
  - 更偏 QA prompt/合同层说明。
- 当前这组 `CODE_LOGIC*.md`
  - 更偏“代码是怎么组织和调用的”。
