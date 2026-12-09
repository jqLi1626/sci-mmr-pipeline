# Prompts 模块代码逻辑

## 1. 定位

`prompts/` 放的是“按学科区分的 prompt 合同”，不是调用逻辑。

调用逻辑在：

- graph 侧：`core/graph/prompts.py`
- qa 侧：`core/qa/prompts.py`

这两个文件只是 dispatcher；真正的大段 prompt 文本和 payload 组装规则在这里。

## 2. 目录结构

- `registry.py`
  - prompt family 入口
- `disciplines.py`
  - discipline 到 prompt profile 的映射
- `biology/graph.py`
  - biology 图抽取与 ref linking prompt
- `biology/qa.py`
  - biology QA prompt
- `chemistry/graph.py`
  - chemistry 图抽取与 ref linking prompt
- `chemistry/qa.py`
  - chemistry QA prompt
- `computer/graph.py`
  - computer 图抽取与 ref linking prompt
- `computer/qa.py`
  - computer QA prompt
- `physics/graph.py`
  - physics 图抽取与 ref linking prompt
- `physics/qa.py`
  - physics QA prompt

## 3. registry 的作用

`registry.py` 统一做三件事：

- 规范化 discipline
- 决定 prompt profile
- 返回 graph / qa bundle

这样下游不用关心“当前是 biology、computer、physics 还是 chemistry 的哪套模块文件”，只取 bundle 即可。

## 4. 为什么 prompt 文件会很大

以 `biology/qa.py` 和 `computer/qa.py` 为例，它们不只是常量字符串，还承担：

- prompt payload 组装
- slim payload 裁剪
- examples 选择
- rubric 反馈信号抽取
- rewrite 输入最小化

所以这些文件更接近“prompt contract builder”，不是简单模板仓库。

`physics/qa.py` 和 `chemistry/qa.py` 现在各自独立维护完整的 prompt contract builder。
它们与 `biology` / `computer` 保持相同的主流程 stage contract（planner -> evidence dialogue -> transition bridge -> question -> rewrite -> rubric -> standard trajectory），但每个 stage 的文字规范与示例都应各自保持学科语义，不再借用别的学科措辞再局部替换。

question few-shot examples 的句式也要刻意打散，避免多个 good/bad examples 都以同一个起手模板反复开头。
例如不要让 `Across Figure ...`、`In Figure ...`、`From Figures ...`、`Looking across ...`、`Taken together, ...` 在同一学科里连续占主导；应优先混合 `What ... has to ...`、`Which ... still ...`、`If ... are read together ...`、`What would need to match ...`、`What distinction ...` 这类 object-first / consistency-check / mechanism-first 开头，只有在局部定位真的需要时才把 anchor-first 作为 fallback。
打散句式时要保持原例子的意图层不变：保留原有 anchor 作用、开放程度、推理层级、约束关系和竞争解释结构，只替换表述层的 opener、从句结构和抽象总结壳子，避免为了去模板化而偷偷改写 question contract。

question stem 现在也不再要求“把每个 selected anchor 都显式写在题面里”。
只要题面清楚表达答案依赖当前提供的 figures / tables / materials，就可以使用集合式表述；只有在需要做局部定位或消除歧义时，才显式点名 `Figure N` / `Table N`。
这条规则需要同时体现在 system prompt、few-shot examples、rewrite prompt 和 rubric wording 里，否则模型会从其他层把“必须逐个报锚点”重新学回来。

`evidence_path_coverage` 的口径现在也要同步收窄成“路径可恢复”而不是“路径多提示”。
也就是说，题干不需要把 bridge 结构、每个中间支持步、或 observation-to-bridge 的映射关系显式摊开；只要答题者在阅读题面和当前材料后，能够自然找回预期的 observation -> interpretation -> synthesis 路径，就应该拿到高分。
这条规则同样要同时体现在 system prompt、rewrite prompt、rubric wording 和 style requirements 里，否则模型会重新学回“为了过 coverage 必须多报 bridge 细节”的安全模板。

`final_claim_text` 仍然会保留在 question generation payload 里，作为 guarded target 防止跑题；但 prompt / rewrite / rubric 都必须明确禁止把它翻译成 `what overall conclusion follows`、`which explanation is best supported`、`which interpretation is most consistent with`、`what, if anything, does ...` 这类答案导向或元话语壳子。

这样做的原因有两个：

- 避免通过复用 `computer` prompt 再做 `.replace(...)` 带来的语义漂移。
- 让 physics / chemistry 在 system prompt、examples、style reference、question-family、rewrite/rubric 反馈和 hard-check discipline 上都显式受各自学科约束维护。

它们仍然保持与 biology / computer 相同的 payload 合同形状和主流程接口，但不再通过偷懒继承来维护文案。

## 5. graph / qa prompt 的边界

### graph prompt

负责：

- stage1 argument graph 抽取
- batch ref linking
- visual review
- reference context

graph 的主结构规则在各学科之间保持一致：仍然抽取 `claim` / `evidence` / `figure_ref` / `table_ref` / `established_basis`，并用 `supported_by` / `proven_by` 表达论证链。不同学科的专门流程主要放在 ref/context 和 visual evidence rewrite 约束里：

- biology：强调 assay、cell/readout、biological interpretation 的可见性边界。
- computer：强调 method、metric、benchmark、dataset、ablation 等技术评估对象。
- physics：强调 physical system、observable、parameter regime、unit、scaling、threshold/crossover、spectrum/curve 等可见证据。
- chemistry：强调 compound、reaction、catalyst/material、yield/selectivity/rate、spectrum/peak、morphology 等可见证据。

### qa prompt

负责：

- planner
- evidence dialogue
- transition bridge
- question
- rewrite
- rubric
- standard answer

这两套 prompt 分开维护，是因为它们面对的输入对象、约束和失败模式完全不同。

## 6. QA question wording rubric 边界

QA question rubric 仍保持统一 8 维结构，不为局部措辞问题新增维度。

- `target_specificity`
  - 负责判断题干是否用本学科自然准确的术语定位核心对象、机制、响应或评估上下文。
  - 不奖励术语堆叠、metric/readout 列表，或复制 hidden claim 的关键词。
- `stem_naturalness`
  - 负责判断题干是否像真实同行提问，是否直接、清楚、易解析。
  - 直接提问关键要点、明确指代前文现象/解释/关系，属于这个维度。
  - 不因为必要的专业术语、明确名词短语或多句表达而扣分。

question / rewrite prompt 只给轻量正向约束：优先直接、清晰、专业但不模板化；避免为了简短退化成泛泛的 “What do these figures show?”。

Rubric prompt 仍保持统一 8 维评分，但输出合同已压缩：每个维度只输出分数相关字段，失败原因和改写建议集中放在顶层 `issues`，rewrite prompt 只消费这些短 `fix` 信号和 hard-check findings，不回传整份 rubric。
