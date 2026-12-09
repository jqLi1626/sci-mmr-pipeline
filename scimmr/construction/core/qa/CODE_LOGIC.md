# QA 模块代码逻辑

这个文件讲代码执行链路；prompt 合同细节仍以 [README.md](./README.md) 为主。

## 1. 模块目标

`core/qa/` 负责把 `argument_graph.json` 转成 `multihop_qa_output.json`。

它做的不是“问答推理运行时”，而是“多跳 QA 构造”：

- 选合适的 claim witness 子图
- 生成 gold derivation
- 调 planner / question / rubric / rewrite / standard 几段 LLM 流程
- 产出最终题面、标准答案和中间轨迹

## 2. 文件分工

- `pipeline.py`
  - QA 总编排。
- `subgraph.py`
  - 选 candidate subgraph。
- `trajectory.py`
  - 从 witness 构造偏好的 reasoning trajectory 和 answer contract。
  - 对 evidence 节点优先使用 graph 阶段写入的 `visual_evidence_text`，fallback 到原 `label`。
- `generation.py`
  - 实际发起 planner/question/rubric/rewrite/standard LLM 调用。
- `validation.py`
  - 校验各阶段结构化输出，并提供 fallback。
  - question anchor 覆盖现在同时接受三类显式写法：单个 alias（如 `Figure 2`）、破折号 range（如 `Figures 1–3`）和并列列表（如 `Figures 2 and 3`、`Tables 1, 2, and 4`）；若题干使用合法 collective reference（如 `provided materials`），仍可整体放行。
- `hard_checks.py`
  - 规则型题面风险检查；包含通用风险，以及 biology / computer / physics / chemistry 的学科化堆叠检查。
  - 当前四个学科都带专项高风险拦截：方向/赢家形状泄漏，以及把多个本学科 readout / observable / evaluation context 直接捆成预设最终解释的 answer-shaping。
  - `answer_shape_leakage` 现在走统一结构：先判断是否已经堆了足够多的本学科 handles，再判断是否套了 conclusion shell；不同学科只保留 term lexicon 和 object lexicon 差异。
  - science-tool QA 会额外传入禁止出现在题干里的工具 / 包 / 数据库 / provider 名称；若题干泄漏这些名称，会触发高风险 hard check 并强制进入 rewrite。
- `retrieval_adapter.py`
  - code-aware QA 的外部材料 retrieval adapter。它不在默认 QA 主链路里运行；输入 graph、gate report 或 claim id，抽取候选 witness 中的外部 ID / formula / accession / Raman/RRUFF context，再从公开来源或 search 获取 frozen retrieval artifact。
  - 它只负责 retrieval 和来源记录，不生成 oracle，不直接修改 QA artifact。需要授权或 API key 的来源会显式标记 skipped / error。
- `science_execution_agent/`
  - science-tool gate 通过后的确定性执行 agent。它接收 gate plan 和 retrieval targets，负责检索输入、调用 science-tool adapter，并冻结 `science_execution_trace_artifact`。
  - trace 会记录 retrieval 来源 / URL / payload 概况，以及每个工具结果对应的代码入口和结果摘要；但 agent 不判断 final claim，也不直接让样本通过。
- `science_tool_adapter.py`
  - retrieval adapter 的下一层。读取 frozen retrieval artifact，按 target 类型调用可选科学工具包并写出 `code_audit_science_tool_artifact`。
  - 当前支持：`pymatgen` 解析材料 formula；`RDKit` 解析 PubChem SMILES 并计算基础分子描述符；`Biopython` 或内置 FASTA 摘要处理 UniProt 序列；`scipy.signal` 对两列光谱文本做峰提取摘要；`astropy` 解析 SDSS J-name 坐标；RRUFF 若能解析到 ODR 下载文本，会作为 spectrum text 进入峰提取，否则只保留 context links。
  - 它仍然不是 oracle 层；工具输出只能作为 supporting evidence，进入 QA 前需要人工或后续 reviewer 判断 artifact 强弱。
- `reference_aliases.py`
  - 任务内 alias 和 ref mention 规范化。
- `graph_utils.py`
  - 小型图读取 helper。
- `audit_mix.py`
  - 独立审计工具，不在 QA 主链路里。
- `prompts.py`
  - QA prompt dispatcher，真正文本在 `prompts/<discipline>/qa.py`。

## 3. 主执行链

从 `run_pipeline()` 往下读最清楚：

1. 读取 graph 并校验 discipline
   - 同时记录 graph JSON 所在目录，供后续解析相对 `media_path`
2. 选择候选子图
   - 手动指定 refs 时只跑一个候选
   - 自动模式走 `select_diverse_claim_witness_candidates()`
3. 为每个候选构造基础输出壳
   - `_build_candidate_output()`
   - 在这里进入 QA-local 编号边界：选中的 `figure_ref` / `table_ref` 会被重编码成 `image_N` / `table_N`
4. 若未 `--no-llm`
   - `_run_llm_for_candidate()`
5. 逐个保留 candidate
   - `run_pipeline()` 只返回 `question_candidates`
   - CLI 逐个把它们写到文章目录下的 `candidate_XX/` 子目录
   - 落盘时会把 `source_graph`、`output_json_path`、`output_html_path` 统一改写成相对当前 QA JSON 的路径，避免 QA artifact 绑定本机目录
6. 汇总 token usage
   - 每个 candidate 在自己的生成边界内单独收集 `llm_token_usage`

`run_pipeline()` 现在还支持显式 `qa_mode`：

- `default`：默认值，保持原有 blind 多跳图文 QA 构造逻辑。
- `code_audit`：显式代码审计模式，只保留命中“结构化数据/指标/科学材料 + 可代码操作或明确外部检索标识”的多引用候选；候选会附加 `code_execution_contract`。题干仍必须围绕 focal/final claim，并使用所有 selected refs；代码执行只是验证 claim 证据链的 supporting step，不应退化成单表排序或局部参数题。题干不应暴露具体工具/包名，工具细节留在 contract 和标准答案计划里。材料不足时直接报错，避免生成无法评测的问题。
- `mixed_code_audit`：混合模式。候选采样仍走默认 `select_diverse_claim_witness_candidates()`；每个 candidate 单独判断是否适合代码审计，适合的 candidate 走 `code_audit` prompt 和 contract，不适合的 candidate 保持普通 QA。`default` 主流程不受影响。
- `mixed_code_audit + --code-audit-llm-gate`：显式开启的实验路径。它不改变 `default`、`code_audit` 或未开启 gate 的 `mixed_code_audit` 行为；也不会在 `--no-llm` 下调用 gate。开启后，自动模式仍先走主流程 `select_diverse_claim_witness_candidates()` 采样最多 4 个候选；随后逐个做宽规则筛选，规则召回数默认最多 4 个，但不超过主流程采样数本身。规则通过者再交给 LLM gate 只做路由判断：工具结果是否对 focal/final claim 有直接必要性、是否不是图表肉眼可直接看出、是否存在高泄露风险。通过 gate 的候选会按 gate 结果和规则信号排序，只选最多主流程采样数一半的候选走 `code_audit`；未选中、未通过、未审阅或规则未召回的候选不会在该实验路径里 fallback 生成普通 QA。
- `mixed_code_audit + --science-tool-gate`：显式开启的 science-tool 实验路径。它同样不改变 `default`、`code_audit` 或未开启 gate 的 `mixed_code_audit` 行为，也不会和 `--code-audit-llm-gate` 同时启用。自动模式先用主流程采样最多 4 个候选；规则层只召回能抽取出真实科学工具输入的候选，例如 CID/InChI/ChEMBL、UniProt/NCBI/GEO、material formula/ICSD/RRUFF、SDSS/Gaia、spectrum text 等。LLM gate 只判断这些输入和科学工具输出是否会直接支持 focal/final claim，拒绝普通表格 ranking、benchmark aggregation、纯视觉比较和 retrieval-only 题。通过 gate 后，pipeline 会生成 `science_tool_plan_artifact`，再冻结 candidate-local retrieval artifact 和 science-tool execution artifact，并把 `science_tool_execution_artifact_summary` 放入 `code_execution_contract` 供 QA generation / rubric 使用。

## 4. 候选子图选择逻辑

`subgraph.py` 的核心不是简单挑 ref，而是围绕“哪个 claim 的 witness 最适合出题”：

- `compute_proven_conjunction()`
  - 看给定 refs 能共同激活哪些节点
- `claim_witness()` / `backward_witness_for_claim()`
  - 为某个 claim 取向后见证子图
- `enumerate_claim_witness_candidates()`
  - 枚举候选
- `select_diverse_claim_witness_candidates()`
  - 采样协议：从候选池中选最多 4 个候选，使用 max-min 策略在归一化 (depth, ref_count) 空间中最大化最小欧氏距离，同时避免高 ref 重合度
  - 默认候选池的 ref_count 范围是 [2, 4]（由 `n_figures` 默认值推导）
- `mixed_code_audit` 的 LLM gate 额外路径
  - 只在显式传入 `code_audit_llm_gate=True` 时使用。
  - 自动模式先用主流程 `select_diverse_claim_witness_candidates()` 取最多 4 个候选；gate 不再额外枚举更宽候选池。
  - 宽规则只在主流程采样结果内召回候选，默认最多 4 个，并且不超过主流程采样数本身。
  - 宽规则只负责召回，不负责最终工具决策；LLM gate 输出 `code_necessity`、`claim_relevance`、`visible_only_sufficiency`、`leakage_risk`、`suggested_tool_families`、`required_inputs` 和 `expected_operations`。
  - gate 输入现在不只包含 selected refs / witness 文本摘要，还会包含一个 frozen `paper_local_code_support_artifact`。它会把论文局部材料里的 benchmark/metric、ranking/margin、uncertainty/significance、count/distribution、identifier/context、science-structure 信号整理成结构化摘要，帮助 computer / biology / chemistry 候选不再因为“表里能看到数字”就被过早判成 visible-only。
  - 通过条件是：`code_necessity in {essential, useful}`、`claim_relevance == direct`、`visible_only_sufficiency in {needs_computation, needs_external_context}` 且 `leakage_risk != high`。
  - LLM gate 不生成 oracle，不执行真实工具；后续若接真实工具，应通过单独 adapter 读取 gate 给出的 tool family / required inputs。
  - 最终 code-aware QA 输出数最多为主流程采样数的一半；若 LLM gate 通过更多候选，则按必要性、是否需要计算、泄露风险、规则信号强度和候选深度排序后截断。
  - 这是 code-aware QA 的实验输出路径；gate 未通过时不补普通 QA，避免把实验结果混回主流程样本。
- `mixed_code_audit` 的 science-tool gate 额外路径
  - 只在显式传入 `science_tool_gate=True` 时使用；不能和 `code_audit_llm_gate=True` 同时开启。
  - 自动模式仍先用主流程 `select_diverse_claim_witness_candidates()` 取最多 4 个候选；随后只在 science-tool 分支里允许从 `enumerate_claim_witness_candidates()` 做补召回，但仍必须满足现有多跳 ref 约束，不会从任意单节点直接造题。
  - 规则召回只接受 `executable_strong` 输入，不再因为 schema cue / 表头名字样进入 gate。`schema_only` 和 `executable_weak` 只保留在诊断和报告里。
  - 规则召回现在会在 selected refs 的 graph 摘要之外，再回查 `paper_inputs/.../manual_reference_candidates` 对应的原始 caption / table html / model dump 文本；这样 `CHEMBL ID`、`ICSD code`、`Raman frequencies/intensities` 之类 schema cue 不会因为 graph 摘要化而提前丢失。
  - `material_formula` 只在强上下文中保留为 science-tool target，例如同一局部文本里同时出现 `RRUFF` / `ICSD` / `Raman` / `spectrum` / `spectral` / `peak` / `cm-1`；像 `P2B11`、`CYP2B6`、`Ag1Cu` 这类弱上下文 token 不再进入 gate。
  - `NCBI accession` 规则也会过滤过短、明显更像实验标签的 token，例如 `NC_159`。
  - LLM gate 输出 `science_tool_necessity`、`tool_reasoning_role`、`subgraph_integration`、`tool_dependent_intermediate_conclusion`、`bridge_to_claim`、`tool_input_status`、`expected_artifact_strength`、`tool_family`、`required_inputs`、`expected_operations` 和 `expected_tool_outputs`。
  - gate payload 会额外整理 `science_tool_focus`，单独列出 `executable_targets`、target-linked witness/claim 节点以及 selected refs 的局部 source snippets，让 LLM 优先判断“工具局部子链能否桥接回 focal claim”，而不是先被整题里的 benchmark/table 噪声带偏。
  - 通过条件现在允许“辅助型中间证据”口径：`science_tool_necessity in {essential, useful}`、`claim_relevance == direct`、`tool_reasoning_role in {essential_intermediate, execution_enabling_retrieval, supporting_intermediate}`、`subgraph_integration in {central, connected}`、存在非空 `tool_dependent_intermediate_conclusion` 和 `bridge_to_claim`、`tool_input_status in {paper_local, retrieval_needed}`、`expected_artifact_strength in {strong, medium}` 且 `leakage_risk != high`。也就是说工具不必直接判定 final claim，也不必是唯一关键步骤，但必须冻结一个可审计的中间证据，并明确写出它如何桥接回 focal/final claim；`keep_for_science_tool_qa` 保留为模型建议字段，最终 gate 以这些可审计结构化字段为准。
  - gate report 现在会额外输出 `strong_executable_candidate_count`、`schema_only_filtered_candidate_count`、`augmented_candidate_review_count`，并在每个 review 里写入 `candidate_source` 与 target provenance，方便区分“图里没真输入”和“主采样没接住”。
  - 若 gate 的 LLM 调用本身失败，report 会单独标成 `review_status=error` 并计入 `error_candidate_count`；这类样本不应解读为真实内容审查拒绝。
  - 通过 gate 后会调用 `science_execution_agent` 自动冻结四层 artifact：`science_tool_plan_artifact`、candidate-local `code_audit_retrieval_artifact`、`code_audit_science_tool_artifact`、`science_execution_trace_artifact`。随后本地 reviewer 给出 `artifact_strength`，并要求至少一个 ok 工具结果匹配 gate 选定的 `tool_family` / reasoning role，避免用 material formula parse 之类旁支结果冒充 spectroscopy peak/spectrum 中间结论。压缩后的工具输入/操作/输出以及 `tool_dependent_intermediate_conclusion` 会放入 `code_execution_contract.science_tool_execution_artifact_summary`。
  - 默认不联网，只对论文局部可解析输入运行本地工具；CLI 显式加 `--science-tool-enable-web` 时，retrieval 阶段才访问 PubChem / UniProt / Serper 等公开来源。

## 4.1 Retrieval Adapter

`retrieval_adapter.py` 是 gate 之后、真实科学工具执行之前的中间层：

1. 从 accepted gate claim 或显式 claim id 还原 claim-witness 子图。
2. 在 witness 文本里抽取 retrieval targets：
   - `PubChem CID` / `InChI` / `ChEMBL`
   - `UniProt` / `NCBI` / `GEO`
   - `ICSD No.` / material formula / Raman-RRUFF context
   - `SDSS` / `Gaia`
   - material formula 会先校验元素符号并跳过 bracketed SMILES atom fragment、benchmark 名称、gene/protein 名称等非材料 token，避免 science-tool gate 被表格指标或生物缩写误召回。
3. 对可公开直接访问的来源执行 retrieval：
   - PubChem PUG REST
   - UniProt REST FASTA
   - RRUFF ODR：把 material formula 规范成 RRUFF ideal formula，解析记录页里的 Raman download file，并冻结两列光谱文本
   - Serper search for RRUFF / COD / Materials / astronomy context；当 RRUFF 直接下载失败时作为 fallback context
4. 写出 `code_audit_retrieval_artifact`，标记 `retrieval_only=true` 和 `not_an_oracle=true`。

这个 adapter 不应直接修改 QA artifact。后续如果需要 RDKit / pymatgen / astropy / Biopython，应在 retrieval artifact 已经提供可执行输入后，再由单独的 science-tool adapter 处理。

## 4.1.1 Science Execution Agent

`science_execution_agent/agent.py` 是 gate 和 science-tool adapter 之间的执行编排层：

1. 接收 pipeline 已构造好的 `science_tool_plan_artifact` 和 `RetrievalTarget`。
2. 若允许联网，则逐个 target 调 `retrieve_target()`；否则写入 `paper_local_target` 占位。
3. 构造冻结的 `code_audit_retrieval_artifact`。
4. 调 `run_science_tools_on_retrieval_artifact()` 得到工具执行 artifact。
5. 额外构造 `science_execution_trace_artifact`：
   - retrieval trace：target、source、status、URL、payload 类型 / 大小 / 预览、错误信息。
   - execution trace：tool family、operation、status、target、结果摘要、错误信息、代码入口说明。
6. 返回给 pipeline，由 pipeline 继续做 plan-matched artifact review。

因此 agent 的成功状态只表示“检索和代码执行链路产生了 frozen trace”；最终是否进入 QA 仍以 `science_tool_artifact_review.usable_for_science_tool_qa` 为准。

## 4.2 Science Tool Adapter

`science_tool_adapter.py` 读取 `code_audit_retrieval_artifact`，生成 `code_audit_science_tool_artifact`：

1. PubChem target：
   - 若安装 RDKit，解析 SMILES，输出 heavy atom count、ring count、exact molecular weight 等。
   - 若未安装，记录 `skipped`，不伪造结果。
2. UniProt FASTA：
   - 若安装 Biopython，补充 molecular weight。
   - 即使未安装，也能做基础长度、字母表和 ambiguous symbol count。
3. Material formula：
   - 若安装 pymatgen，解析 formula，输出 reduced formula、元素组成和原子数。
4. Spectrum text：
   - 对两列光谱文本使用 `scipy.signal.find_peaks()` 输出峰数量和峰位 preview。
5. SDSS object：
   - 若安装 astropy，将 SDSS J-name 解析为 ICRS RA/Dec 角度，供天文/物理候选做 supporting check。
6. RRUFF context：
   - 若 retrieval 已冻结 `rruff_spectrum_text`，按 spectrum text 路径做峰提取；若只有 search context，则只整理 RRUFF links，不能算作可用 spectroscopy artifact。

该层不接入默认 QA。只有当用户显式选择 `--science-tool-gate` 时，pipeline 才会把冻结后的 science-tool artifact summary 传给 QA generation / rubric。

所以 QA 的输入虽然是 graph，但真正被拿来出题的是一个更小的 witness subgraph。

## 5. QA-local 引用编号边界

graph artifact 仍使用原始图节点 id；但 candidate 一旦进入 QA 阶段，就不再暴露原 graph ref id。

`pipeline.py` 在 `_build_candidate_output()` 末尾统一重编码：

- `selected_reference_ids` 改为 `image_1/image_2/...` 和 `table_1/table_2/...`
- `subgraph.nodes[].id` 只改引用节点，claim/evidence/basis 节点 id 不改
- `subgraph.edges[].source/target`、`gold_derivation` 中完整等于旧引用 id 的结构字段同步改写
- 引用节点的 `attributes.citation` / `citation_hint` 也统一重写成 QA-local `Figure N` / `Table N`；question-time alias 与 artifact 内显示标签保持一致
- `media_path` 等图片路径保留；CLI 落盘 candidate 时会额外把引用图片复制到 QA 文章目录的 `reference_media/`，并重写成相对当前 QA JSON 的路径，后续 HTML 和 operation agent 直接按 QA-local 节点找图

在 `_run_llm_for_candidate()` 之前，prompt 使用的 `doc` 也只包含重编码后的 candidate subgraph。因此 planner/question/rubric/rewrite/standard 阶段看到的结构化 reference id 都是 QA-local id。

写出前会递归检查 QA payload：出现 `ref_\d+` 或本 candidate 被选中的旧引用 id，会直接抛错，避免旧 graph ref 泄漏到 QA artifact。

题面本身现在不要求把所有 selected refs 都逐个写出来。完整材料范围仍由 `involved_reference_ids`、`selected_reference_ids`、viewer gallery 和 canonical trajectory 保证；question stem 只需要明确答案依赖当前提供材料，必要时再显式点名某个 `Figure N` / `Table N` 做局部定位。

## 6. LLM 链路

`generation.py` 把 LLM 链路拆成五类动作：

- `generate_question_planner_with_llm()`
- `generate_question_with_llm()`
- `rewrite_question_with_llm()`
- `evaluate_question_rubric_with_llm()`
- `generate_standard_answer_with_llm()`

标准答案阶段现在可以按需跳过：默认仍会生成 `llm_standard_answer`，但 question-only 采样可以只保留 planner / question / rewrite / rubric 产物，不再额外调用标准答案与 trajectory 生成。

其中 planner 阶段还会进一步调用：

- evidence dialogue
- transition bridge

evidence dialogue 现在返回 `key_region` 和局部 observation questions；这些内容用于后续 bridge / question 构造与审阅。

并且有两个缓存：

- `evidence_dialogue_cache`
- `transition_bridge_cache`

缓存粒度是“完全同源复用”，避免多个候选对子图中同一步重复调模型。

## 7. rewrite 逻辑为什么放在 `pipeline.py`

rewrite 不是单次模型调用，而是一套策略循环：

- 是否触发 rewrite
- hard checks 前置判断：若题面命中高风险规则，直接进入 rewrite，不再先消耗 LLM rubric
- `compressed` / `information stacking` 不再单独派生成特殊 rewrite trigger；它们继续留在 rubric 里，通过 `stem_naturalness` / `target_specificity` 扣分来起作用
- 比较新旧 rubric
- 是否接受改写
- 连续 stalled 是否停止
- 最终取当前已接受的 best version，而不是最后一版

这些都是编排策略，不属于 prompt 也不属于单次生成，所以放在 `pipeline.py`。

rewrite 接受现在只看 rubric 改善 / 持平不变差，不再额外要求“改写后题面里的数字锚点显式 mention 数量不能下降”。
原因是 selected refs 已经由 contract 保留，题面允许使用集合式材料表述；继续用 numeric-anchor gate 会把 rewrite 锁回旧的“逐个报锚点”模板。

prompt 层现在还会显式压低另一类安全模板：固定锚点 opener（例如 `Looking at ...` / `Comparing ...`）后面直接接 `what do ... suggest/show/indicate` 这类泛综合壳子。集合式材料表述是允许的，但题面仍应尽量直接命名具体 unknown / link / consistency check。

## 8. `validation.py` 的角色

`validation.py` 不是附属小工具，而是 QA 稳定性的关键层：

- 校验结构化输出是否合法
- 在输出缺字段或不合规时给 deterministic fallback
- 兜住 question / rubric / planner / standard 多个阶段

因此它虽然大，但本质是在做“结构合同守门”。
