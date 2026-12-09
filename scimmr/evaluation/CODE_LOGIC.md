# scimmr.evaluation 代码逻辑

`scimmr.evaluation` 保留“入口在根目录、实现下沉到一级子目录”的结构。

## 目录分层

- 根目录
  - `__main__.py`
    - `python -m scimmr.evaluation` 的包入口。
  - `cli.py`
    - 解析 `evaluate` 命令，发现 run 输出目录，组织批量评测。
  - `export_llm_judge_atoms.py`
    - 从细粒度评测 CSV 反查 `results.json`，导出最底层 LLM judge 原子判断长表，以及按 run/judge/item 汇总的统计 CSV；同时保留 answer 是否为空，便于过滤无答案样本。
  - `collect_detailed_eval_results.py`
    - 以既有 detailed evaluation CSV 作为 schema 和基础行，继续读取额外的 `*-agentic-*` evaluation batch 目录，把新的 `results.json + aggregate_summary.json` 展平成同一张合并 CSV。
  - `analyze_llm_judge_atom_matrix.py`
    - 读取底层 LLM judge 原子长表，按评测点汇总“同一结果跨 judge 一致性”和“满分/零分塌缩程度”，默认排除无答案样本。
  - `plot_detailed_eval_results.py`
    - 读取细粒度评测 CSV，生成 run model / judge model / same-result judge comparison 等统计图。
  - `plot_expanded_eval_results.py`
    - 面向扩充后的合并 CSV，生成必做主图集合；除基础 axis / disagreement / correlation 图外，还补充 answer rate、answered-only correctness、answered-but-false、correctness-judge availability、discipline × run model 视角，以及 `run × judge` 的正确/错误/无答案/judge 失败构成堆叠图。
    - 同时补充工具使用统计图：`run × judge` 的平均 judged tool action count 热图、`run × judge` 的 tool-use quality 热图、按生成结果去重后的 run call count / trajectory availability 条形图，以及基于 `trajectory.jsonl` 解析出的 `search / fetch_page / crop_image` 工具类型次数与使用率热图。
    - 另外输出一张“答案正确性 vs graph 覆盖度”双面板图：左侧看 `graph_evidence_node` 覆盖度，右侧看 `graph_intermediate_claim` 覆盖度；按 coverage 值聚合 answered 且 correctness judge 可用的样本，画正确率曲线，并在标题中标注相关系数与样本量。
  - `plot_actual_tool_usage.py`
    - 只输出“真实工具使用”视角：完全基于 `trajectory.jsonl` 中显式记录的非 `submit_final_answer` 动作，汇总 `search / fetch_page / crop_image` 的次数、总量和使用率，不混入 tool-use judge 或 `run_call_count`。
  - `plot_llm_judge_atoms.py`
    - 读取 `01_llm_judge_atom_rows.csv`，生成底层 LLM judge item 的 run/judge 均值热图，以及同一结果跨 judge 的分歧热图；默认排除无答案样本。
- `core/`
  - `evaluation_loader.py`
    - 把 QA 输出、run record 和轨迹整理成 `EvaluationSample`。
  - `evaluation_runner.py`
    - 负责逐样本评测、结果落盘和 aggregate 汇总。
  - `evaluation_schemas.py`
    - 评测相关 dataclass / schema。
  - `graders.py`
    - 规则诊断、LLM judge、能力分聚合。
    - graph evidence coverage 现在优先使用 evidence 节点上的 `visual_evidence_text`；若缺失，再回退到原始 `label`。这样评测口径会和 graph 阶段的 visual evidence rewrite 保持一致。
    - OpenAI-compatible judge 请求默认不再强制写入 `temperature`，避免与部分模型后端参数约束冲突。
    - judge prompt 统一要求先完整判断、再输出紧凑 JSON，避免复述输入；解析器也会容忍 JSON 前后夹带少量文本。
    - judge 请求继续显式传 `max_tokens`，但上限调大，避免依赖不同兼容后端的默认值。
    - graph judge 在聚合前严格校验 node-level 输出：每个 ID 必须属于对应 gold evidence/claim 合约，所有必需节点必须恰好出现一次，`raw_label` 只能是 `yes/no`；聚合后再校验 matched/missing 完整分区及 coverage 的 `[0,1]` 边界和计数一致性。非法输出会标记 `graph_judge_output_invalid` 并进入 rule fallback，不再把拼写错误或额外 ID 当成有效 graph 结果。
    - axis 聚合优先读取 schema 要求的 `raw_label`；若 judge 偏离 schema 直接返回 `0.0~1.0` 浮点分数，也会按数值容错接收。
    - 对仍然非法的 `item_scores` 条目（既不是对象也不是数值）会按空项忽略，而不是中断整条评测。
    - trajectory 诊断会继续统计所有 `crop_image` 动作；只有格式正确的数值 bbox 会参与 IoU 冗余检测，避免历史坏 bbox 使整篇评测中断。
  - `query_profile.py`
    - query profile 规则分类。
- `tests/`
  - 针对 CLI、loader、runner、grader、query profile 的测试。

## 入口逻辑

- `scimmr.evaluation.cli`
  - 接受 `run` 根目录、时间批次、学科目录、文章目录或单个候选结果目录。
  - 通过 `scimmr.inference.core.batch_layout` 发现 `run_record.json`。
  - 若 `run_record.json` 标记为 `direct_only/agentic_skipped`，则该批次会被识别成 `direct`、`direct_evidence_hint` 或 `direct_caption` 等 direct-only 模式，并在 CLI 层自动跳过 `full_agent` 评测，避免把空的 agent 结果混进聚合。
  - `--judge-profile accuracy-coverage` 仅运行 correctness judge 与 graph evidence/intermediate-claim coverage judge，跳过五个 axis judge 和 tool-use judge；默认 `full` 行为不变。
  - 默认写到 `data/output/evaluation/<run_model>_<run_mode>_<judge_model_or_no_judge>_<timestamp>/<discipline>/<article>/`。

## 主流程边界

- `core/evaluation_runner.py`
  - 直接读取 run 目录。
  - 读取 article run 目录时会先消费 article 级 `summary.json`，再补充同目录下未列入 summary 的 `candidate_*/run_record.json`。这样可以处理历史上同一 article 目录里混入多个候选、而 summary 只记录最后一次写入的情况。
  - 串起 sample loading、打分、JSONL/JSON 落盘和 aggregate 汇总。
  - caption-only 批次的 evaluation 目录保留 `direct_caption` run mode；逐样本结果内部继续使用既有 `direct_vision` setting 键，以兼容现有 aggregate 与报表读取逻辑。
- `core/graders.py`
  - 保留评分细则，不负责 I/O 编排。
  - correctness judge 的语义对比目标现在是标准答案 `llm_standard_answer.answer`，不再默认把压缩版 `final_claim` 当作最终正确性基准。
- `core/evaluation_loader.py`
  - 保留样本归一化，不负责评分。
  - `standard_answer` 现在优先读取 `llm_standard_answer.answer`；仅当该字段缺失时，才回退到旧的 gold answer 或最终 claim 文本。
