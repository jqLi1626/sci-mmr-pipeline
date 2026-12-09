# Science Execution Agent 代码逻辑

## 目标

这个包只服务显式开启的 science-tool QA 路径，不接入默认 QA。

它的职责是把已通过 gate 的 `science_tool_plan_artifact` 变成可审计的冻结执行轨迹：

```text
gate plan + retrieval targets
→ 检索或冻结 paper-local 输入
→ 调 science-tool adapter 执行代码
→ 保存 retrieval trace / execution trace
→ 交回 pipeline 做 artifact review
```

## 边界

- agent 不决定 final claim 是否成立。
- agent 不生成题目、标准答案或 rubric。
- agent 不把“执行成功”直接等同于“QA 成功”。
- 是否可进入 QA 仍由 pipeline 的 `science_tool_artifact_review` 判断，尤其要求工具结果匹配 gate 选定的 tool family / reasoning role。

## 输出

`run_science_execution_agent()` 返回三份 artifact：

- `code_audit_retrieval_artifact`
  - 冻结检索结果或 paper-local target。
- `science_tool_execution_artifact`
  - science-tool adapter 的结构化工具输出。
- `science_execution_trace_artifact`
  - 记录每个 retrieval result 的来源、状态、URL、payload 类型和预览。
  - 记录每个 tool result 的 operation、状态、结果摘要和代码入口，例如 `_run_spectrum_text` / `_run_pymatgen_formula`。

这份 trace 是给后续评测 agent 或人工审计使用的执行轨迹，不应直接暴露给题干。
