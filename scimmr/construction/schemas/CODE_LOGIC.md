# Schemas 模块代码逻辑

## 1. 定位

`schemas/` 负责定义结构化输出合同，服务于两类场景：

- `invoke_structured_llm()` 的 JSON schema 调用
- 下游对结果结构的稳定预期

## 2. 文件分工

- `common.py`
  - 基础 schema 片段
- `argument_graph.py`
  - graph 抽取与 ref linking 相关 schema
- `minimality.py`
  - 最小性审计 schema
- `multihop_qa.py`
  - QA planner/question/rubric/standard 等结构 schema
  - planner / evidence dialogue 合同当前只保留主链真正消费的结构字段，如 `key_region`、observation questions 和 transition bridges

## 3. 设计原则

- schema 尽量描述“主链路真的需要的字段”，而不是把历史兼容字段都放进去
- schema 只定义输出形状，不定义业务选择策略
- 复杂阶段优先拆成小片段函数再组装，避免巨型字面量难维护

## 4. 为什么 schema 和 `validation.py` 两层都要保留

schema 只能约束“形状”，不能完全保证“语义可用”。

例如：

- 字段齐全不代表 question 真覆盖了所有 anchor
- rubric 有分数不代表其关键维度解释合理
- planner 有数组不代表 bridge 真的和 observation 对得上

所以：

- `schemas/` 负责第一层结构约束
- `core/qa/validation.py` 负责第二层业务可用性校验
