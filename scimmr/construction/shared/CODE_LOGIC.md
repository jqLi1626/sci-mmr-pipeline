# Shared 模块代码逻辑

## 1. 定位

`shared/` 放的是可被 graph、qa、manual-ref 多方复用的基础能力。

这里的代码尽量满足两个条件：

- 不绑定某个单一 stage
- 尽量 deterministic

## 2. 文件分工

- `config.py`
  - 模型名、超时、重试、代理等运行配置
- `llm.py`
  - LLM client 构建、调用、重试、usage 统计
- `content_list.py`
  - `content_list_v2.json` 的正文抽取和上下文拼装
- `reference_candidates.py`
  - 自动提取图表候选与 preview/stitching helper。
  - 当前不在主链默认输入路径中使用，主链改为只接受人工标注候选。
- `reference_context.py`
  - 为最终 ref 分配稳定 id，并构造中性 introduction。
  - 当前实现保留，但主链默认停用。
- `reference_nodes.py`
  - ref 节点展示文本与媒体路径 helper
  - 支持把 `media_path` / `source_media_paths` 当作相对当前 graph/qa JSON 所在目录的路径来解析
- `manual_reference_candidates.py`
  - 人工标注候选的路径、归一化和状态管理
- `article_dir_names.py`
  - 标题感知的文章目录名 helper
  - 负责读取人工标题 override / taxonomy title，并生成可反解析的安全目录名
- `json_parse.py`
  - 非结构化文本里的 JSON 抽取

## 3. `llm.py`

这是最关键的共享层。

它统一处理：

- client 构建
- text / structured / multimodal 调用
- retry
- 流式与非流式兼容
- provider usage 提取

其中重试策略现在有两层边界：

- `LLM_INVOKE_EXTRA_RETRIES >= 0` 时，按“首次请求 + 额外重试次数”执行有限次重试
- `LLM_INVOKE_EXTRA_RETRIES = -1` 时，语义上仍表示“尽量持续重试”，但共享层会再受 `LLM_INVOKE_HARD_MAX_ATTEMPTS` 硬上限保护，避免底层 429/503/超时把流程无限卡住

graph 和 qa 顶层 `llm_token_usage` 都依赖这里的 `collect_llm_token_usage()` / `summarize_llm_token_usage()`。

## 4. `reference_candidates.py`

这个文件本质上是“从 `content_list` 派生候选图表集合”的 deterministic 过程。

主要职责：

- 扫描 image/table block
- 解析 `Figure N` / `Extended Data Figure N` / `Supplementary Figure S1` / `Table N` / `Extended Data Table N`
- 处理跨页 caption 绑定
- 生成 candidate 元数据
- 按需要拼 preview 或 stitch 多块图

当前它主要保留为辅助能力：

- 供历史兼容或独立工具复用
- 供 preview/stitching 一类候选处理逻辑复用
- 单图候选也会复制到调用方给定的输出目录，和多图 stitch 一样产出可随文章目录一起移动的本地 media 文件

当前 graph 主链默认不再从这里自动生成候选；正式输入改为人工标注的 `manual_reference_candidates`。

## 5. `reference_context.py`

这个文件解决两个问题：

1. 最终真实 ref 的稳定编号
   - `ref_001`、`ref_002` ...
2. 给每个 ref 生成尽量中性的 `introduction`

这里明确避免把 caption 里的结论性或观察性描述原样塞进 QA 输入，所以会做 setup-only 过滤。

但当前主链默认只保留“真实 ref 绑定与编号”这部分效果；`introduction` / reference context 的主动构造与注入实现仍在代码中，但默认停用。

## 6. `manual_reference_candidates.py`

人工标注候选虽然主要被 `manual_ref_review.py` 使用，但 graph 也会读它，所以归到 shared 更合理。

它负责：

- 目录路径约定
- `source_media_paths` 的稳定序列化与解析
  - 持久化时优先写成相对 `paper_dir` 的路径，避免论文目录在 `*_candidate` 和正式目录之间移动后失效
  - 读取时兼容历史绝对路径；若能映射到当前论文目录下的 `manual_reference_candidates/media/`，会自动重定向
- caption 中 citation hint 解析
- 主图 / Extended Data / Supplementary 图号归一化
- 区分普通 `Table N` 与 `Extended Data Table N`，避免人工候选和后续 linking 错并到同一 citation family
- ref type 推断
- bbox 归一化
- source block index 推断
- 候选 JSON 规范化

## 7. `article_dir_names.py`

这个文件解决“输出目录希望显示文章标题，但内部仍要保留稳定 `article_id`”的问题。

它负责：

- 读取 `data/output/evaluation/article_title_manual_overrides.csv`
- 读取 article taxonomy 的 `title`
  - 优先 `full_corpus_article_taxonomy_online.csv`
  - 缺失时回退 `full_corpus_article_taxonomy.csv`
- 按优先级解析标题
  - `override_title > taxonomy.title > article_id fallback`
- 过滤明显坏标题
  - 空串
  - `Abstract`
  - `n 0077` 这类内部编号
  - 与 `article_id` 只是格式差异但本质相同的占位值
- 生成安全目录名
  - 目录格式是 `sanitized_title__article_id__{article_id}`
  - 标题部分会做 ASCII 化、非法字符替换和长度裁剪
- 反解析目录名
  - 即使 `article_id` 自身包含 `__`，也能通过固定 marker 提取回原始 `article_id`

这个 helper 故意放在 `shared/`，因为 `scimmr.construction` 的 graph/qa 输出和 `scimmr.inference` 的 run/evaluation 输出都要复用同一套规则。
