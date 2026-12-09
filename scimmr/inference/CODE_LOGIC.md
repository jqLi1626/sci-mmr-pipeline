# scimmr.inference 代码逻辑

`scimmr.inference` 现在改成“根目录保留入口，内部实现下沉到 `core/`”。

## 目录分层

- 根目录
  - `__main__.py`
    - `python -m scimmr.inference` 的包入口。
  - `cli.py`
    - 暴露 `run`、`run-model-pipelines`、`init-task`、`run-action`、`replay`、`run-batch-test`。
  - `model_pipeline.py`
    - 面向“多个模型并发跑同一 QA 集，并在各自 run 完成后立刻开始评测”的场景。
    - `run-model-pipelines` 通过重复的 `label::model::base_url::api_key_or_env` worker 配置启动模型级并发；默认最多并发 5 个 worker。
    - 每个 worker 在同一进程里顺序执行 `agentic run -> agentic evaluation`，不同 worker 之间并发。
    - run 阶段复用 `core.runner.run_batch()`，但不沿用 CLI 级“有文章失败就整体抛错退出”的口径，而是记录 article 级失败并继续后续文章；成功文章会写入 batch summary，供本 worker 的评测阶段继续消费。
    - evaluation 阶段直接对 run 成功的文章目录调用 `scimmr.evaluation.core.evaluation_runner.run_evaluation_from_run_dir()`，固定 `include_direct=False`、`include_full=True`，即只评测 agentic 结果。
    - `model_turn_limit_reached` 仍视为正常 run 结果：说明模型在工具循环里耗尽了轮数但没有提交最终答案；该样本仍会落盘并进入后续评测，而不是中断 worker。
  - `prepare_caption_benchmark.py`
    - 从 benchmark sample list 与一个已完成的 canonical run 精确恢复样本集合，解析仍存在或已迁移的 QA JSON，只复制 QA JSON 到 caption-only 输入视图；复制前校验样本键、引用全集、caption 非空、总样本数与总引用数，并写出来源 manifest。
  - `core/`
  - `runner.py`
    - direct / agentic 跑题主流程，组织 batch 输出。
    - direct 默认输入会把题目文本、`Figure N:` / `Table N:` 标签和对应图片交错发送，按 `selected_reference_ids` 的顺序显式标注引用；`--direct-evidence-mode hint` 只在 direct 用户文本后追加 evidence statement 提示，仍保留原始 figure/table 图片，并在 `run_record.json` 记录 `direct_evidence_mode`、`direct_reference_media_attached` 和 `direct_evidence_hints`。默认 `none` 完全保持 baseline prompt。
    - `--direct-only --direct-input-mode caption` 启用 caption-only direct：请求中只发送题目和各引用的完整 source-paper `caption_text`，不解析或附加图片像素，也明确要求模型不得声称看过图片。缺少任一 caption 时会在请求前失败；记录中写入 `direct_input_mode=caption`、`direct_reference_media_attached=false`、caption 数量与引用明细。
    - direct 模式会把兼容后端返回的原始模型响应写入 `direct_raw_model_response`，并抽取 `choices[].message.reasoning_content` / `reasoning` / `thinking` / `thought` 中的可读公开字段和 `usage.completion_tokens_details.reasoning_tokens` 到 `direct_reasoning_trace`。`reasoning_tokens` 只是 provider 计数，不等于拿到了可读思考过程；agentic 工具参数里的 `action.reasoning` 仍只是公开 working-memory note。
    - agentic 默认 `--agent-image-mode tool` 时先发一份持久的 `Available images` 文本清单（公开名 `figure1` / `table1` / `figure1_crop1`），初始不附原始图像像素；`--agent-image-mode inline` 时每轮把当前清单里的原图和 crop 图像像素直接附到上下文里。
    - OpenAI-compatible 请求默认不再强制写入 `temperature`，交给后端按模型默认值处理。
    - 所有模型统一走 OpenAI-compatible `chat/completions`；若 `base_url` 误写成 `.../messages`，runner 只会把 URL 归一化回同级 `chat/completions`，不会切换到另一套 native payload。
    - `_post_chat` 对 `qwen3.*` 对话型号（非 VL）在请求 payload 顶层注入 `enable_thinking=False`：这类模型默认 thinking 模式，thinking 下不支持 `tool_choice=required`，关闭后 required 直接可用，避免每轮回退 auto。`enable_thinking` 是 DashScope 原生参数，非 thinking 模型会忽略它，故对 qwen3 对话系列统一注入是安全的。
    - agentic 默认使用 `tool-only`：模型每轮通过原生 function calling 调用工具，每步必须输出 `reasoning`，最终步骤调用 `finish` 工具提交答案。也可选 `react-json` 模式：模型每轮显式输出 `reasoning`，并在 `decision="act"` 时执行中间动作，或在 `decision="finish"` 且给出 `final_answer_text` 时由 runner 先保留为模型可见的 `finish` 动作，再通过 `_visible_action_to_internal()` 统一转换为内部 `submit_final_answer` 动作；这样 `crop-only` 的可见动作白名单仍只需要允许 `crop_image` 和 `finish`。
    - `--agent-tool-profile` 默认是 `full`；新增 `crop-only` 实验 profile。`crop-only` 必须配合 `--agent-image-mode inline`，system prompt、function tools 和执行层允许动作都会同步收紧为 `crop_image` + `finish`；模型可见上下文只描述裁剪和提交答案，不出现 `search` / `fetch` / external context 相关提示。即使 fallback 文本或 `react-json` 输出了不可用动作，runner 也只记录 `invalid_visible_action`，不会执行。
    - agentic 模型调用的输出上限统一为 `8192` tokens，包括 `tool-only` 主路径、`react-json` 主路径和文本 fallback，以降低长 JSON / 长工具参数被截断后触发格式错误的概率。
    - research-oriented agent system prompt 固定开启，不再保留单独的 CLI 开关。
    - 模型可见的 `crop_image` 只暴露 `image_name` 和 `bbox`；`image_name` 必须来自 `Available images` 清单（如 `figure1`、`table1`），`bbox` 固定解释为归一化后的 `[left, top, right, bottom]`，并明确使用原图左上角为原点、`x` 向右、`y` 向下，不再暴露旧的 `reference_type` / `reference_number` / `label` 字段。模型面文本中不再出现 `ref_id`、`internal reference ids`、`source_image_path` 等实现概念。
    - `fetch_image` 是 runner 侧、agentic 专用的显示动作：它不调用 `QAOperationEnvironment.run_action()`，而是把清单中某张命名图片安排进下一个模型回合一次。它仍消耗一轮 `model_turn_count`，也属于模型可见 agent action，但不增加底层 `env_action_count`。`inline` 图像模式不暴露 `fetch_image`，因为图片已经直接附在每轮上下文里。
    - 默认 `tool` 图像模式下，图像像素是临时的：`fetch_image` 或 `crop_image` 成功后，对应像素只附在下一个模型回合一次，之后不再保留。所有工具的 `reasoning` 描述统一为公共 working-memory note，要求模型把图中观察到的事实 carry forward，避免像素消失后信息丢失。
    - 可选 `--enable-caption-tool` 只在默认 `tool` 图像模式且 `agent_tool_profile=full` 时生效，会给模型增加 runner 侧 `update_image_caption` 工具。该工具不调用底层环境、不增加环境动作计数，只更新持久 `Available images` 清单里的 caption，供后续回合继续看到图片观察摘要。
    - `crop_image` 内部仍走环境（生成裁剪图），但模型面 schema 用 `image_name` + 归一化 `bbox`，并且只能裁原始图/表，不能把 `figure1_crop1` 这类 crop 输出继续作为裁剪源。裁剪成功后会以 `figure1_crop1` 这类公开名加入持久清单，并安排进下一个模型回合一次；旧的 `crop_image_paths` 累积逻辑已移除，每轮附图只由 `image_inventory`（持久清单）和 `pending_one_turn_images`（一次性，用完即清空）决定。`_observation_for_model()` 会在送给模型前剥掉 `ref_id` / `source_image_path` / `cropped_image_path` 等本地路径字段。
    - agent prompt 和 tool description 固定把 `search` 描述成只返回标题/URL/snippet 列表；需要正文时必须显式再调用 `fetch_page`。
    - research-oriented prompt 现在收紧为“回答优先、关键不确定性驱动”：外部搜索只应在图表证据不足以自信回答、且模型能明确说明要消除哪个关键不确定性时触发。
    - prompt 不再把用户问题描述为开放式 research entry point；额外探索只作为回答所需的有限补充，而不是默认目标。
    - prompt 也不再暗示“每次搜索后都要再裁图/回看图表”；只有在需要验证、限定或修正图表解释时才回到 `crop_image`，并且避免对同一区域重复裁剪，除非上一轮裁图不可读。
    - `search` 被明确定位为候选来源发现步骤；`search` 结果只是 triage，不应直接作为最终证据。如果外部信息会进入最终答案，至少要先 `fetch_page` 一次，不要只停留在 snippet。
    - `search_result_count` 是系统侧唯一的搜索结果数量控制，默认值为 `10`；模型侧不再暴露 `search.top_k`。
    - `fetch_max_chars` 保留为系统侧显式抓页上限，默认值为 `12000`；只用于 `fetch_page` 的原文截断和压缩输入控制，模型侧不再暴露 `fetch_page.max_chars`。
    - prompt 中不再要求模型填写 `evidence_gap`、`motivation`、`expected_gain` 一类 rationale 字段；`tool-only` 模式要求每个工具调用都携带 `reasoning`，说明思考过程和这一步要减少什么不确定性。
    - `tool-only` agent 优先用 `tool_choice="required"`，若后端以 4xx 明确报出与 thinking / compatibility 冲突，则自动回退到 `tool_choice="auto"`。
    - 若兼容后端返回空的 tool arguments（如 `""` / `null` / `{}`），会立刻报错并触发现有 text JSON fallback，而不是静默当成空 action 执行。
    - 若 Claude / 兼容后端在动作阶段返回了不可执行的原始响应，失败记录里会同时保留 `tool_response` 和 `text_response`，便于排查是工具调用格式坏掉还是文本 fallback 不可解析。
    - agentic run 现在把 prompt、原始模型回复、失败 fallback、动作和 observation 统一写入 `agentic_run/trajectory.jsonl`，并同步生成更易读的 `agentic_run/trajectory.json`；首轮单独记录一次 `system_prompt` 和基础 `user_prompt`，后续每轮只追加本轮新增的历史与模型/环境交互信息。
    - `run_summary.json` 只保留状态、计数和最终结果，不再重复保存逐轮历史；旧的 `raw_model_responses.jsonl` / `prompt_log.jsonl` 已经合并进 `trajectory`。
    - structured `run_record.json` 需要继续保留 `agentic` 字段（`run_dir`、`status`、`final_answer`、`trajectory`、`token_usage` 等），因为 `scimmr.evaluation` 的 full-agent 评测直接依赖这些信息恢复最终答案、轨迹和 token 统计；不能只留 `trajectory_path` 再删掉 `agentic`。
    - observation history 在保留原始失败记录之外，还会为常见格式错误补充简短纠错提示，例如空 arguments、非法 JSON、`final_answer_text` 缺失、`finish.text` 缺失、可见引用号不合法等，帮助模型在下一轮修正输出。`crop-only` 的 history reminder 会使用专门版本，只提裁剪、附图像素、crop observations 和用户问题，不引入外部检索语境。
    - 当 `model_turn_count` 进入最后两轮时，runner 会在模型可见 observation history 前追加 turn-limit instruction：倒数第二轮提示尽量提交答案，最后一轮明确要求用当前证据提交 best-effort `finish`；`crop-only` 版本只提 `crop_image` 和 `finish`。
    - prompt 中的终止条件不再使用“明显/最显著/高价值”这类主观措辞；现在要求 agent 只在“当前证据已足以回答，且剩余不确定性不会改变核心结论或引入重要限定”时结束。
    - 重要限定被具体化为：比较是否成立、证据是强还是仅提示性、关键指标/数据集含义是否明确、关键图表歧义是否消除、结果是否会被误解。
    - agentic 运行会区分 `model_turn_count`、`env_action_count` 和 `successful_env_action_count` 三套计数。
    - `max_agent_turns` 只约束模型轮数（tool-only 模式下一次主模型请求算一轮）；到达上限且没有 `final_answer` 时，状态写为 `model_turn_limit_reached`。
    - `env_action_count`、`successful_env_action_count`、`failed_env_action_count` 继续统计，但只作为底层环境动作日志/分析用，不作为停止条件，也不代表完整 agent 动作总数；`fetch_image` / `update_image_caption` 是 runner 侧显示/记忆动作，不调用环境，因此不增加这几个计数，但仍应在模型可见 agent action 分析中计入。`crop-only` profile 下这两个动作不暴露且会被执行层拒绝。
    - 不再因为连续格式错误或连续环境失败提前停止；runner 会持续到 `max_agent_turns` 或 `submit_final_answer` 成功。
    - `submit_final_answer` 成功后立即 `completed`。
  - `environment.py`
    - 单个 agent run 的动作环境和状态持久化。
    - `search` 固定只返回搜索结果列表，不再自动抓网页正文。
    - 显式 `fetch_page` 仍保留，并继续写入 `fetch_history` / `fetch_counter`。
    - `tool-only` 模型侧 `fetch_page` 提供 `url` 和 `reasoning`；`reasoning` 会进入网页压缩上下文，用于按本次抓页想找的信息聚焦压缩内容。运行时仍兼容旧轨迹里的 `reasoning_brief` 和 `purpose` 字段。
    - 读取旧运行目录时会过滤已删除的历史字段，保证旧 `agent_state.json` 仍可 `replay()` / `finalize_run()`。
    - `turn_index` 保持为环境动作序号；成功/失败环境动作计数单独写入 state 和 run summary。
  - `batch_layout.py`
    - QA / run / evaluation 的目录发现和输出布局。
    - 输出根目录必须对齐仓库级 `data/output/`，不能漂移到包内 `scimmr/inference/data/output/`。
    - 模型目录名会把 `kimi-k2.7-code` 归一化为 `kimi-k2.7`；这两个标签在当前评测口径下视为同一个模型，run 和 evaluation 批次应落到同一个模型名下。
    - 文章目录默认不再直接使用原始 `article_id`；会复用 `scimmr.construction.shared.article_dir_names` 的标题解析规则，优先输出 `sanitized_title__article_id__{article_id}`，但仍能稳定反解析回原始 `article_id`。
    - `infer_run_batch_identity()` 会同时识别 `agent_only/direct_skipped`、`direct_only/agentic_skipped`、`direct_evidence_mode`、`direct_input_mode`、`agent_image_mode`、`enable_caption_tool` 与 `agent_tool_profile`，保证 evaluation 能恢复真实的 run mode。caption-only direct 的 run mode 是 `direct_caption`；evidence-hint direct-only 是 `direct_evidence_hint`，direct+agentic evidence-hint 是 `direct_agentic_evidence_hint`；`crop-only` run mode 会带 `_crop_only`，例如 `agentic_crop_only_inline_images`。
  - `qa_loader.py`
    - 把 `multihop_qa_output.json` 归一化为任务视图。
  - `schemas.py`
    - task、action、state、observation 的数据结构。
  - `search.py`
    - 搜索和网页抓取 provider。
    - `default_search_provider()` 和 `default_page_fetch_provider()` 都显式读取 `RETRIEVAL_PROXY`，让 Serper/Jina 检索不依赖 shell 里的 `HTTP_PROXY` / `HTTPS_PROXY`。
    - Serper search 对 timeout、network/remote protocol error，以及 HTTP 408/425/429/500/502/503/504 做短重试，避免代理偶发 502 直接污染 agentic 轨迹。
  - `compression.py`
    - 抓取网页的可选压缩层。
  - `media.py`
    - 引用媒体路径解析和裁剪辅助。
  - `trajectory.py`
    - 轨迹落盘、读取，并同步维护 `trajectory.jsonl` 和 `trajectory.json`。
  - `token_usage.py`
    - token usage 采集和汇总。
- `tests/`
  - 运行侧 CLI、runner、environment、search 等测试。

## 关键入口

- `run`
  - 接受 `qa` 根目录、时间批次、学科目录、文章目录或单个 `candidate_XX/`。
  - 递归发现 `multihop_qa_output.json`。
  - 默认写到 `data/output/run/<run_model>_<run_mode>_<timestamp>/<discipline>/<article_dir>/`。
  - `--direct-only` 时，`<run_mode>` 写成 `direct`；再加 `--direct-input-mode caption` 时写成 `direct_caption`，且不能与 evidence hint 组合；若改用 `--direct-evidence-mode hint`，写成 `direct_evidence_hint`。`--agent-only` 时写成 `agentic`；两者都不加时写成 `direct_agentic`，若加 evidence hint 则写成 `direct_agentic_evidence_hint`。`--agent-tool-profile crop-only` 会追加 `_crop_only`，`--agent-image-mode inline` 会追加 `_inline_images`，`--enable-caption-tool` 会追加 `_caption_tool`，用于避免新实验覆盖旧 run/evaluation 批次。
- `run-model-pipelines`
  - 面向 benchmark 一类多模型矩阵实验。
  - 输入仍是 QA 目录，但模型列表通过重复的 `--model-spec` 提供；默认并发 worker 数是 `5`。
  - 每个 worker 的 run 阶段固定走 `agent_only` 口径；即使个别文章失败，也会继续后面的文章，并尽量让评测阶段消费已经成功落盘的 run 结果。
- `run-batch-test`
  - 面向单篇文章目录直接跑底层 batch answer harness。
- `init-task` / `run-action` / `replay`
  - 面向单个 agentic run 目录做交互式调试。

## 职责边界

- `scimmr.inference`
  - 负责运行生成好的 QA，维护动作环境和 batch answer run。
- `scimmr.evaluation`
  - 负责评测和聚合。
- `scimmr.construction`
  - 负责建图和构造 QA。
