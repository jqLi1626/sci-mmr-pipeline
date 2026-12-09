# scimmr.inference

`scimmr.inference` 是一个独立的 Python 包，用来对 `scimmr.construction` 生成的 `multihop_qa_output.json` 执行动作式交互，并测试 direct / agentic 回答。

## 目录结构

- `cli.py`
  - 命令入口。
- `core/`
  - 运行主流程、动作环境、目录布局、媒体处理、搜索抓取、轨迹和 token usage。
- `tests/`
  - 运行侧测试。

更细的职责拆分见 [CODE_LOGIC.md](./CODE_LOGIC.md)。

当前支持动作：

- `search`：使用 Serper 搜索；固定只返回标题/URL/snippet 列表，默认返回最多 10 条结果。
- `fetch_page`：使用 Jina 单独抓取指定网页。
- `fetch_image`：agentic 专用；按公开名（如 `figure1`、`table1`）加载一张图片，仅在下一个模型回合可见一次。属于 runner 侧显示动作，不调用底层环境。
- `update_image_caption`：可选 agentic 工具；在默认 `tool` 图像模式下更新某张已有图片的持久 caption，供后续回合在 `Available images` 清单里继续看到。
- `crop_image`：裁剪某张命名的原始图/表（如 `figure1`）；生成的裁剪图命名为 `figure1_crop1`，仅在下一个模型回合可见一次。
- `finish`：提交最终答案，需携带 `reasoning` 和 `text`；`react-json` 模式下由 runner 根据 `final_answer_text` 自动封装为内部 `submit_final_answer`。

论文的 Agentic Tool-Use 设置使用 `--agent-only --agent-image-mode inline --agent-tool-profile crop-only`：模型每轮直接看到原图/裁图像素，system prompt、function tools 和执行层只允许 `crop_image` 与 `finish`。默认的完整工具配置还支持网页检索。

## 设计目标

以 figure/table 作为主要证据来源，回答优先、关键不确定性驱动：

- 以图表证据为主要 grounding source，清晰区分直接观察、外部上下文和综合解读；
- 外部搜索只在图表证据不足以自信回答、且能明确要消除的关键不确定性时触发；
- 搜索聚焦单一 handle（如方法、指标、benchmark、异常、机制、对比关系），不合并无关概念；
- search 结果只是候选发现，不能直接用作最终证据；需要页面正文时显式调用 fetch_page；
- 外部阅读后，只在需要验证、限定或修正图表解释时才回到 crop_image；
- 当当前证据已足以回答且剩余不确定性不会改变核心结论时，立即提交最终答案；
- 最终答案可以从探索中补充新知识、uncertainties、alternative explanations、possible experimental concerns 或 future directions。

## 环境变量

```bash
export SERPER_API_KEY="..."
export JINA_API_KEY="..."
export RETRIEVAL_PROXY="socks5h://127.0.0.1:7891"
export OPENAI_API_KEY="..."
export COMPRESS_MODEL="deepseek-v4-pro-beta"
```

模型测试还需要：

```bash
export OPENAI_BASE_URL="http://your-openai-compatible-host:port/v1"
export OPENAI_API_KEY="your_api_key"
export RUN_MODEL="your-model-name"
```

`RETRIEVAL_PROXY` 会显式用于 Serper search 和 Jina fetch_page，不依赖 shell 里的 `HTTP_PROXY` / `HTTPS_PROXY`。Serper 对临时网络错误和 408/425/429/500/502/503/504 会做 3 次短重试。

当 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 和 `COMPRESS_MODEL` 同时存在时，`fetch_page` 抓到的网页正文会先通过该 OpenAI-compatible endpoint 做压缩，再喂给后续主模型；压缩失败不会中断抓页，只会回退到原文。系统侧 `fetch_max_chars` 默认是 `12000`，它控制进入压缩环节前允许保留的最大原文字符数。

## CLI

从 QA 目录批量跑答题：

```bash
python -m scimmr.inference run \
  --input-dir data/output/qa/<qa_batch> \
  --model "$RUN_MODEL" \
  --base-url "$OPENAI_BASE_URL" \
  --api-key "$OPENAI_API_KEY"
```

输出会写到：

```text
data/output/run/<run_model>_<run_mode>_<timestamp>/<discipline>/<article>/
```

默认不加 `--agent-only` 时，`<run_mode>` 为 `direct_agentic`。
`--direct-only --direct-evidence-mode hint` 会把 `<run_mode>` 写成 `direct_evidence_hint`，用于和普通 direct baseline 区分。
`--direct-only --direct-input-mode caption` 会把 `<run_mode>` 写成 `direct_caption`。
默认 direct+agentic run 若加 `--direct-evidence-mode hint`，`<run_mode>` 会写成 `direct_agentic_evidence_hint`。
`--agent-tool-profile crop-only` 会在 run mode 里追加 `_crop_only`；`--agent-image-mode inline` 会追加 `_inline_images`；`--enable-caption-tool` 会追加 `_caption_tool`，避免覆盖默认 agentic 结果。

若要跑“原始 figure/table + question + evidence 提示”的 direct-only 实验，使用：

```bash
python -m scimmr.inference run \
  --input-dir data/output/qa/<benchmark_qa_batch> \
  --model "$RUN_MODEL" \
  --base-url "$OPENAI_BASE_URL" \
  --api-key "$OPENAI_API_KEY" \
  --direct-only \
  --direct-evidence-mode hint
```

该模式只追加 evidence statement 提示，仍会附原始 figure/table 图片；默认 `--direct-evidence-mode none` 保持原 direct prompt。

若要跑“只给 source-paper captions + question、不提供图片”的 direct-only 实验，使用：

```bash
python -m scimmr.inference run \
  --input-dir data/output/qa/<benchmark_qa_batch> \
  --model "$RUN_MODEL" \
  --base-url "$OPENAI_BASE_URL" \
  --api-key "$OPENAI_API_KEY" \
  --direct-only \
  --direct-input-mode caption
```

该模式发送完整 `caption_text`，不附图片像素，并在任一引用缺少 caption 时于请求前报错；不能与 `--direct-evidence-mode hint` 同时使用。

并发跑多个模型，并让每个模型在自身 run 完成后立刻开始评测：

```bash
python -m scimmr.inference run-model-pipelines \
  --input-dir data/output/qa/<benchmark_qa_batch> \
  --judge-model gemini-3.5-flash \
  --judge-base-url "$OPENAI_BASE_URL" \
  --judge-api-key "$OPENAI_API_KEY" \
  --max-workers 5 \
  --model-spec 'model-a::model-a::http://your-openai-compatible-host:port/v1::env:OPENAI_API_KEY' \
  --model-spec 'model-b::model-b::http://another-openai-compatible-host:port/v1::env:OPENAI_API_KEY'
```

若要跑“不带查看图片工具、图片直接进上下文”的 agentic 实验，在 `run`、`run-model-pipelines` 或 `run-batch-test` 后加：

```bash
--agent-image-mode inline
```

若要在默认 `fetch_image`/`crop_image` 临时显图模式上增加图片 caption 记忆工具，则加：

```bash
--enable-caption-tool
```

若要跑“只给 crop 操作”的 agentic 实验，则加：

```bash
--agent-image-mode inline --agent-tool-profile crop-only
```

该模式下 prompt 不再描述搜索、抓页、显图或 caption 工具；如果模型仍输出这些动作，runner 会记录为 `invalid_visible_action`，不会执行。

这个命令的并发粒度是“每个模型一个 worker”。单个 worker 内部顺序执行：

1. agentic `run`
2. 对该模型已成功落盘的 article 结果做 agentic `evaluate`

若某个 candidate 一直调工具直到 `max_agent_turns`，run 会把状态记成 `model_turn_limit_reached`；worker 不会因此中断，后续评测会把它当作无最终答案继续统计。

初始化运行目录：

```bash
python -m scimmr.inference init-task \
  --qa-json /path/to/multihop_qa_output.json \
  --run-dir /tmp/qa-agent-run \
  --question-prefix "optional prefix persisted into task.json"
```

执行动作：

```bash
python -m scimmr.inference run-action \
  --run-dir /tmp/qa-agent-run \
  --action-json '{"action_type":"crop_image","ref_id":"ref_001","bbox":[0.1,0.1,0.8,0.9]}'
```

这里的 `run-action` 是底层环境调试接口，因此 `crop_image` 仍直接使用内部 `ref_id`；模型可见接口见后面的 “Model-facing Action Payloads”。

如需手工调试搜索结果数量，可在 `run-action` 传 `--search-result-count N`；`search` action 始终只返回结果列表，不自动抓网页正文。

查看轨迹：

```bash
python -m scimmr.inference replay --run-dir /tmp/qa-agent-run
```

批量测试 direct 和 agentic 回答：

```bash
python -m scimmr.inference run-batch-test \
  --candidates-dir data/output/qa/<qa_batch>/<discipline>/<article> \
  --out-dir /tmp/figure-qa-run/<article> \
  --model "$RUN_MODEL" \
  --base-url "$OPENAI_BASE_URL" \
  --api-key "$OPENAI_API_KEY" \
  --search-result-count 10 \
  --fetch-max-chars 12000 \
  --max-agent-turns 50
```

`search` 始终只返回标题/URL/snippet 列表，由 agent 自己决定是否以及何时调用 `fetch_page`。

`run-batch-test` 默认使用 `tool-only` agent mode，并会向 stderr 输出即时进度日志，包括候选样本、direct 请求、agent 每轮决策和动作执行结果；最终汇总 JSON 仍输出到 stdout。需要安静模式时可追加 `--quiet-progress`。
当前 agentic 模型调用的输出上限统一为 `8192` tokens，用于降低长 JSON / 长工具参数在研究型提示词下被截断的概率。

## Model-facing Action Payloads

`run-batch-test` 的 agentic 模型始终看到题面以及一份持久的 `Available images` 文本清单（公开名如 `figure1`、`table1`、`figure1_crop1`）。默认 `--agent-image-mode tool` 下，初始不附带任何图像像素，模型需要通过 `fetch_image` 或 `crop_image` 把图片调入下一轮上下文；`--agent-image-mode inline` 下，当前清单里的原图和 crop 图像像素会直接附在每一轮上下文里，因此不暴露 `fetch_image` 工具。默认 `tool-only` 模式下，模型每轮通过原生 function calling 调用工具，每个工具调用都需包含 `reasoning` 字段（公共 working-memory note）说明思考过程。最终步骤调用 `finish` 提交答案。可选 `react-json` 模式：模型每轮显式输出 `reasoning`，再输出 `decision="act"` 加一个中间动作，或输出 `decision="finish"` 加 `final_answer_text`；runner 会把 finish 决策自动封装成内部 `submit_final_answer`。模型调用 `crop_image` / `fetch_image` 时使用公开 `image_name`，runner 会在内部把 `crop_image` 映射回环境需要的 `ref_id`。`--agent-tool-profile crop-only` 会把可见工具和 prompt 同步收紧为 `crop_image` + `finish`，并要求 inline 图像上下文。

默认 `tool` 图像模式下，图像像素是临时的：`fetch_image` 或 `crop_image` 之后，返回的图像只附在下一个模型回合一次。若后续回合需要图中观察到的事实，必须在下一个动作的 `reasoning` 里把这些事实 carry forward。开启 `--enable-caption-tool` 后，模型还可以调用 `update_image_caption` 把某张已有图片的简短观察摘要写回持久清单。

停止/计数口径：agentic 运行只在 `model_turn_count` 达到 `max_agent_turns` 时停止。每个模型动作（`fetch_image`、`update_image_caption`、`crop_image`、`search`、`fetch_page`、`finish`）都消耗一轮 `model_turn_count`。`fetch_image` 和 `update_image_caption` 是 runner 侧动作，不调用底层环境，因此不增加 `env_action_count`；但它们仍属于模型可见 agent action。`env_action_count` / `successful_env_action_count` 仅作底层环境动作统计，不应当作完整 agent 动作总数，也不作为停止条件。

### search

```json
{
  "action_type": "search",
  "reasoning": "Need external benchmark context to interpret the table.",
  "query": "paper title figure benchmark"
}
```

所有动作都必须给出 `reasoning`，说明思考过程和这一步想减少什么不确定性。`search` 的 observation 会返回 `results` 和 `blocked_results`。如果需要正文，agent 必须自己根据 `results` 里的 `url` 调用 `fetch_page`。

### fetch_page

```json
{
  "action_type": "fetch_page",
  "reasoning": "Look for the dataset size and evaluation setup on the official page.",
  "url": "https://example.com"
}
```

`fetch_page` 的正文会交给压缩模型，系统侧 `fetch_max_chars` 默认值为 `12000`，用于限制进入压缩环节前的最大原文字符数。`reasoning` 会一起送进压缩上下文，帮助压缩结果聚焦到这次抓页想找的信息。运行时仍兼容旧轨迹里的 `reasoning_brief` 和 `purpose` 字段。

### fetch_image

```json
{
  "action_type": "fetch_image",
  "reasoning": "No prior visual observation is available yet. Inspect figure1 to identify the main panels and decide whether a crop is needed.",
  "image_name": "figure1"
}
```

`fetch_image` 是 agentic 专用、runner 侧的显示动作：它把清单中某张命名图片安排进下一个模型回合一次，不调用底层环境。`image_name` 必须来自 `Available images` 清单（如 `figure1`、`table1`、`figure1_crop1`）。

### update_image_caption

```json
{
  "action_type": "update_image_caption",
  "reasoning": "The previous image view exposed the key trend and label mapping; store it so later turns can refer to it without seeing the pixels again.",
  "image_name": "figure1",
  "caption": "Two-panel figure comparing baseline and proposed method; the right panel shows higher accuracy for the proposed method across all shown settings."
}
```

`update_image_caption` 只在默认 `tool` 图像模式且开启 `--enable-caption-tool` 时暴露。它不调用底层环境，只把 `caption` 写回对应图片的持久 `Available images` 清单。

### crop_image

```json
{
  "action_type": "crop_image",
  "reasoning": "Carry-forward: figure1 shows a rising trend, but the legend is too small to read. Crop the legend to identify the groups.",
  "image_name": "figure1",
  "bbox": [0.1, 0.2, 0.8, 0.9]
}
```

`image_name` 必须是 `Available images` 清单中的原始图/表名（如 `figure1`、`table1`）。`bbox` 的四个坐标顺序是 `[left, top, right, bottom]`，都按原图宽高归一化到 `[0, 1]`。裁剪成功后会生成命名裁剪图（如 `figure1_crop1`）并加入清单，仅在下一个模型回合可见一次。

### finish

```json
{
  "action_type": "finish",
  "reasoning": "Explain why the available evidence is sufficient to answer.",
  "text": "final answer text..."
}
```

建议 `final_answer_text` 在回答题面问题之外，按需补充：

- 图表直接支持的依据；
- 外部信息如何帮助解释；
- 这轮探索额外学到了什么新知识；
- uncertainty / alternative explanations；
- possible experimental concerns；
- follow-up experiment / future research directions / open questions。

## Run Outputs

每个运行目录会生成：

- `task.json`
- `agent_state.json`
- `run_summary.json`
- `trajectory.jsonl`
- `trajectory.json`
- `crops/`

其中 `task.json` 会单独保存原始 `question` 和可选的 `question_prefix`；模型实际看到的是两者拼接后的 effective question。

`run_summary.json` 只保留状态汇总、计数和关键结果，不重复写逐轮历史。

`run_summary.json` 里的计数口径分为三类：

- `model_turn_count`
  - 模型被请求生成动作的总轮数；tool-only 模式下一次主模型请求算一轮。`max_agent_turns` 按这个口径限制。
- `env_action_count`
  - 真正送进运行环境执行的动作总数，包含成功和失败。
- `successful_env_action_count`
  - 环境执行成功的动作数；仅作日志/分析用，不作为停止条件。

到达 `max_agent_turns` 上限且没有 `final_answer` 时，状态写为 `model_turn_limit_reached`。不再因为连续格式错误或连续环境失败提前停止。

`trajectory.jsonl` 会按行记录 agentic 每轮完整交互日志，包括首轮 `system_prompt` / `user_prompt` 初始化、后续 observation history、模型原始回复、失败 fallback、动作和 observation。

`trajectory.json` 是同一份轨迹的 pretty-printed 版本，方便人直接阅读。

`raw_model_responses.jsonl` 这类旧的单独原始回复文件已经不再使用，逐轮原始回复会直接写进 `trajectory`。

batch 测试输出目录还会生成：

- `candidate_XX_answers.json`
- `summary.json`
