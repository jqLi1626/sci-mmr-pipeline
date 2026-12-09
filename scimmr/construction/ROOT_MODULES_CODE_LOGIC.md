# `scimmr.construction` 根目录模块逻辑

这个文件只覆盖不适合再塞进某个子目录的根级模块。

## 1. 根级模块分工

- `__main__.py`
  - 只做包入口转发。
  - `python -m scimmr.construction ...` 最终进入 `cli/main.py`。
- `manual_ref_review.py`
  - 本地人工标注服务。
  - 负责扫描论文目录、渲染 PDF 页、回传文本层、保存框选候选、维护 `manual_reference_candidates/`。
- `manual_ref_bundle.py`
  - 人工标注分发工具。
  - 负责把待标论文打包、把回传结果重新打包、把结果导回原始目录。
- `benchmark_subfigure_review.py`
  - benchmark 图片子图数标注服务。
  - 负责扫描 `benchmark/<discipline>/<article>/images/*.png`，在网页里逐张填写 `subfigure_count`，并把结果保存到 JSON。
- `title_override_review.py`
  - 本地标题覆写审阅服务。
  - 负责读取 `article_title_manual_overrides.csv`，定位每篇文章的本地 PDF，并在网页里直接修改 `override_title`。
- `subgraph_closure.py`
  - 纯图算法工具。
  - 提供 support closure 扩张、ref/basis 计数和子图质量统计。
  - 当前更像独立分析工具，不是 CLI 主链路入口。

## 2. 人工标注链路

人工 ref 相关代码故意放在根目录，而不是塞进 `core/graph/`，因为它的职责不是抽图算法，而是“给抽图提供候选输入”。

执行关系：

1. `manual-ref-review`
   - 启动 Flask 服务。
   - 扫描 `--root` 下同时具备 `content_list_v2.json` 和 PDF 的论文目录。
   - 可用 `--exclude-root` 排除另一个根目录下同名或同相对路径的论文，便于只标注 candidate 中尚未进入正式集合的文章。
   - 可用 `--prewarm-pages` 后台预渲染 PDF 页到 `tmp/manual_ref_review_page_cache/`，减少后续打开文章时的等待。
   - 候选保存在每篇论文自己的 `manual_reference_candidates/` 下。
2. `extract`
   - 不直接依赖网页服务。
   - 只在运行时读取 `manual_reference_candidates/manual_reference_candidates.json`；当前主链要求这份人工候选输入存在，已不再回退自动候选提取。
3. `manual-ref-export-bundle` / `manual-ref-pack-results` / `manual-ref-import-results`
   - 解决多人离线标注协作，不参与图推理本身。
4. `title-override-review`
   - 启动另一套 Flask 服务。
   - 按 CSV 行展示坏标题候选，优先把本地 PDF 渲染成页图预览，并叠一层可复制的透明文字层；没有 PDF 的条目标红提示，等待后续补齐。
   - 保存时直接回写 `override_title` 到原 CSV，不生成第二份导出文件。
5. `benchmark-subfigure-review`
   - 启动单页图片标注服务。
   - 只扫描 benchmark 目录里的 `images/*.png`，不读 QA JSON，也不依赖 PDF。
   - 保存时把每张图片的 `subfigure_count` 写入 `subfigure_annotations.json`，方便后续继续补标或导出。

## 3. `manual_ref_review.py` 内部职责

可以按四层看：

1. 论文扫描与分片
   - `ReviewPaper`
   - `_validate_shard()`
   - `_paper_ids_for_shard()`
2. PDF 读取与前端展示数据
   - `_render_page()`
   - `_page_text_overlay()`
   - `_paper_payload()` / `_paper_detail_payload()`
   - 首页文章列表依赖内联前端脚本启动后请求 `/api/papers`；如果脚本本身语法错误，页面会只剩静态壳子而没有文章列表，因此相关前端逻辑需要保持可被浏览器直接解析。
   - 前端打开论文后立即加载全部 PDF 页，保证翻页和滚动时不再等待逐页渲染。
   - PDF 图片 URL 保持稳定，便于浏览器和后端缓存复用。
   - `_render_page()` 会优先读取磁盘页缓存，缺失时再用 PyMuPDF 渲染并写入缓存。
   - 文字层只在 Text Select 或当前可见页需要时加载，避免打开论文时同步抽取全篇文本。
   - 右侧标注栏隐藏 `Current Region` 预览区，`Edit Candidate` 与 `Saved Regions` 两块等分可用高度；低高度或小屏布局下仍允许滚动，避免候选列表被压缩到不可见。
   - 右侧 `Mark Completed` 勾选框直接读写论文的 review state；左侧文章卡片只有在勾选完成后才显示绿色完成态，未勾选保持默认样式。
3. 候选保存
   - `_coerce_render_bbox()`
   - `_pdf_bbox_from_render_bbox()`
   - `_write_crop_image()`
   - `_persist_candidates()`
   - 保存到 `manual_reference_candidates.json` 时，`source_media_paths` 会写成相对论文目录的路径，而不是绝对路径。
   - 若历史候选里的截图路径失效，媒体接口会用保存的 `page_index` 和 `source_bboxes` 从 PDF 临时重建预览图。
4. Web 路由
   - `create_manual_reference_review_app()`
   - `run_manual_reference_review_server()`
   - 服务启动时会先扫描一遍论文；若后续有人把某篇论文从当前 `candidate` 根目录移走，列表接口会在请求时自动跳过并剔除失效论文，避免整页因单篇缺文件而返回 500。

这部分代码比较大，是因为它同时承担后端 API、PDF 渲染、截图落盘和 review state 管理。

## 4. `manual_ref_bundle.py` 内部职责

- `_scan_reviewable_papers()` 先建立“可分发论文集合”。
- `export_manual_reference_assignment_bundle()` 导出离线标注包。
- `pack_manual_reference_review_results()` 只回收标注结果，不重复打包 PDF。
- `import_manual_reference_review_results()` 按论文相对路径把结果导回原目录，并控制是否允许覆盖。

这里的关键约束是“按论文相对路径恢复”，所以 bundle 的 manifest 是必要元数据，不是冗余包装。

## 5. `title_override_review.py` 内部职责

可以按三层看：

1. CSV 读取与论文定位
   - `TitleOverrideReviewService._load_entries()`
   - `_source_path_from_csv()`
   - `_paper_dir_from_source_path()`
   - 每行用 `(discipline, article_id)` 作为稳定 key，并尝试从 `source_markdown_path` 回推论文目录。
2. 覆写值保存
   - `TitleOverrideReviewService.update_override_title()`
   - 直接更新匹配行的 `override_title`，先写临时文件，再原子替换原 CSV。
3. Web 路由
   - `create_title_override_review_app()`
   - `run_title_override_review_server()`
   - 前端通过 `/api/entries` 拉列表，通过 `/api/entries/<key>/pages/<page>/image` 读取页图，通过 `/api/entries/<key>/pages/<page>/text` 读取文字层，通过 `POST /api/entries/<key>` 保存新标题。

这部分故意保持独立，没有混进 `manual_ref_review.py`，因为它处理的是“标题覆写 CSV 审阅”，不是框图候选标注。

## 6. `subgraph_closure.py`

这个文件和 `core/qa/subgraph.py` 有关联，但定位不同：

- `core/qa/subgraph.py`
  - 面向 QA 构造，围绕 witness 选择和候选多样性。
- `subgraph_closure.py`
  - 面向一般 support closure 分析，提供更中性的图遍历统计能力。

如果后面要删或并，优先先确认当前是否还有外部脚本依赖它。
