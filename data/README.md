# Local data layout

This directory is a local workspace for the Sci-MMR pipeline. The paper corpus
and generated artifacts are intentionally excluded from Git and should not be
committed here.

Use the following layout when running the pipeline locally:

```text
data/
├── paper_inputs/
│   └── <discipline>/<article>/
│       ├── content_list*.json
│       ├── <source paper PDF>
│       └── <grounded figure/table media>
└── output/
    ├── graph/<batch>/<discipline>/<article>/
    ├── qa/<batch>/<discipline>/<article>/
    ├── run/<batch>/
    └── evaluation/<batch>/
```

The CLI discovers supported parsed-input files recursively. See
[`../scimmr/construction/PIPELINE.md`](../scimmr/construction/PIPELINE.md) for the complete input
and output contract.

When the dataset is ready for Hugging Face, use
`scimmr/construction/tools/export_hf_release.py` with the frozen 235-task
handoff snapshot. It writes a public question/source-metadata candidate and a
separate restricted candidate containing gold answers and graph annotations.
The default Hub split is `benchmark`; source-media licensing and any additional
splits are decided before upload. The exporter keeps stable sample/article IDs,
normalizes text for JSONL readers, and leaves the original snapshot unchanged.

The export contains benchmark records and annotations. Model responses, tool
calls, scores, experiment summaries, and construction-batch records stay in the
local workspace. Annotated `qa/` records use the format expected by inference
and evaluation.
