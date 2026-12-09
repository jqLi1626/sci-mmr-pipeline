# `scimmr.construction`

This package implements the Sci-MMR construction pipeline described in
[arXiv:2609.11243](https://arxiv.org/abs/2609.11243): scientific-paper
grounding, argument-graph construction, witness-conditioned question
generation, and graph-aligned visualization.

The package produces two primary artifacts:

- `argument_graph.json`: claims, evidence, visual sources, knowledge bases,
  and their support edges.
- `multihop_qa_output.json`: task-local visual references, a witness subgraph,
  the question, canonical trajectory, and standard answer.

## Construction stages

1. Parsed paper content and manually grounded figure/table regions provide the
   source material.
2. Graph extraction separates visual evidence, claims, and citation-grounded
   knowledge into an auditable directed acyclic argument graph.
3. QA construction samples a witness subgraph sufficient to derive a focal
   claim, then generates a blind multi-hop question and its canonical answer
   trajectory.
4. Deterministic checks, rubric scoring, constrained revision, and optional
   HTML review keep the question and evidence path aligned.

The implementation represents visual sources as `figure_ref` and `table_ref`
nodes, paper knowledge as `established_basis`, and reasoning units as
`evidence` and `claim` nodes. `proven_by` edges connect evidence to its visual
source; `supported_by` edges connect claims to evidence, claims, or knowledge.

## Commands

Inspect all available subcommands:

```bash
python -m scimmr.construction --help
```

Build graphs from parsed inputs:

```bash
python -m scimmr.construction extract \
  --input-dir data/paper_inputs/<discipline>
```

Build questions from a graph batch:

```bash
python -m scimmr.construction qa-build \
  --input-dir data/output/graph/<graph_batch>
```

Render an existing graph or QA artifact:

```bash
python -m scimmr.construction viz --input data/output/graph/<batch>/<discipline>/<article>/argument_graph.json
python -m scimmr.construction qa-viz --input data/output/qa/<batch>/<discipline>/<article>/multihop_qa_output.json
```

Prepare a local Hugging Face release candidate from the frozen 235-task
handoff snapshot:

```bash
python scimmr/construction/tools/export_hf_release.py \
  --input-zip <bench_v2_235_difficulty_property_handoff.zip> \
  --output-dir <local-release-dir> \
  --include-media
```

The exporter writes a public question/source-metadata candidate and a separate
gold/annotation candidate. It never rewrites the input snapshot; source-media
rights and the final dataset license must be reviewed before uploading.
The annotated candidate also provides a `qa/` directory that can be passed to
the inference command. Model outputs, scores, and construction-batch records
are excluded from the dataset export.

`extract`, `qa-build`, and visualization commands accept a single article or
an enclosing directory and discover supported artifacts recursively. Generated
files belong under `data/output/`, which is ignored by Git.

## Module map

- `core/graph/`: graph extraction, normalization, repair, and minimality checks.
- `core/qa/`: witness selection, question generation, validation, and answer
  trajectory construction.
- `core/viz/`: graph, QA, and trajectory review HTML.
- `prompts/`: discipline-specific graph and QA prompt contracts.
- `schemas/`: structured graph and QA schemas.
- `shared/`: content loading, LLM helpers, reference handling, and path logic.
- `manual_ref_review.py` and `manual_ref_bundle.py`: human visual grounding
  workflow used before graph extraction.

The QA mode is the paper's evidence-grounded multi-hop path.

The corresponding code responsibilities are documented in
[`CODE_LOGIC_OVERVIEW.md`](CODE_LOGIC_OVERVIEW.md),
[`PIPELINE.md`](PIPELINE.md), and the module-level `CODE_LOGIC.md` files.
