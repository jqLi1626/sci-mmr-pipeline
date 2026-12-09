# Sci-MMR

Code for the Sci-MMR benchmark, *Benchmarking Multi-Step Evidence-Grounded
Scientific Reasoning in Multimodal Agents* ([arXiv:2609.11243](https://arxiv.org/abs/2609.11243)).

<p align="center">
  <img src="assets/sci-mmr-overview.png" alt="Sci-MMR benchmark construction and graph-aligned evaluation overview" width="100%">
</p>

<p align="center"><em>Figure 2 from the paper: overview of Sci-MMR construction and evaluation.</em></p>

The repository implements the paper's reproducible pipeline:

```text
paper inputs → argument graph → witness subgraph → multi-hop QA
             → model runs → evidence-aware evaluation
```

The central representation separates local visual evidence from the claims it
supports. A QA item is generated from a witness subgraph that is sufficient to
derive its focal claim, so the required evidence path remains inspectable.

The paper release contains 235 multi-hop tasks across four scientific
disciplines and 35 domains, with about nine figure panels per task.

The public path follows the paper: graph construction, witness-based QA
generation, direct/agentic runs, and graph-aligned evaluation.

<p align="center">
  <img src="assets/sci-mmr-task-illustration.png" alt="Example Sci-MMR multi-step scientific reasoning task" width="58%">
</p>

<p align="center"><em>Figure 1 from the paper: a task requiring evidence acquisition across multiple panels.</em></p>

## Repository layout

| Path | Responsibility |
| --- | --- |
| `scimmr/construction/` | Argument-graph extraction, witness-conditioned QA generation, schemas, prompts, visualization, and checks. |
| `scimmr/inference/` | Direct and agentic model execution over generated QA. |
| `scimmr/evaluation/` | Rule-based and LLM-judge evaluation plus analysis utilities. |
| `data/` | Empty local input/output locations; the corpus is intentionally not stored in this repository. |
| `assets/` | The paper's Figure 1 and Figure 2, copied from the versioned arXiv HTML. |
| `scimmr/construction/*/tests/` | Unit and pipeline-contract tests. |

The detailed method and module notes are in [`scimmr/construction/README.md`](scimmr/construction/README.md)
and the stage-specific [`scimmr/construction/PIPELINE.md`](scimmr/construction/PIPELINE.md).

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_BASE_URL`, `OPENAI_API_KEY`, and the model names in `.env` before
running an LLM-backed stage. The code uses an OpenAI-compatible API, so a local
vLLM endpoint can also be configured there.

Export these values into the shell before running the commands below:

```bash
set -a
source .env
set +a
```

Check the available commands after installing dependencies:

```bash
python -m scimmr.construction --help
python -m scimmr.inference --help
python -m scimmr.evaluation --help
```

## Pipeline commands

Place parsed paper inputs under `data/paper_inputs/<discipline>/<article>/`.
The extractor discovers supported `content_list` files recursively; the source
PDF and manually grounded figure/table media should remain alongside the parsed
paper input.

Build an argument graph:

```bash
python -m scimmr.construction extract \
  --input-dir data/paper_inputs/computer
```

Build multi-hop QA from a graph batch:

```bash
python -m scimmr.construction qa-build \
  --input-dir data/output/graph/<graph_batch>
```

Run a model and evaluate its answers:

```bash
python -m scimmr.inference run \
  --input-dir data/output/qa/<qa_batch> \
  --direct-only \
  --model "$RUN_MODEL" \
  --base-url "$OPENAI_BASE_URL" \
  --api-key "$OPENAI_API_KEY"

python -m scimmr.evaluation evaluate \
  --input-dir data/output/run/<run_batch> \
  --judge-model "$JUDGE_MODEL" \
  --judge-base-url "$OPENAI_BASE_URL" \
  --judge-api-key "$OPENAI_API_KEY" \
  --judge-profile accuracy-coverage
```

Select the paper's input setting with these inference flags:

| Setting | Flags |
| --- | --- |
| Direct Visual Reasoning | `--direct-only` |
| Caption-only | `--direct-only --direct-input-mode caption` |
| Evidence-Hint Reasoning | `--direct-only --direct-evidence-mode hint` |
| Agentic Tool-Use | `--agent-only --agent-image-mode inline --agent-tool-profile crop-only` |

The default agent profile also provides web tools. Use the crop-only flags
above for the paper's Agentic Tool-Use setting.

All generated output stays under `data/output/` and is ignored by Git. See
[`scimmr/construction/PIPELINE.md`](scimmr/construction/PIPELINE.md) for batch layout, review
servers, and stage-specific options.

## Tests

Install the test dependencies and run the test suites:

```bash
pip install -r requirements-dev.txt
python -m pytest -q scimmr/construction/tests scimmr/inference/tests scimmr/evaluation/tests
```

## Dataset release

The [questions and reference metadata](https://huggingface.co/datasets/sleepyxiaoli/Sci-MMR)
are available on Hugging Face. The
[annotated dataset](https://huggingface.co/datasets/sleepyxiaoli/Sci-MMR-annotations)
contains reference images, gold answers, argument graphs, and evidence-region
annotations. Both datasets are publicly available for direct download.

After downloading the annotated repository, pass its `qa/` directory to
`python -m scimmr.inference run --input-dir <downloaded-repository>/qa`
and select one of the input settings above. The public questions repository
provides metadata without image pixels or gold labels.

The `data/` directory documents the local corpus layout. Corpus files and
generated outputs are ignored by Git. The
`scimmr/construction/tools/export_hf_release.py` utility exports the 235-task
paper benchmark with stable IDs, a single `benchmark` split, and separate
question and annotation layers.

## License

The pipeline code is released under the [MIT License](LICENSE).
The paper figures in `assets/` follow the attribution and licensing information
in [`assets/README.md`](assets/README.md). Dataset records and source-paper
images follow the [dataset license and attribution terms](DATA_LICENSE).
Original Sci-MMR dataset records and annotations use CC BY 4.0; third-party
materials retain their source licenses and permission notices.

## Citation

```bibtex
@misc{li2026scimmr,
  title         = {Sci-MMR: Benchmarking Multi-Step Evidence-Grounded Scientific Reasoning in Multimodal Agents},
  author        = {Jiaqiang Li and others},
  year          = {2026},
  eprint        = {2609.11243},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI}
}
```
