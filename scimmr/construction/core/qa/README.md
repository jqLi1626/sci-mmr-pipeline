# QA construction

This package turns an argument graph into evidence-grounded multi-hop tasks.
Each article can produce several candidate tasks; every candidate is stored in
its own directory with the question, canonical answer, witness subgraph, and
review HTML.

## Stages

1. **Planner** identifies directly observable evidence and the bridge between
   observations and the target claim.
2. **Question** writes a blind task from text contracts and task-local figure
   and table aliases. It does not receive the source pixels.
3. **Rubric** scores grounding, reasoning dependency, specificity, naturalness,
   and answer leakage.
4. **Rewrite** applies targeted revisions when the rubric or deterministic
   checks identify a problem.
5. **Standard answer** records the canonical evidence-to-claim trajectory and
   the final answer used by evaluation.

## Task contract

The question-facing payload contains only the information needed to write a
solvable task: selected aliases, neutral observation focuses, bridge questions,
and the final response requirements. Hidden claims, complete graph structure,
and canonical answers remain outside the question prompt.

Figure and table numbering restarts inside each task. The saved QA artifact
retains the full selected reference set and the original graph identifiers so
that evaluation and visualization can recover the evidence path.

## Validation

Deterministic checks validate schema, reference coverage, answer requirements,
and leakage constraints. The pipeline accepts a revised question only when it
improves or preserves the rubric score without introducing a hard-check
violation. If an LLM stage is unavailable, the structured fallback builders
produce a valid artifact for inspection.

## Main modules

- `pipeline.py`: candidate selection, stage orchestration, and artifact output.
- `generation.py`: planner, question, rubric, rewrite, and standard-answer
  model calls.
- `validation.py`: schemas, hard checks, and deterministic fallbacks.
- `subgraph.py` and `trajectory.py`: witness selection and canonical answer
  trajectories.
- `prompts/`: discipline-specific prompt contracts.
