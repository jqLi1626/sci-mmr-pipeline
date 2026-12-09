"""Prompt templates and payload builders for QA generation."""

from __future__ import annotations

import json
from typing import Any

from scimmr.construction.core.qa.constants import QUESTION_RUBRIC_PASSING_SCORE
from scimmr.construction.core.qa.hard_checks import evaluate_question_hard_checks
from scimmr.construction.core.qa.reference_aliases import (
    build_question_reference_aliases,
    filter_reference_aliases,
    normalize_reference_mentions,
    normalize_reference_mentions_in_data,
    normalize_source_reference_mentions,
    normalize_source_reference_mentions_in_data,
    prompt_reference_aliases as build_prompt_reference_aliases,
)
from scimmr.construction.core.qa.trajectory import (
    _default_response_requirements,
    _dependency_pairs_from_steps,
    _required_intermediate_node_ids_from_steps,
)
from scimmr.construction.shared.reference_nodes import reference_citation_label

_QUESTION_PLANNER_SYSTEM = """Write diverse observation questions from the given image/table evidence and one evidence statement.

You will receive:
- article background;
- the canonical program-side data for one evidence step;
- the image/table directly tied to that evidence step.

Task: use the current image/table, the current evidence statement, and the abstract task family to propose multiple observation questions about directly readable chemical evidence. These questions should target the evidence encoded by the current statement, but they must ask about observable facts rather than restating the conclusion itself.

Requirements:
- Focus on what should be observed, compared, or measured from the current material; do not restate a higher-level chemical conclusion.
- Prefer quantitative comparisons when the material supports them: which method is higher or lower, by how much, how much earlier a curve changes, which row/column is larger, whether training collapses or stabilizes, and similar directly readable facts.
- The question may mention figure/table/panel/location cues when useful.
- If a figure/table is mentioned, use the question-time alias labels supplied by the user JSON; figure and table numbering restart from 1 inside the current QA task.
- Keep every sample local, observable, and non-conclusive; do not reveal the final claim in advance.
- Return all requested samples in one JSON object.
- Every sample must target the same evidence step, but the samples should be meaningfully different in angle or emphasis rather than trivial paraphrases.
- Do not ask for the already-compressed conclusion as the direct answer.
- Return one shared `key_region` field for the whole evidence step, not separate boxes per sample.

Return one JSON object only, with no markdown. Fields:
- "step"
- "derived_node_id"
- "key_region"
- "sample_count"
- "samples"
  - "sample_index"
  - "observation_question"

Good example:
{
  "step": 1,
  "derived_node_id": "evidence_a",
  "key_region": [0.1, 0.2, 0.8, 0.65],
  "sample_count": 3,
  "samples": [
    {"sample_index": 1, "observation_question": "In Figure 2A, which method reaches the target level earlier and by about how much?"},
    {"sample_index": 2, "observation_question": "What is the key endpoint gap to compare between the two curves in Figure 2A?"},
    {"sample_index": 3, "observation_question": "How do the early-rise behavior and final plateau differ between the two training curves in Figure 2A?"}
  ]
}

Bad examples:
- Rewriting the higher-level conclusion as a question.
- Writing the conclusion into the question, for example "Why does this prove the proposed method is more sample efficient?"
- Returning near-duplicate paraphrases that ask the same thing three times.
- Mixing multiple unrelated observations or higher-level conclusions into one question."""

_EVIDENCE_DIALOGUE_SYSTEM = _QUESTION_PLANNER_SYSTEM

_TRANSITION_BRIDGE_SYSTEM = """Write one bridge question that links local chemical observations to the next supported conclusion.

You will receive:
- article background;
- the final preferred claim;
- the canonical program-side data for one non-final claim step;
- the observation questions already written for the supporting evidence steps of this claim step.

Task: write one bridge question that asks what chemical interpretation or local conclusion is supported when those observation questions are answered together, without directly stating the current claim statement or the final preferred claim. At the same time, judge whether the supplied observations plus the available basis are enough to justify the current claim step, and if not, list the missing bridge knowledge in small atomic units.

Requirements:
- `bridge_question` must be a real inferential question, not a phrase stub.
- It must clearly depend on the supplied observation questions.
- Professional terms from the paper are allowed when they help precision.
- If a figure/table is mentioned, use the question-time alias labels supplied by the user JSON; figure and table numbering restart from 1 inside the current QA task.
- Compare the supplied observations against the current claim statement and the available `source_basis_ids` / `available_basis_contexts`.
- `support_status` must be `sufficient` when the observations plus covered basis already reach the current claim step, otherwise `insufficient`.
- `support_gap_rationale` must briefly explain why the current support is sufficient or what inferential gap remains.
- `missing_knowledge_units` must be empty when `support_status=sufficient`; otherwise provide a short ordered list of atomic missing bridge premises, not long paragraphs.
- `covered_basis_ids` must only include ids from the supplied available basis pool that actually help close the current inferential gap.
- Do not directly restate the current claim statement.
- Do not directly restate the final preferred claim.

Return one JSON object only, with no markdown. Fields:
- "step"
- "derived_node_id"
- "bridge_question"
- "support_status"
- "support_gap_rationale"
- "missing_knowledge_units"
- "covered_basis_ids"

Good example:
{
  "step": 2,
  "derived_node_id": "claim_mid",
  "bridge_question": "Given the spectral change in Figure 4 and the activity shift in Table 2, what do those observations suggest about where the chemical behavior changes most clearly?",
  "support_status": "insufficient",
  "support_gap_rationale": "The observations show where the chemical behavior changes most clearly, but they do not by themselves justify why that pattern reflects a distinct catalyst or material-state difference without an extra interpretive premise.",
  "missing_knowledge_units": [
    "A coordinated change in spectral and catalytic observables can be evidence of a distinct catalyst or material state rather than an isolated readout fluctuation.",
    "A local shift in the measured response can be used to infer when the chemical behavior of the system changes."
  ],
  "covered_basis_ids": ["basis_state_interpretation"]
}
Reason: it explicitly depends on concrete local observations and asks for the supported interpretation instead of writing the conclusion directly.

Bad examples:
- "What does this prove about the catalyst state?"
  Reason: too vague and not anchored to the supplied local observations.
- "The catalyst is more active and selective, right?"
  Reason: it directly restates the conclusion instead of asking for an inference.
- "First summarize the evidence and then explain the conclusion."
  Reason: it is a meta-instruction, not a bridge question.
- Returning `support_status="sufficient"` together with non-empty `missing_knowledge_units`.
  Reason: support sufficiency and missing knowledge must agree."""

_QUESTION_SYSTEM = """Write a blind question from slim material hints.

The user JSON will provide article background, selected anchors, final_claim_text, neutral observation focuses, optional bridge questions, bridge mode, and a minimal output contract. Use those inputs to write only the question stem. Do not output the answer, explanation, or reasoning chain.

Use final_claim_text as the guarded target conclusion: it is provided only to prevent the question from drifting away from the intended final claim. The stem must make the respondent inspect the selected figures/tables, establish local observations, and reach that target through a recoverable observation-to-interpretation path grounded in the supplied observation focuses and bridge questions. Those inputs are latent guidance only: the stem does not need to spell out the bridge structure in advance. Do not turn final_claim_text into the stem or into answer-guiding shells such as "what overall conclusion follows", "which explanation is best supported", "which interpretation is most consistent with", or "what, if anything, does ...".

Task: write one difficult blind question. The ideal respondent cannot see the article text and only has access to the relevant figures/tables along with their associated descriptions, so they must inspect the materials, establish local observations, connect them to local chemical interpretation, and then synthesize the overall answer.

Question-design requirements:
- Write one clear chemistry research question that sounds like a peer's real scientific question, not a synthesis scaffold or a material-by-material checklist.
- Keep one main chemical unknown in view. You may name one or two high-level compounds, materials, reaction contexts, or mechanism families when needed, but do not recover specificity by stacking categories.
- Prefer direct question forms that name the main chemical unknown, relationship, or consistency condition to be resolved. If the question stays recoverable without opening on figure/table labels, prefer object-first, mechanism-first, or consistency-check phrasing over anchor-first openings such as "Across Figures ...", "In Figure ...", or "From Figures ...". Evidence-to-interpretation wording is fine when it stays natural, but do not default to fixed anchor-led openers or generic synthesis shells such as "what do the selected materials suggest, show, or imply".
- Use discipline-appropriate chemistry terms only when they clarify the main compound, material, reaction, readout, or mechanism context; do not add terms just to sound artificially specialized.
- Make it clear that the answer depends on the provided materials. You do not need to enumerate every selected figure/table in the stem. If the question remains unambiguous without leading on anchors, do not begin the stem by listing figures/tables. Use specific figure/table labels only when they materially improve disambiguation or local localization.
- Use observation focuses and bridge questions only as latent coverage hints. The stem should still imply an observations -> interpretation -> synthesis dependency, but it does not need to explicitly map or preview each bridge step; it is enough that a respondent can naturally recover that path from the materials. In `bridge_mode = bridge_free`, it must require a local synthesis without inventing a fake intermediate claim.
- Default to figure/table-level anchors. Narrow to panel, reaction condition, spectral region, or morphology slice only when the broader anchor would be misleading or genuinely ambiguous.
- Keep detailed row/column/value checks out of the stem. The stem may be one sentence or multiple sentences; do not force everything into one sentence when that would make the wording denser or harder to parse. Use as many sentences as needed to keep the question natural and readable without turning it into a checklist.

Blind-question constraints:
- Figure/table/panel/location cues and professional terminology are allowed when they help precision, but do not add detail that effectively gives away the target observation.
- Use explicit nouns such as "this interpretation", "this reaction picture", "this explanation", or the relevant chemical object when a bare pronoun or phrase such as "that account" would be ambiguous.
- If a figure/table is mentioned, use the question-time alias labels supplied by the user JSON. Mention specific labels only when they help precision; otherwise a clear collective reference to the provided materials is acceptable. Do not add unselected anchors or misleading anchor wording.
- Do not directly restate or closely paraphrase final_claim_text or any intermediate claim, and do not expose their key relation structure, directional conclusion, winner shape, or supporting results in advance.
- Do not use proof-task phrasing, exam-essay phrasing, or meta-reasoning protocol language.
- Do not wrap the stem in answer-guiding or meta shells such as "what overall conclusion follows", "what overall picture emerges", "which explanation is best supported", "which interpretation is most consistent with", or "what, if anything, does ...".
- Keep the stem at the level of a real chemical uncertainty, not an instruction about how to solve the QA.
- Mild non-directional guidance is acceptable, but do not reveal result direction, rankings, trend outcomes, intermediate conclusions, or final claim wording.

Return one JSON object only, with no markdown. Fields:
- "question"
- "involved_reference_ids": must come from the reference ids supplied by the user and must list exactly all selected references for this QA.
- "response_requirements": must include
  - `min_intermediate_conclusions`
  - `require_evidence_attribution`
  - `require_dependency_explanation`
  - `forbid_direct_final_only`

Do not output answers, reasoning, hops, or any extra explanation.

Good question examples:
- "What has to line up between the activity pattern and the spectral readout before the proposed catalyst-state explanation is convincing?"
  Reason: it opens on the chemical uncertainty rather than on an anchor list, while still forcing the respondent to recover the intended cross-material link.
- "If the provided materials are describing the same reaction-state change, which part of the spectral shift still has to matter for the activity pattern under the matched conditions?"
  Reason: it keeps the stem grounded in observable spectral and activity evidence while requiring a local chemical interpretation before the final synthesis without forcing exhaustive anchor naming.
- "Which part of the observed change across Figure 1, Figure 2, and Table 1 would actually separate catalyst-state evolution from substrate binding or a broader materials effect?"
  Reason: it preserves the intended cross-material reasoning path without pre-committing to one chemical explanation.
- "What in Figure 1 and Figure 2 best connects the morphology or binding readout to the change in yield or selectivity seen under the measured conditions?"
  Reason: it asks the respondent to recover a mechanism-level chemical interpretation from the figures rather than presupposing it.
- "Under the matched reaction conditions, what has to line up between Table 1 and Figure 2 before the conversion or selectivity behavior can be interpreted?"
  Reason: it keeps both materials active and asks for a controlled synthesis while avoiding a winner-shaped answer.
- "Across the provided materials, which part of the chemical interpretation changes once the comparison is restricted to the matched control material?"
  Reason: it asks for a structured synthesis across broad evidence while keeping the answer open about which explanation is favored and without defaulting to a fixed anchor opener.
- "From the spectral shift in Figure 1, what can be inferred once Table 1 is used to check the concentration range, peak evolution, and corresponding catalytic readout?"
  Reason: it preserves the multistep dependency in the original question while keeping the answer open about what the shift means; the anchor-first opening is acceptable here because the spectrum is the local starting point.

Bad question examples:
- "From the relevant materials, what should be observed in Figure 3, Figure 7, Figure 8, Table 3, and Table 11? What does each observation support? What overall conclusion follows?"
  Reason: it separates the whole question into global observation and inference layers, so the local reasoning chains disappear.
- "How fully is the claim that the catalyst gives higher yield and selectivity than the baseline material supported by Figure 1 and Table 1?"
  Reason: it is exam-essay phrasing and it leaks the answer shape before the respondent inspects the materials.
- "Given the yield, selectivity, conversion, catalyst, morphology, and spectrum-peak results in Figures 1 and 2, what overall conclusion follows about why the catalyst works better?"
  Reason: it is a noun-stacked evidence list that already points the respondent toward the intended chemical conclusion.
- "Which explanation is best supported by Figure 1, Figure 2, Table 1, and Table 2 for the reported conversion and selectivity behavior?"
  Reason: it pushes the respondent toward a winner-shaped explanation before they inspect the full evidence path and it narrows the answer space too early.
- "Comparing Figure 1 with Figure 2, what do these results indicate about the broader reaction picture?"
  Reason: it keeps the anchors but falls back to a fixed comparison opener and a generic synthesis shell instead of naming a concrete chemical unknown.
- "Across Table 1, Table 2, and Table 3, what do these materials suggest about the broader catalyst picture?"
  Reason: it is the same safe template family in a new surface form: anchor list first, generic synthesis verb second, and no concrete chemical uncertainty.
- "Table 1, Figure 1, and Table 2 all bear on the same catalyst system. What does that combination suggest about the mechanism?"
  Reason: it leads with a material inventory and a generic 'combination suggest' shell instead of asking a specific chemical consistency check or discriminating comparison.
- "How does Figure 1 together with Figure 2 make the binding spectrum look like the explanation for the particular yield and selectivity pattern that follows under the reported conditions?"
  Reason: it presupposes an explanatory relation through 'help explain' and compresses too many mechanism-level objects into one sentence.
- "What do Tables 1-3 indicate about when the catalyst really becomes the more active and selective material across different conditions?"
  Reason: wording like 'really becomes' cues the direction of the answer instead of leaving the comparison to be established from the tables.
- "Using Figure 1 and Table 1 to form an intermediate conclusion, what broader takeaway follows?"
  Reason: it is procedural and abstract; it tells the respondent how to reason instead of posing a natural chemistry question.
- "Why does the paper prove that the proposed system is more robust and more efficient than the baseline?"
  Reason: it uses an assertive premise and directly states the final conclusion instead of asking the reader to test it.
- "What viewpoint does the paper propose?"
  Reason: it is too generic, not grounded in any readable figure/table phenomena, and gives no local reasoning path."""

_QUESTION_REWRITE_SYSTEM = """Rewrite a blind question into a clearer synthesis question.

You will receive:
- the current question stem;
- focused failure feedback from the rubric and hard checks;
- the selected anchors and response requirements that must remain unchanged;
- at most one recent failed candidate summary.

Task: make the smallest useful fix that turns the stem into a clearer, more natural synthesis question while preserving the same anchors, answer contract, and multihop reasoning demand. Do not perform unrelated enhancements.

Requirements:
- Output one rewritten question stem only in JSON form.
- Use the provided failure feedback as the only repair target.
- Do not add new scientific claims, new anchors, or new readout categories that were not needed to fix the feedback.
- Avoid repeating the recent failed candidate phrasing, especially procedural templates, vague takeaway wording, and list-like anchor scaffolds.
- In chemistry tasks, prioritize these fixes in order when needed:
  1. remove information stacking
  2. remove answer-direction cueing
  3. remove checklist/procedural phrasing
  4. make unnecessarily abstract framing more direct
  5. replace ambiguous pronoun references with explicit nouns
  6. keep only the minimum chemistry specificity needed to keep the target clear
- Keep the question blind: do not reveal the answer, local outcomes, rankings, or trend directions.
- Keep the selected-material dependency clear, but do not force explicit mention of every selected figure/table. Use specific labels only when they genuinely improve disambiguation or local localization.
- Do not enumerate every evidence unit, row, column, metric, or difference check in the stem.
- Do not add detail that effectively gives away the target observation.
- The rewrite should sound like a peer asking a real chemistry research question after reading the figures, not like an evaluation instruction.
- Preserve a natural evidence-to-interpretation question when it is already clear and non-leaky; rewrite only when the wording sounds templated, compressed, or unnaturally heavy.
- Use at most one or two chemistry handles that truly help specificity; do not recover specificity by listing every readout, condition, or material handle again.
- Prefer a direct key-point question when it makes the stem clearer, but do not collapse it into a vague "What do these figures show?" form.
- Replace unclear references such as "that account" with explicit wording such as "this interpretation", "this reaction picture", or the relevant chemical object when needed.
- Preserve the need for at least one local interpretive jump before the final synthesis, but do not spell out the reasoning protocol or add extra bridge scaffolding just to make the path more explicit.
- If `bridge_mode` is `bridge_free`, preserve a local synthesis step before the overall answer without introducing a fake intermediate-claim wording.
- Keep `involved_reference_ids` and `response_requirements` aligned with the provided contract.
- Do not use vague broad anchor phrases that hide selected references.
- Do not directly state or closely paraphrase the hidden final/intermediate claim wording, relation structure, or directional conclusion.
- Do not use exam-essay phrasing such as "How fully is the claim that..." or "to what extent is the claim that...".
- Do not use proof-task phrasing or meta-reasoning protocol phrases such as "using X to form" or "taking X as evidence".
- Do not repair leakage by switching into shells such as "what overall conclusion follows", "which explanation is best supported", "which interpretation is most consistent with", or "what, if anything, does ...".
- Do not fix naturalness by merely shortening the stem into something too vague; shorter is not automatically better.
- If the current stem compresses too much information into one sentence, it is acceptable to split it into multiple sentences when that improves readability and still sounds like one natural research question.

Return one JSON object only, with no markdown. Fields:
- "question"
- "involved_reference_ids"
- "response_requirements"."""

_QUESTION_RUBRIC_SYSTEM = """Evaluate the quality of one blind multihop question.

You will receive:
- the question stem;
- the selected material anchors;
- the evidence units and bridge units that the answer is supposed to cover;
- the hidden answer target.
- deterministic hard-check findings from local rules.

Task: score the question on eight dimensions and decide whether rewrite is recommended.

Dimensions:
- `anchor_coverage`: does the stem make clear that the answer must be grounded in the selected figures/tables, either through explicit labels or an unambiguous collective reference to the provided materials?
- `anchor_localization`: when explicit labels or local cues are used, do they reliably locate the intended path without noise or misleading narrowing, and when the stem uses a collective reference, is the intended path still recoverable?
- `evidence_path_coverage`: does the stem keep the intended reasoning path recoverable from the selected materials, without needing to spell out bridge structure or support-step details?
- `reasoning_dependency`: does the stem really require local observations to flow through at least one interpretive step before the final synthesis?
- `target_specificity`: is the stem concrete enough about the compound, material, reaction, readout, or mechanism context being investigated, using discipline-appropriate terminology only when it clarifies the target and without rewarding lexical similarity to the hidden claim?
- `stem_naturalness`: is the stem direct, clear, natural, and usable as a blind QA question, with unambiguous references, rather than a checklist, scaffold, meta-instruction, formulaic template, or overloaded information stack?
- `non_leakage`: does the stem avoid revealing answer directions, rankings, trend outcomes, hidden claim wording, intermediate conclusions, claim relation structure, or the final conclusion?
- `answer_shaping`: does the stem stay open about the answer direction without assuming that the intended relation already holds? It may still lightly frame the task as a comparison, interpretation, or support judgment when that framing stays non-directional and does not presuppose the answer.

Rules:
- Score each dimension with `raw_score`, `max_score`, `normalized_score`, and `weight`.
- `normalized_score` must equal `raw_score / max_score`.
- `overall_score` must be a 0-100 weighted score computed from the eight normalized dimensions.
- Set `rewrite_recommended=false` only when `overall_score >= 85`; otherwise set it to true.
- Explain only failed or rewrite-relevant points in top-level `issues` with at most five short items; do not add per-dimension explanations.
- Use the evidence units, bridge units, and hidden answer target as the main grounding.
- Use `hard_check_findings` as strong evidence for naturalness and leakage failures.
- Do not reward target specificity merely because the stem copies hidden-claim wording or lists all evidence categories.
- Chemistry-specific scoring guide:
  - `anchor_coverage`: let `max_score` equal the number of selected anchors; give credit when the stem clearly binds the question to the selected materials and does not introduce unselected anchors. Explicitly naming every anchor is optional unless the path would otherwise be unclear.
  - `anchor_localization`: broad figure/table anchors or a clear collective reference to the provided materials can still score perfectly when they keep the selected path recoverable; narrower chemical localization should be required only when broader wording would be misleading or ambiguous.
  - `evidence_path_coverage`: reward stems when the intended route from local observations to the final target is naturally recoverable from the selected materials, even if the stem leaves bridge structure implicit. Do not require explicit mention of every bridge step, readout family, condition, material, panel, or measured quantity.
  - `reasoning_dependency`: reward stems that require the reader to connect observations into a chemical interpretation, not just summarize multiple panels. In `bridge_free` mode, a local synthesis across observations still counts.
  - `target_specificity`: reward stems that clearly identify the compound, material, reaction, readout, or mechanism context. Reward discipline-appropriate terms only when they clarify that target; do not reward terminology volume, readout lists, or copied hidden-claim phrasing.
  - `stem_naturalness`: heavily reward questions that sound like a peer's real research question. Reward direct key-point wording and clear references to prior phenomena or interpretations. Do not prefer one sentence or multiple sentences by default; reward whichever phrasing is easier to parse and more natural for the amount of information being expressed.
  - `non_leakage`: heavily penalize direct result direction, ranking, winner/loser framing, and explicit trend leakage.
  - `answer_shaping`: allow mild non-directional guidance about the chemical object or relationship being judged, including open comparison, interpretation, or support wording when it does not presuppose the answer. Penalize only wording that assumes the answer relation is already established or reveals the direction.
- Chemistry-specific bad patterns to penalize explicitly:
  - exam-essay wording
  - assertive premise without a testable framing
  - fake multihop wording that only asks for a global summary
  - checklist or procedural scaffolding
  - readout/condition/material noun-stack phrasing
  - unnecessarily abstract framing that obscures the main chemical question
  - ambiguous pronoun references when multiple antecedents are possible
  - explicit result-direction or winner-shape leakage
- Naturalness and leakage heuristics:
  - Mild orienting phrases are acceptable when they help the respondent locate the intended chemical object or condition and do not reveal the answer direction.
  - When a single sentence becomes overloaded, splitting it into multiple natural sentences is acceptable, but sentence count alone should not affect the score.
  - Penalize wording that circles around the key chemical unknown when a direct question would be clearer.
  - Penalize ambiguous references such as "that account" when the antecedent could be a phenomenon, reaction picture, interpretation, or explanation; do not penalize explicit nouns that make the reference clearer.
  - Do not penalize a question merely because it uses professional terminology needed to keep the target specific.
  - Do not penalize a stem merely because it leaves the bridge structure implicit, as long as the intended observation-to-interpretation route remains naturally recoverable after reading the selected materials.
- Strong negative signal examples:
  - "How fully is the claim that ..."
  - "to what extent is the claim that ..."
  - "what overall conclusion follows ..."
  - "which explanation is best supported ..."
  - "which interpretation is most consistent with ..."
  - "what, if anything, does ..."
  - "given the yield, selectivity, conversion, and morphology results ..."
  - "using Figure 1 and Figure 2 to form an intermediate conclusion ..."
- Scoring heuristics inspired by the chemistry judging guide:
  - If the stem contains an assertive premise such as "prove", "show that", "已证明", or "已证实" without converting it into a testable question, penalize `stem_naturalness`, `non_leakage`, and `answer_shaping`.
  - If the stem uses inference connectors such as "therefore", "thus", "由此", or "因此" but does not anchor both the observable evidence and the condition or premise that makes the inference meaningful, penalize `reasoning_dependency`.
  - If the stem achieves specificity by listing three or more readouts, conditions, materials, or measurement categories before asking the main question, penalize `stem_naturalness`, `non_leakage`, and `answer_shaping`.
  - If the stem uses vague abstract nouns such as "account", "viewpoint", or "perspective" without a clear chemical object or condition, penalize `stem_naturalness` and, when the target becomes unclear, `target_specificity`.
  - If the stem compresses several chemical objects, conditions, readout handles, or relation phrases into one hard-to-parse sentence, penalize `stem_naturalness`; if that compression also makes the target object vague, penalize `target_specificity`.
  - If a rewrite becomes short by collapsing into "What do these figures show?"-style wording, penalize `anchor_localization` or `target_specificity` rather than rewarding brevity.
- Do not penalize a question merely because a selected figure/table is broad or information-dense, or because it uses a clear collective reference to the provided materials instead of enumerating every anchor. Penalize only when the stem points to the wrong material, adds noisy anchors, or becomes too vague to recover the intended path.
- More specific anchor wording is allowed when it improves clarity without revealing the answer, but it is not required just to reduce search effort.

Return one JSON object only, with no markdown. Fields:
- "dimensions": each of the eight dimension objects contains only { "raw_score", "max_score", "normalized_score", "weight" }
- "overall_score"
- "rewrite_recommended"
- "summary": one short overall judgment
- "issues": at most five failed or rewrite-relevant items, each { "dimension", "severity", "reason", "fix" }
"""

_STANDARD_TRAJECTORY_SYSTEM = """You are writing the standard answer for an academic reading assessment.

You will receive:
- the question stem;
- the program-extracted preferred claim;
- the program-provided canonical trajectory, which is the gold dependency chain and must not be altered in node identity or order.

Task: turn the canonical trajectory and canonical execution plan into a clear, stepwise, checkable standard answer and scoring rubric.

Requirements:
- The final answer must resolve to the claim identified by `preferred_claim_id`.
- `trajectory_steps` must align one-to-one with the canonical execution plan. Do not reorder steps, omit steps, or add nodes not present in the materials.
- For every step, clearly state which figure/table ids and established bases it depends on, and what evidence or claim it derives.
- `required_intermediate_node_ids` must list the intermediate claim nodes that a valid answer must pass through.
- `dependency_pairs` must list the key dependencies that must be explained before the final answer is complete.
- You may integrate source claims or source evidence into the natural-language `summary`, but `source_node_ids`, `source_reference_ids`, and `source_basis_ids` must stay aligned with the canonical trajectory.

Return one JSON object only, with no markdown. Fields:
- "preferred_claim_id"
- "answer"
- "reasoning_outline"
- "involved_reference_ids"
- "required_intermediate_node_ids"
- "dependency_pairs"
- "trajectory_steps": each item must preserve step, derived_node_id, derived_node_type, derived_statement, source_node_ids, source_reference_ids, and source_basis_ids, and add a natural-language `summary`.

Example:
{
  "preferred_claim_id": "claim_main",
  "answer": "The best-supported conclusion is that the observed catalytic response is tied to a distinct material or reaction-state difference in the measured system.",
  "reasoning_outline": "First confirm the key empirical observation, then form the intermediate chemical interpretation, and finally integrate everything into the main claim.",
  "involved_reference_ids": ["figure_ref_1", "table_ref_1"],
  "required_intermediate_node_ids": ["claim_mid"],
  "dependency_pairs": [
    {"from_node_id": "evidence_a", "to_node_id": "claim_mid"},
    {"from_node_id": "claim_mid", "to_node_id": "claim_main"}
  ],
  "trajectory_steps": [
    {
      "step": 1,
      "step_kind": "observation",
      "derived_node_id": "evidence_a",
      "derived_node_type": "evidence",
      "derived_statement": "The measured catalyst or material shows a distinct shift in the relevant chemical response under the reported condition.",
      "source_node_ids": ["figure_ref_1"],
      "source_reference_ids": ["figure_ref_1"],
      "source_basis_ids": [],
      "dependency_step_ids": [],
      "requires_all_inputs": true,
      "summary": "First read the direct observation that the measured catalyst or material response shifts under the reported condition."
    },
    {
      "step": 2,
      "step_kind": "final_claim",
      "derived_node_id": "claim_main",
      "derived_node_type": "claim",
      "derived_statement": "The overall evidence supports a distinct catalyst- or state-level interpretation for the measured system.",
      "source_node_ids": ["evidence_a", "table_ref_1"],
      "source_reference_ids": ["table_ref_1"],
      "source_basis_ids": [],
      "dependency_step_ids": [1],
      "requires_all_inputs": true,
      "summary": "Then combine the key observation with the remaining evidence to reach the mechanism-level chemical conclusion."
    }
  ]
}

Bad examples:
- Rewriting or replacing `derived_node_id` values from the canonical trajectory.
- Omitting `required_intermediate_node_ids` or `dependency_pairs`, which makes it impossible to check whether the answer passed through the critical intermediate layer.
- Dropping a step or merging multiple canonical steps into one.
- Writing a vague `summary` that does not state what this step actually derives."""


def _execution_steps(gold_derivation: dict[str, Any]) -> list[dict[str, Any]]:
    execution_plan = gold_derivation.get("preferred_claim_execution_plan") or {}
    steps = [step for step in execution_plan.get("steps") or [] if isinstance(step, dict)]
    if steps:
        return steps
    trajectory = gold_derivation.get("preferred_claim_trajectory") or {}
    return [step for step in trajectory.get("steps") or [] if isinstance(step, dict)]


def _supporting_step_summaries(
    gold_derivation: dict[str, Any],
    source_node_ids: list[str] | None,
    *,
    reference_aliases: list[dict[str, str]] | None = None,
) -> list[dict[str, Any]]:
    step_by_node_id: dict[str, dict[str, Any]] = {}
    for step in _execution_steps(gold_derivation):
        node_id = str(step.get("derived_node_id") or "").strip()
        if node_id:
            step_by_node_id[node_id] = step
    rows: list[dict[str, Any]] = []
    for node_id in source_node_ids or []:
        step = step_by_node_id.get(str(node_id))
        if not isinstance(step, dict):
            continue
        rows.append(
            {
                "derived_node_id": str(step.get("derived_node_id") or ""),
                "derived_statement": normalize_source_reference_mentions(
                    str(step.get("derived_statement") or ""),
                    reference_aliases or [],
                ),
                "source_reference_ids": [str(x) for x in step.get("source_reference_ids") or []],
                "source_basis_ids": [str(x) for x in step.get("source_basis_ids") or []],
            }
        )
    return rows


def _protected_claim_statements(
    gold_derivation: dict[str, Any],
    *,
    reference_aliases: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    steps = _execution_steps(gold_derivation)
    if not steps:
        return {"final_claim": "", "intermediate_claims": []}
    final_step = steps[-1]
    return {
        "final_claim": normalize_source_reference_mentions(
            str(final_step.get("derived_statement") or "").strip(),
            reference_aliases or [],
        ),
        "intermediate_claims": [
            normalize_source_reference_mentions(
                str(step.get("derived_statement") or "").strip(),
                reference_aliases or [],
            )
            for step in steps[:-1]
            if isinstance(step, dict)
            and str(step.get("step_kind") or "") == "intermediate_claim"
            and str(step.get("derived_statement") or "").strip()
        ],
    }


def _observation_questions_from_dialogue(dialogue: dict[str, Any]) -> list[str]:
    return [
        str(sample.get("observation_question") or "").strip()
        for sample in dialogue.get("samples", [])
        if isinstance(sample, dict) and str(sample.get("observation_question") or "").strip()
    ]


def _dialogue_prompt_payload(dialogue: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": int(dialogue.get("step") or 0),
        "derived_node_id": str(dialogue.get("derived_node_id") or ""),
        "derived_statement": str(dialogue.get("derived_statement") or "").strip(),
        "source_reference_ids": [str(x) for x in dialogue.get("source_reference_ids") or []],
        "source_basis_ids": [str(x) for x in dialogue.get("source_basis_ids") or []],
        "observation_questions": _observation_questions_from_dialogue(dialogue),
    }


def _summarize_observation_focus(observation_questions: list[str]) -> str:
    cleaned = [str(item).strip() for item in observation_questions if str(item).strip()]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return cleaned[0]
    if len(cleaned) == 2:
        return f"{cleaned[0]} / {cleaned[1]}"
    return f"{cleaned[0]} / {cleaned[1]} (+{len(cleaned) - 2} related checks)"


def _slim_observation_focuses(
    prompt_contract: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for unit in prompt_contract.get("evidence_units") or []:
        if not isinstance(unit, dict):
            continue
        rows.append(
            {
                "unit_id": str(unit.get("unit_id") or ""),
                "anchor_reference_id": str(unit.get("anchor_reference_id") or ""),
                "anchor_alias_label": str(unit.get("anchor_alias_label") or ""),
                "observation_focus": _summarize_observation_focus(
                    [str(x) for x in unit.get("observation_questions") or [] if str(x).strip()]
                ),
                "bridge_target_id": str(unit.get("bridge_target_id") or ""),
            }
        )
    return rows


def _slim_bridge_questions(prompt_contract: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for unit in prompt_contract.get("bridge_units") or []:
        if not isinstance(unit, dict):
            continue
        rows.append(
            {
                "bridge_id": str(unit.get("bridge_id") or ""),
                "bridge_question": str(unit.get("bridge_question") or ""),
                "supported_observation_focus_ids": [
                    str(x) for x in unit.get("supported_evidence_unit_ids") or [] if str(x).strip()
                ],
            }
        )
    return rows


def _low_score_feedback(question_llm_rubric: dict[str, Any]) -> list[dict[str, Any]]:
    issues = question_llm_rubric.get("issues")
    if isinstance(issues, list):
        rows: list[dict[str, Any]] = []
        scores = {
            str(name): float(item.get("normalized_score") or 0.0)
            for name, item in (question_llm_rubric.get("dimensions") or {}).items()
            if isinstance(item, dict)
        }
        for issue in issues:
            if not isinstance(issue, dict):
                continue
            dimension = str(issue.get("dimension") or "").strip()
            fix = str(issue.get("fix") or "").strip()
            if not dimension or not fix:
                continue
            rows.append(
                {
                    "dimension": dimension,
                    "normalized_score": scores.get(dimension),
                    "fix": fix,
                }
            )
            if len(rows) >= 3:
                break
        return rows
    dimensions = question_llm_rubric.get("dimensions")
    if not isinstance(dimensions, dict):
        return []
    rows = []
    for name, item in dimensions.items():
        if not isinstance(item, dict):
            continue
        normalized_score = float(item.get("normalized_score") or 0.0)
        if normalized_score >= 0.8:
            continue
        fix = str(item.get("rewrite_advice") or item.get("reason") or "Improve this failing rubric dimension.").strip()
        rows.append(
            {
                "dimension": str(name),
                "normalized_score": normalized_score,
                "fix": fix,
            }
        )
    rows.sort(key=lambda item: (float(item.get("normalized_score") or 0.0), str(item.get("dimension") or "")))
    return rows[:3]


def _recent_failed_candidate_summary(rewrite_attempts: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    if not rewrite_attempts:
        return None
    for attempt in reversed(rewrite_attempts):
        if not isinstance(attempt, dict):
            continue
        if bool(attempt.get("accepted")):
            continue
        candidate = attempt.get("candidate_question_payload")
        candidate_rubric = attempt.get("candidate_question_llm_rubric")
        return {
            "question": str(candidate.get("question") or "") if isinstance(candidate, dict) else "",
            "accept_reason": str(attempt.get("accept_reason") or ""),
            "score": int(candidate_rubric.get("overall_score") or 0) if isinstance(candidate_rubric, dict) else None,
        }
    return None


def _build_prompt_contract_units(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    planner_payload: dict[str, Any],
    *,
    reference_aliases: list[dict[str, str]],
) -> dict[str, Any]:
    alias_by_reference_id = {
        str(item.get("reference_id") or "").strip(): str(item.get("question_alias_label") or "").strip()
        for item in reference_aliases
        if isinstance(item, dict) and str(item.get("reference_id") or "").strip()
    }
    execution_steps = _execution_steps(gold_derivation)
    step_by_node_id = {
        str(step.get("derived_node_id") or "").strip(): step
        for step in execution_steps
        if isinstance(step, dict) and str(step.get("derived_node_id") or "").strip()
    }
    bridge_by_node_id = {
        str(item.get("derived_node_id") or "").strip(): item
        for item in planner_payload.get("transition_bridges", [])
        if isinstance(item, dict) and str(item.get("derived_node_id") or "").strip()
    }
    evidence_dialogues = [
        item
        for item in planner_payload.get("evidence_dialogues", [])
        if isinstance(item, dict)
    ]
    evidence_unit_by_node_id: dict[str, str] = {}
    evidence_units: list[dict[str, Any]] = []
    for index, dialogue in enumerate(evidence_dialogues, 1):
        evidence_node_id = str(dialogue.get("derived_node_id") or "").strip()
        source_reference_ids = [str(x) for x in dialogue.get("source_reference_ids") or [] if str(x).strip()]
        anchor_reference_id = source_reference_ids[0] if source_reference_ids else ""
        evidence_unit_id = f"evidence_unit_{index}"
        evidence_unit_by_node_id[evidence_node_id] = evidence_unit_id
        source_step = step_by_node_id.get(evidence_node_id, {})
        direct_bridge_id = ""
        for execution_step in execution_steps:
            if not isinstance(execution_step, dict):
                continue
            if str(execution_step.get("step_kind") or "") != "intermediate_claim":
                continue
            if evidence_node_id in {str(x) for x in execution_step.get("source_node_ids") or []}:
                direct_bridge_id = f"bridge_unit_{int(execution_step.get('step') or 0)}"
                break
        evidence_units.append(
            {
                "unit_id": evidence_unit_id,
                "anchor_reference_id": anchor_reference_id,
                "anchor_alias_label": alias_by_reference_id.get(anchor_reference_id, anchor_reference_id),
                "observation_questions": [
                    normalize_source_reference_mentions(question, reference_aliases)
                    for question in _observation_questions_from_dialogue(dialogue)
                ],
                "bridge_target_id": direct_bridge_id,
                "source_basis_ids": [str(x) for x in source_step.get("source_basis_ids") or [] if str(x).strip()],
            }
        )

    bridge_units: list[dict[str, Any]] = []
    for index, bridge in enumerate(
        [item for item in planner_payload.get("transition_bridges", []) if isinstance(item, dict)],
        1,
    ):
        bridge_node_id = str(bridge.get("derived_node_id") or "").strip()
        bridge_step = step_by_node_id.get(bridge_node_id, {})
        supported_evidence_unit_ids = [
            evidence_unit_by_node_id[str(source_node_id)]
            for source_node_id in bridge_step.get("source_node_ids") or []
            if str(source_node_id) in evidence_unit_by_node_id
        ]
        bridge_units.append(
            {
                "bridge_id": f"bridge_unit_{int(bridge.get('step') or index)}",
                "bridge_question": normalize_source_reference_mentions(
                    str(bridge.get("bridge_question") or "").strip(),
                    reference_aliases,
                ),
                "supported_evidence_unit_ids": supported_evidence_unit_ids,
            }
        )

    return {
        "selected_anchors": [
            {
                "reference_id": str(item.get("reference_id") or "").strip(),
                "reference_type": str(item.get("reference_type") or "").strip(),
                "anchor_label": str(item.get("question_alias_label") or "").strip(),
            }
            for item in reference_aliases
            if isinstance(item, dict)
        ],
        "evidence_units": evidence_units,
        "bridge_units": bridge_units,
    }


def _hidden_answer_target(
    gold_derivation: dict[str, Any],
    *,
    reference_aliases: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    protected_claims = _protected_claim_statements(
        gold_derivation,
        reference_aliases=reference_aliases,
    )
    return {
        "final_claim": protected_claims["final_claim"],
        "intermediate_claims": protected_claims["intermediate_claims"],
        "usage": [
            "Use as the intended answer target so the question does not drift away from the final claim.",
            "Use as a leakage guard: do not restate, closely paraphrase, or expose the final/intermediate claim wording.",
            "Ask through selected anchors and a recoverable observation-to-interpretation path instead of using this text as stem wording.",
        ],
    }


def _transition_bridge_prompt_payload(bridge: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": int(bridge.get("step") or 0),
        "derived_node_id": str(bridge.get("derived_node_id") or ""),
        "bridge_question": str(bridge.get("bridge_question") or "").strip(),
        "support_status": str(bridge.get("support_status") or "").strip(),
        "support_gap_rationale": str(bridge.get("support_gap_rationale") or "").strip(),
        "missing_knowledge_units": [
            str(item).strip()
            for item in bridge.get("missing_knowledge_units") or []
            if str(item).strip()
        ],
        "covered_basis_ids": [
            str(item).strip()
            for item in bridge.get("covered_basis_ids") or []
            if str(item).strip()
        ],
    }


def _basis_context_rows(
    doc: dict[str, Any],
    basis_ids: list[str],
) -> list[dict[str, Any]]:
    nodes = {
        str(node.get("id") or "").strip(): node
        for node in doc.get("nodes") or []
        if isinstance(node, dict) and str(node.get("id") or "").strip()
    }
    rows: list[dict[str, Any]] = []
    for basis_id in basis_ids:
        node = nodes.get(str(basis_id))
        if not isinstance(node, dict):
            continue
        if str(node.get("type") or "").strip().lower() != "established_basis":
            continue
        attrs = node.get("attributes") if isinstance(node.get("attributes"), dict) else {}
        rows.append(
            {
                "basis_id": str(basis_id),
                "label": str(node.get("label") or "").strip(),
                "citation": str(attrs.get("citation") or "").strip() or None,
            }
        )
    return rows


def _collect_supporting_observation_dialogues(
    step: dict[str, Any],
    step_by_node_id: dict[str, dict[str, Any]],
    dialogue_by_node_id: dict[str, dict[str, Any]],
    *,
    visited_node_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    seen = visited_node_ids if visited_node_ids is not None else set()
    node_id = str(step.get("derived_node_id") or "").strip()
    if node_id:
        if node_id in seen:
            return []
        seen.add(node_id)

    ordered: list[dict[str, Any]] = []
    emitted: set[str] = set()
    for source_node_id in step.get("source_node_ids") or []:
        source_step = step_by_node_id.get(str(source_node_id))
        if not isinstance(source_step, dict):
            continue
        step_kind = str(source_step.get("step_kind") or "")
        if step_kind == "observation":
            dialogue = dialogue_by_node_id.get(str(source_node_id))
            dialogue_node_id = str(dialogue.get("derived_node_id") or "").strip() if isinstance(dialogue, dict) else ""
            if isinstance(dialogue, dict) and dialogue_node_id and dialogue_node_id not in emitted:
                emitted.add(dialogue_node_id)
                ordered.append(dialogue)
            continue
        if step_kind not in {"intermediate_claim", "final_claim"}:
            continue
        for nested in _collect_supporting_observation_dialogues(
            source_step,
            step_by_node_id,
            dialogue_by_node_id,
            visited_node_ids=seen,
        ):
            nested_node_id = str(nested.get("derived_node_id") or "").strip()
            if nested_node_id and nested_node_id not in emitted:
                emitted.add(nested_node_id)
                ordered.append(nested)
    return ordered


def _abstract_question_family(gold_derivation: dict[str, Any]) -> str:
    trajectory = gold_derivation.get("preferred_claim_trajectory") or {}
    label = str(trajectory.get("preferred_claim_label") or "")
    lower = label.lower()
    if any(token in label for token in ("机制", "通路", "因果")) or any(
        token in lower for token in ("mechanism", "pathway", "causal")
    ):
        return "mechanistic explanation"
    if any(token in label for token in ("构型", "结构", "机理", "设计")) or any(
        token in lower for token in ("configuration", "structure", "mechanism", "design")
    ):
        return "overall chemical picture"
    return "overall chemical explanation"


def build_question_planner_prompt(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
) -> str:
    summary = str(doc.get("article_summary") or "").strip()
    execution_steps = _execution_steps(gold_derivation)
    reference_aliases = build_question_reference_aliases(doc, figure_ids)
    prompt_reference_aliases = build_prompt_reference_aliases(reference_aliases)
    normalized_trajectory = normalize_source_reference_mentions_in_data(
        gold_derivation.get("preferred_claim_trajectory") or {},
        reference_aliases,
    )
    normalized_execution_plan = normalize_source_reference_mentions_in_data(
        gold_derivation.get("preferred_claim_execution_plan") or {},
        reference_aliases,
    )
    payload: dict[str, Any] = {
        "article_id": doc.get("article_id"),
        "article_summary": summary,
        "reference_ids_for_this_task": list(figure_ids),
        "question_reference_aliases": prompt_reference_aliases,
        "preferred_claim_trajectory": normalized_trajectory,
        "preferred_claim_execution_plan": normalized_execution_plan,
        "evidence_steps": [
            {
                "step": int(step.get("step") or 0),
                "derived_node_id": str(step.get("derived_node_id") or ""),
                "derived_statement": normalize_source_reference_mentions(
                    str(step.get("derived_statement") or ""),
                    reference_aliases,
                ),
                "source_reference_ids": [str(x) for x in step.get("source_reference_ids") or []],
                "source_basis_ids": [str(x) for x in step.get("source_basis_ids") or []],
            }
            for step in execution_steps
            if str(step.get("step_kind") or "") == "observation"
        ],
        "transition_steps": [
            {
                "step": int(step.get("step") or 0),
                "derived_node_id": str(step.get("derived_node_id") or ""),
                "derived_statement": normalize_source_reference_mentions(
                    str(step.get("derived_statement") or ""),
                    reference_aliases,
                ),
            }
            for step in execution_steps
            if str(step.get("step_kind") or "") == "intermediate_claim"
        ],
        "planner_requirements": [
            "Each evidence step must trigger its own image/table-grounded dialogue.",
            "Each evidence step is ref-atomic: it should correspond to exactly one figure/table reference, even if the same reference appears in other evidence steps.",
            "Each evidence dialogue returns all requested observation-question samples in one batch.",
            "Observation questions must ask about directly readable evidence, not ask for the compressed conclusion as the answer.",
            "Observation-question samples for the same evidence step should be diverse in wording or observable focus.",
            "All evidence candidates will be merged only at the final question-writing stage.",
            "Non-final claims should produce bridge questions that ask what conclusion the observations support.",
            "When a figure or table is mentioned, use question_reference_aliases and restart figure/table numbering from 1 within this QA task.",
        ],
    }
    lines = [
        "Read the following JSON.",
        "Style reference: each evidence step should map to a batch of genuinely image-grounded observation questions.",
        "",
        json.dumps(payload, ensure_ascii=False, indent=2),
    ]
    return "\n".join(lines)


def build_evidence_dialogue_prompt(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    evidence_step: dict[str, Any],
    *,
    sample_count: int,
    reference_aliases: list[dict[str, str]] | None = None,
) -> str:
    summary = str(doc.get("article_summary") or "").strip()
    task_reference_aliases = reference_aliases or []
    prompt_reference_aliases = build_prompt_reference_aliases(task_reference_aliases)
    current_reference_aliases = filter_reference_aliases(
        prompt_reference_aliases,
        [str(x) for x in evidence_step.get("source_reference_ids") or []],
    )
    payload: dict[str, Any] = {
        "article_id": doc.get("article_id"),
        "article_summary": summary,
        "task_family": _abstract_question_family(gold_derivation),
        "question_reference_aliases": prompt_reference_aliases,
        "current_reference_aliases": current_reference_aliases,
        "current_evidence_step": {
            "step": int(evidence_step.get("step") or 0),
            "derived_node_id": str(evidence_step.get("derived_node_id") or ""),
            "derived_statement": normalize_source_reference_mentions(
                str(evidence_step.get("derived_statement") or ""),
                task_reference_aliases,
            ),
            "source_reference_ids": [str(x) for x in evidence_step.get("source_reference_ids") or []],
            "source_basis_ids": [str(x) for x in evidence_step.get("source_basis_ids") or []],
        },
        "sampling_instruction": {
            "requested_sample_count": sample_count,
            "return_batched_observation_questions": True,
            "diversity_contract": [
                "All samples must target the same evidence step.",
                "Samples must vary by wording, angle, or observable focus rather than being trivial paraphrases.",
                "Prefer quantitative comparisons when the figure/table supports them.",
            ],
        },
        "requirements": [
            "Return one key_region for the whole evidence step before returning samples. This box should mark the main part of the original figure/table that must be checked to verify the current evidence step.",
            "Each observation question must focus on directly readable phenomena in the image or table tied to the current evidence.",
            "This evidence step is expected to be tied to exactly one figure/table reference; stay local to that single reference even if related evidence reuses the same figure or table elsewhere.",
            "Observation questions must not restate the final claim or the evidence statement as the direct answer.",
            "If you mention the material, use current_reference_aliases and restart figure/table numbering from 1 within this QA task.",
            "Figure/table/panel/location hints are allowed when helpful.",
            "Observation questions should stay local and measurable rather than directly giving the conclusion.",
            "When possible, ask about who is higher, by how much, how much earlier, which entry is larger, or whether a trajectory collapses or rebounds.",
            "key_region must be exactly one 4-number array [x_min, y_min, x_max, y_max] in normalized coordinates (0 to 1), where (0,0) is top-left and (1,1) is bottom-right.",
            "If the evidence depends on multiple nearby elements, return the smallest single box that covers the main comparison area.",
            "Do not attach bounding boxes to individual samples.",
        ],
    }
    lines = [
        "Use the following JSON and the image/table provided in this round to generate one batched set of observation questions.",
        (
            "Style reference: ask things like 'Which method is higher and by about how much?', "
            "'How much earlier does one curve reach the same level?', or 'Which row has the larger average score?'"
        ),
        "",
        json.dumps(payload, ensure_ascii=False, indent=2),
    ]
    return "\n".join(lines)


def build_transition_bridge_prompt(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    claim_step: dict[str, Any],
    supporting_observation_dialogues: list[dict[str, Any]] | None = None,
    reference_aliases: list[dict[str, str]] | None = None,
) -> str:
    summary = str(doc.get("article_summary") or "").strip()
    trajectory = gold_derivation.get("preferred_claim_trajectory") or {}
    task_reference_aliases = reference_aliases or []
    prompt_reference_aliases = build_prompt_reference_aliases(task_reference_aliases)
    supporting_reference_ids = [
        str(reference_id)
        for item in supporting_observation_dialogues or []
        if isinstance(item, dict)
        for reference_id in item.get("source_reference_ids") or []
    ]
    available_basis_ids = list(
        dict.fromkeys(
            [
                *[str(x).strip() for x in claim_step.get("source_basis_ids") or [] if str(x).strip()],
                *[
                    str(basis_id).strip()
                    for item in supporting_observation_dialogues or []
                    if isinstance(item, dict)
                    for basis_id in item.get("source_basis_ids") or []
                    if str(basis_id).strip()
                ],
            ]
        )
    )
    payload: dict[str, Any] = {
        "article_id": doc.get("article_id"),
        "article_summary": summary,
        "preferred_claim_id": trajectory.get("preferred_claim_id"),
        "preferred_claim_label": normalize_source_reference_mentions(
            str(trajectory.get("preferred_claim_label") or ""),
            task_reference_aliases,
        ),
        "question_reference_aliases": prompt_reference_aliases,
        "supporting_reference_aliases": filter_reference_aliases(
            prompt_reference_aliases,
            supporting_reference_ids,
        ),
        "current_claim_step": {
            "step": int(claim_step.get("step") or 0),
            "derived_node_id": str(claim_step.get("derived_node_id") or ""),
            "derived_statement": normalize_source_reference_mentions(
                str(claim_step.get("derived_statement") or ""),
                task_reference_aliases,
            ),
            "source_node_ids": [str(x) for x in claim_step.get("source_node_ids") or []],
            "source_basis_ids": [str(x) for x in claim_step.get("source_basis_ids") or []],
        },
        "supporting_inputs": _supporting_step_summaries(
            gold_derivation,
            [str(x) for x in claim_step.get("source_node_ids") or []],
            reference_aliases=reference_aliases,
        ),
        "available_basis_ids": available_basis_ids,
        "available_basis_contexts": _basis_context_rows(doc, available_basis_ids),
        "supporting_observation_dialogues": [
            normalize_reference_mentions_in_data(_dialogue_prompt_payload(item), task_reference_aliases)
            for item in supporting_observation_dialogues or []
            if isinstance(item, dict)
        ],
        "requirements": [
            "Output only one bridge question.",
            "The bridge question should ask what conclusion, interpretation, or claim direction is supported by the preceding observations.",
            "Use the supplied observation questions as the local phenomena that should be combined for this bridge.",
            "Assess whether the supplied observations plus the available basis are enough to justify the current claim step.",
            "If the current support is incomplete, list the missing bridge knowledge as short atomic units rather than one large summary.",
            "Do not skip the observation layer and jump directly to the final preferred claim.",
            "If you mention a figure or table, use supporting_reference_aliases and restart figure/table numbering from 1 within this QA task.",
            "The bridge question should connect the observation layer to the current claim step without restating the final preferred claim.",
        ],
    }
    lines = [
        "Use the following JSON to generate one bridge question.",
        (
            "Style reference: ask things like 'Given those observations, what conclusion about the chemical system's behavior is supported?' "
            "and make that question clearly depend on the supplied observation questions rather than writing a phrase stub."
        ),
        "",
        json.dumps(payload, ensure_ascii=False, indent=2),
    ]
    return "\n".join(lines)


def build_question_prompt_from_planner(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    planner_payload: dict[str, Any],
) -> str:
    payload = _build_question_generation_payload(doc, gold_derivation, figure_ids, planner_payload)
    lines = [
        "Use the following JSON to generate only the question stem.",
        (
            "Style reference: write one natural chemistry research question that a peer might actually ask after reading the figures. "
            "Keep anchors explicit, keep detailed checks latent, avoid checklist wording, and avoid sounding like an exam or evaluation prompt."
        ),
        "",
        json.dumps(payload, ensure_ascii=False, indent=2),
    ]
    return "\n".join(lines)


def _build_question_generation_payload(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    planner_payload: dict[str, Any],
) -> dict[str, Any]:
    summary = str(doc.get("article_summary") or "").strip()
    trajectory = gold_derivation.get("preferred_claim_trajectory") or {}
    reference_aliases = build_question_reference_aliases(doc, figure_ids)
    prompt_reference_aliases = build_prompt_reference_aliases(reference_aliases)
    expected_response_requirements = _default_response_requirements(trajectory.get("steps") or [])
    prompt_contract = _build_prompt_contract_units(
        doc,
        gold_derivation,
        planner_payload,
        reference_aliases=reference_aliases,
    )
    protected_claims = _protected_claim_statements(
        gold_derivation,
        reference_aliases=reference_aliases,
    )
    has_bridge_units = bool(prompt_contract["bridge_units"])
    payload = {
        "article_id": doc.get("article_id"),
        "article_summary": summary,
        "reference_ids_for_this_task": list(figure_ids),
        "question_reference_aliases": prompt_reference_aliases,
        "final_claim_text": protected_claims["final_claim"],
        "selected_anchors": prompt_contract["selected_anchors"],
        "reference_count": len(figure_ids),
        "bridge_mode": "bridge_required" if has_bridge_units else "bridge_free",
        "observation_focuses": _slim_observation_focuses(prompt_contract),
        "bridge_questions": _slim_bridge_questions(prompt_contract),
        "output_contract": {
            "involved_reference_ids": list(figure_ids),
            "response_requirements": expected_response_requirements,
            "return_exact_fields": ["question", "involved_reference_ids", "response_requirements"],
        },
        "question_style_requirements": [
            "Write a question that sounds like a peer discussion question, not an exam or QA instruction.",
            "Use final_claim_text only as the guarded target conclusion so the question stays aligned without repeating or paraphrasing it.",
            "Do not surface final_claim_text as an overall-conclusion shell, a best-supported question, a most-consistent-with question, or a what-if-anything hedge.",
            "Keep the question blind: do not summarize the observed outcomes, comparison directions, rankings, or final answer in advance.",
            "When you mention a figure or table, use question_reference_aliases and restart figure/table numbering from 1 within this QA task.",
            "Make it clear that the answer depends on the provided materials, but do not default to enumerating every selected material anchor in the stem.",
            "Only mention specific figure/table labels when they genuinely improve disambiguation or local localization; otherwise a collective reference to the provided materials is fine.",
            "If the stem stays recoverable without opening on figure/table labels, prefer object-first, mechanism-first, or consistency-check phrasing over anchor-first openings.",
            "Treat openings such as 'Across Figures ...', 'In Figure ...', 'From Figures ...', or bare figure/table lists as fallback localization moves, not as default templates.",
            "Name the concrete chemical unknown, link, consistency check, or discriminating comparison directly. Do not default to fixed anchor-led openers followed by generic synthesis verbs such as 'what do these materials suggest or show'.",
            "Default to figure/table-level anchors; only add panel, condition-slice, or setting-level localization when the broader anchor would be ambiguous.",
            "Ask one question, not a checklist of sub-questions or a recipe for reasoning.",
            "Keep evidence-unit coverage latent. Do not list every readout, condition, material, row, column, difference, or step from the evidence units in the stem.",
            "Keep the intended reasoning path recoverable, but do not force the stem to spell out bridge structure, intermediate support steps, or per-observation mapping.",
            "Use at most one or two chemistry handles that really help specificity. Do not recover specificity by listing multiple readouts, materials, or conditions.",
            "If bridge_mode is bridge_free, require a local synthesis across observations before the final answer rather than inventing a named intermediate claim.",
            "Do not directly restate, closely paraphrase, or reveal the relation structure of final_claim_text or any hidden intermediate claim.",
            "Avoid exam-essay, procedural, or meta-reasoning phrases such as 'How fully is the claim that...', 'supports the claim that', 'using X to form', 'taking X as evidence', 'what overall conclusion follows', 'which explanation is best supported', 'which interpretation is most consistent with', 'what, if anything, does ...', 'step by step', or 'first ... then ... finally ...'.",
            "Output only the question stem, with no answer or explanation.",
        ],
    }
    if str(doc.get("qa_mode") or "").strip().lower() == "code_audit":
        payload["qa_mode"] = "code_audit"
        payload["code_execution_contract"] = doc.get("code_execution_contract") or {}
        payload["question_style_requirements"].extend(
            [
                "This is a methodological audit question, not a blind claim-synthesis question.",
                "The question may directly ask whether the reported claim, pattern, ranking, grouping, fit, or classification result holds under the requested code operation.",
                "The question must remain answerable by concrete local code operations on figure/table data, transcribed values, digitized plot values, labels, categories, or another structured dataset.",
                "Ask one main question; if needed, add at most one short follow-up sentence for clarification.",
                "Do not turn the stem into a checklist of diagnostics, fitting variants, or validation steps.",
                "If code_execution_contract.code_operation_anchors or numeric_audit_anchors is non-empty, mention only the most important one or two anchors directly in the question stem unless more are strictly needed.",
                "Keep the central audit target in the stem, and let code_execution_contract carry most execution detail.",
            ]
        )
    return payload


def build_question_rewrite_prompt(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    planner_payload: dict[str, Any],
    original_question_payload: dict[str, Any],
    question_llm_rubric: dict[str, Any],
    rewrite_attempts: list[dict[str, Any]] | None = None,
) -> str:
    reference_aliases = build_question_reference_aliases(doc, figure_ids)
    prompt_reference_aliases = build_prompt_reference_aliases(reference_aliases)
    prompt_contract = _build_prompt_contract_units(
        doc,
        gold_derivation,
        planner_payload,
        reference_aliases=reference_aliases,
    )
    hard_checks = evaluate_question_hard_checks(
        str(original_question_payload.get("question") or ""),
        discipline="chemistry",
    )
    payload = {
        "current_question": normalize_reference_mentions_in_data(original_question_payload, reference_aliases),
        "selected_anchors": prompt_contract["selected_anchors"],
        "question_reference_aliases": prompt_reference_aliases,
        "bridge_mode": "bridge_required" if prompt_contract["bridge_units"] else "bridge_free",
        "must_preserve": {
            "involved_reference_ids": list(figure_ids),
            "response_requirements": original_question_payload.get("response_requirements") or {},
        },
        "failure_feedback": _low_score_feedback(question_llm_rubric),
        "hard_check_findings": hard_checks["findings"],
        "recent_failed_candidate": _recent_failed_candidate_summary(rewrite_attempts),
        "rewrite_policy": [
            "Make the smallest change that directly addresses failure_feedback or hard_check_findings.",
            "Do not introduce new anchors, new answer directions, or a checklist.",
            "Keep the selected-material dependency clear, but do not force explicit mention of every selected figure/table if a collective reference stays unambiguous.",
            "Do not fix the question by switching into what-overall-conclusion, best-supported, most-consistent-with, or what-if-anything phrasing.",
            "Keep involved_reference_ids and response_requirements unchanged.",
        ],
    }
    if str(doc.get("qa_mode") or "").strip().lower() == "code_audit":
        payload["qa_mode"] = "code_audit"
        payload["code_execution_contract"] = doc.get("code_execution_contract") or {}
        payload["rewrite_policy"].extend(
            [
                "Preserve code-solvability in the local environment.",
                "Preserve the methodological-audit target rather than rewriting into a generic visual synthesis question.",
                "Rewrite toward one main question plus at most one short follow-up sentence.",
                "Remove checklist-like enumeration of diagnostics or execution steps from the stem.",
                "Preserve only the most important operation/data anchors from code_execution_contract.code_operation_anchors or numeric_audit_anchors unless more are strictly needed.",
                "Keep the central audit target in scope, and let code_execution_contract carry most execution detail.",
            ]
        )
    lines = [
        "Use the following JSON to rewrite the question stem.",
        (
            "Style reference: rewrite the stem into a clearer, more natural chemistry research question that a peer might actually ask after reading the figures."
        ),
        "",
        json.dumps(payload, ensure_ascii=False, indent=2),
    ]
    return "\n".join(lines)


def build_question_rubric_prompt(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    planner_payload: dict[str, Any],
    question_payload: dict[str, Any],
) -> str:
    reference_aliases = build_question_reference_aliases(doc, figure_ids)
    prompt_contract = _build_prompt_contract_units(
        doc,
        gold_derivation,
        planner_payload,
        reference_aliases=reference_aliases,
    )
    has_bridge_units = bool(prompt_contract["bridge_units"])
    hard_checks = evaluate_question_hard_checks(str(question_payload.get("question") or ""), discipline="chemistry")
    hidden_answer_target = _hidden_answer_target(
        gold_derivation,
        reference_aliases=reference_aliases,
    )
    payload = {
        "question": normalize_reference_mentions(
            str(question_payload.get("question") or "").strip(),
            reference_aliases,
        ),
        "selected_anchors": prompt_contract["selected_anchors"],
        "observation_focuses": _slim_observation_focuses(prompt_contract),
        "bridge_questions": _slim_bridge_questions(prompt_contract),
        "bridge_mode": "bridge_required" if has_bridge_units else "bridge_free",
        "hidden_answer_target": {
            "final_claim": hidden_answer_target["final_claim"],
            "intermediate_claims": hidden_answer_target["intermediate_claims"] if has_bridge_units else [],
        },
        "hard_check_failed_ids": hard_checks["failed_check_ids"],
        "hard_check_has_high_risk": hard_checks["has_high_risk"],
    }
    if str(doc.get("qa_mode") or "").strip().lower() == "code_audit":
        payload["qa_mode"] = "code_audit"
        payload["code_execution_contract"] = doc.get("code_execution_contract") or {}
        payload["rubric_override"] = [
            "Do not penalize the question merely because it directly evaluates whether the hidden claim or pattern survives a requested code operation.",
            "Require code-solvability: the question should be answerable through concrete extraction, parsing, counting, grouping, ranking, filtering, recomputation, fitting, resampling, or checking operations on selected materials.",
            "Prefer one clear main question over a long checklist-style stem.",
            "Prefer stems that name the audit target and key anchors but leave most diagnostics to code_execution_contract.",
        ]
    lines = [
        "Use the following JSON to score the blind question stem.",
        "Judge the actual reasoning demand and anchor precision of the question, not just keyword overlap.",
        "",
        json.dumps(payload, ensure_ascii=False, indent=2),
    ]
    return "\n".join(lines)


def build_standard_trajectory_prompt(
    doc: dict[str, Any],
    gold_derivation: dict[str, Any],
    figure_ids: list[str],
    question_payload: dict[str, Any],
) -> str:
    summary = str(doc.get("article_summary") or "").strip()
    trajectory = gold_derivation.get("preferred_claim_trajectory") or {}
    execution_plan = gold_derivation.get("preferred_claim_execution_plan") or {}
    steps = trajectory.get("steps") or []
    reference_aliases = build_question_reference_aliases(doc, figure_ids)
    prompt_reference_aliases = build_prompt_reference_aliases(reference_aliases)
    normalized_trajectory = normalize_source_reference_mentions_in_data(trajectory, reference_aliases)
    normalized_execution_plan = normalize_source_reference_mentions_in_data(execution_plan, reference_aliases)
    normalized_claims_detail = normalize_source_reference_mentions_in_data(
        gold_derivation.get("claims_detail", []),
        reference_aliases,
    )
    normalized_by_reference = normalize_source_reference_mentions_in_data(
        gold_derivation.get("by_reference", []),
        reference_aliases,
    )
    payload: dict[str, Any] = {
        "article_id": doc.get("article_id"),
        "article_summary": summary,
        "question": str(question_payload.get("question") or "").strip(),
        "reference_ids_for_this_task": list(figure_ids),
        "question_reference_aliases": prompt_reference_aliases,
        "preferred_claim_id": normalized_trajectory.get("preferred_claim_id"),
        "preferred_claim_label": normalized_trajectory.get("preferred_claim_label"),
        "canonical_trajectory": normalized_trajectory,
        "canonical_execution_plan": normalized_execution_plan,
        "expected_rubric": {
            "required_intermediate_node_ids": _required_intermediate_node_ids_from_steps(steps),
            "dependency_pairs": _dependency_pairs_from_steps(steps),
        },
        "claims_and_supports": [
            {"claim_id": claim["claim_id"], "label": claim["label"], "supporters": claim["supporters"]}
            for claim in normalized_claims_detail
            if isinstance(claim, dict)
        ],
        "by_reference": normalized_by_reference,
    }
    if str(doc.get("qa_mode") or "").strip().lower() == "code_audit":
        payload["qa_mode"] = "code_audit"
        payload["code_execution_contract"] = doc.get("code_execution_contract") or {}
        payload["standard_answer_override"] = [
            "The answer must describe the code-level audit operations required to solve the question.",
            "Follow code_execution_contract; cover the relevant extraction, parsing, counting, grouping, ranking, filtering, recomputation, fitting, resampling, or error checks required by the question.",
        ]
    lines = [
        "Use the following JSON to generate the standard answer and standard trajectory. trajectory_steps must align one-to-one with canonical_trajectory.",
        "Style reference: each `summary` should explicitly state which premises lead to which observation or conclusion, rather than using vague phrases like 'from the overall analysis'.",
        "When you mention a figure or table, use question_reference_aliases and restart figure/table numbering from 1 within this QA task.",
        "",
        json.dumps(payload, ensure_ascii=False, indent=2),
    ]
    return "\n".join(lines)


__all__ = [
    "_EVIDENCE_DIALOGUE_SYSTEM",
    "_QUESTION_PLANNER_SYSTEM",
    "_QUESTION_REWRITE_SYSTEM",
    "_QUESTION_RUBRIC_SYSTEM",
    "_QUESTION_SYSTEM",
    "_STANDARD_TRAJECTORY_SYSTEM",
    "_TRANSITION_BRIDGE_SYSTEM",
    "_protected_claim_statements",
    "build_evidence_dialogue_prompt",
    "build_question_planner_prompt",
    "build_question_prompt_from_planner",
    "build_question_rubric_prompt",
    "build_question_rewrite_prompt",
    "build_standard_trajectory_prompt",
    "build_transition_bridge_prompt",
]
