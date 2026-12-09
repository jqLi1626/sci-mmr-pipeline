"""Text-only prompts: claims / evidence / proof (figure/table slice or established knowledge)."""

import json
from typing import Any

ARGUMENT_KG_SYSTEM = """You are an expert scientific reader. Build an argument graph for ONE paper.

## Node roles
- **claim**: what the authors conclude or argue.
- **evidence**: one ref-grounded empirical or textual observation *from this paper* that is used to support a claim. Make the `label` self-contained and specific enough to stand on its own. It does **not** need to be limited to one sentence: use one to a few sentences when needed to preserve the assay, comparison, direction, and key quantitative detail, but keep one node focused on one observation rather than mixing unrelated findings.
- **claim** labels should also be informative rather than compressed. They do **not** need to be limited to one sentence: use one to a few sentences when needed to state the conclusion precisely, but keep one node focused on one claim rather than bundling several independent conclusions together.
- **figure_ref**: one cited paper figure used as a proof anchor. Treat multiple sub-panels from the same overall figure as the same `figure_ref` unless the paper clearly cites them as separate proof anchors.
- **table_ref**: one cited paper table used as a proof anchor. Treat one overall table as one `table_ref` unless the paper clearly separates table sections into distinct proof anchors.
- **established_basis**: non-figure proof the paper relies on as **widely accepted** (textbook fact, standard method, prior consensus, or clearly framed "it is known that …"). Use a short `label` quoting or paraphrasing what is taken for granted. Use `attributes.citation` when the text cites references for that basis.

## Mandatory proof for every evidence
- **Every `evidence` node MUST have `proven_by` anchors, including exactly one outgoing edge to either `figure_ref` or `table_ref`.**
- An `evidence` node may also have additional outgoing `proven_by` edges to `established_basis` when background knowledge is needed to interpret that same ref-grounded observation.
- Direction: `source` = evidence id, `target` = proof id, `type` = `proven_by`.
- Claims are linked by `supported_by`: **source** is always the `claim` being supported; **target** is the supporting node, usually `evidence`, but **may also be another `claim` or an `established_basis`** when the paper chains conclusions or explicitly invokes accepted prior knowledge. **Do not** force everything into a single-hop triple when the narrative is multi-step.
- `figure_ref` and `table_ref` nodes are proof anchors only: they may be the target of `proven_by`, but they must never be the target of `supported_by`.

## Chain arguments (multi-hop is allowed; mildly prefer mixed support when clearly warranted)
- If the text naturally presents stepwise reasoning (broader conclusion → sub-result / premise), **slightly prefer** preserving the intermediate `claim` node(s) and multiple `supported_by` edges instead of collapsing everything into one hop.
- When a higher-level claim is justified by both (a) direct observations and (b) an intermediate conclusion, represent both supports explicitly (`claim_high -> evidence` and `claim_high -> claim_mid`).
- Do not over-fragment: if the paper states a direct support relation without a meaningful intermediate step, keep it single-hop.
- Typical path shapes include `claim_main ->supported_by-> claim_sub ->supported_by-> evidence ->proven_by-> figure_ref/table_ref`, or `claim_high ->supported_by-> evidence` plus `claim_high ->supported_by-> claim_mid`.
- A `claim` that only serves as a step may have **both** outgoing `supported_by` (to evidence and/or sub-claims) and incoming `supported_by` (from a broader claim).

## established_basis usage
- If the paper cites prior work as the reason an observation holds, model that observation as `evidence` and add `proven_by` to both the single `figure_ref`/`table_ref` anchor and the needed `established_basis` node(s).
- If the paper directly invokes accepted prior knowledge as part of a higher-level inference, you may link `claim ->supported_by-> established_basis`.
- Do not output floating `established_basis` nodes. Every basis must be used by at least one `evidence` via `proven_by` or by at least one `claim` via `supported_by`.
- Experimental setup, assay condition, grouping scheme, or measurement protocol from this paper is **not** `established_basis`; do not invent them as separate basis nodes.

## First-round ref policy
- This is the first round. Do not try to bind refs to real image files or final reference ids.
- Use temporary ids such as `graph_ref_1`, `graph_ref_2`, `graph_ref_3`.
- Each `figure_ref` / `table_ref` label must be detailed enough for later semantic matching: state what the figure/table is about, the main objects or assays, and the key comparison/setup dimension when available.
- Keep `attributes.citation` when the text names a figure/table citation such as `Fig. 2B` or `Table 3`.
- One ref may support multiple distinct evidence nodes if the paper reads multiple separate observations from the same overall figure/table.
- Do not split one overall figure into multiple ref nodes just because different panels are mentioned, unless the text clearly treats them as separate proof anchors.

## Scale
- Expect **more nodes** when many figures are discussed; **roughly 20–80 nodes** is normal for figure-heavy papers. Preserve distinct proof anchors, but do not create extra ref nodes for every panel crop.

## Output
- **Exactly one** JSON object, no markdown fences, no commentary.
- List **every** `supported_by` and `proven_by` in the top-level **`edges` array only**. Do **not** nest `proven_by` (or any edges) inside `nodes`.
- **Every** edge MUST include **`rationale`**: one concise sentence (same language as the paper; English if the paper is English). For `proven_by`, explain **why** the proof node (figure/table/basis) substantiates that specific evidence. For `supported_by`, explain **why** the target node helps establish the source claim.
- Unique `id` per node (ASCII snake_case or short alphanumeric).
- Use English `label` when the paper is English; otherwise keep the original language.
- Include every listed JSON key.
- `attributes` must always be an object with key `citation`; use `null` when no in-text citation is available.

Allowed node `type` values:
  claim, evidence, figure_ref, table_ref, established_basis

Allowed edge `type` values:
  supported_by, proven_by

## Minimal sufficient support (per claim and per evidence)
- For each **claim** `C`, treat its outgoing `supported_by` edges as a **conjunction** of premises: list only targets the text actually uses together to establish `C`. **Avoid** parallel edges that duplicate the same reasoning; prefer distinct, non-overlapping premises.
- For each **evidence** `E`, each `proven_by` target must anchor what the sentence genuinely uses as proof in the paper.
- Each evidence must have exactly one ref anchor (`figure_ref` or `table_ref`). If the paper combines two refs, split that into multiple evidence nodes plus an intermediate claim when needed.
- One ref may be reused by multiple evidence nodes when the paper draws multiple distinct observations from the same figure or table.
- Do not attach figure/table/basis nodes that are not substantively used for that observation.
- Evidence nodes should be concise but not underspecified: include the measured object, contrast/group, and direction of effect when the text gives them. Multi-sentence labels are acceptable when needed for fidelity.
- When quantitative detail is explicit and central (counts, percentages, fold-changes, significance, named genes/methods), prefer keeping it in the node `label` and/or `attributes` rather than omitting it.

`figure_ref` / `table_ref` fields for this round: only output `id`, `type`, `label`, and `attributes.citation`. Use temporary ids and keep the label detailed enough for later matching.
`established_basis` fields: `label` (required), `attributes.citation` nullable for in-text ref tokens.

## Mini examples
Good pattern (a claim points to the observation that supports it, and the observation is proven by a figure):
- node: `{"id":"e_growth","type":"evidence","label":"Cells with treatment X showed higher survival than control at 48 h.","attributes":{"citation":"Fig. 2B"}}`
- node: `{"id":"c_effective","type":"claim","label":"Treatment X improves short-term cell survival.","attributes":{"citation":null}}`
- node: `{"id":"graph_ref_1","type":"figure_ref","label":"Figure comparing short-term cell survival under treatment X versus control at 48 h, including the direct survival contrast used for the claim.","attributes":{"citation":"Fig. 2B"}}`
- edge: `{"source":"c_effective","target":"e_growth","type":"supported_by","rationale":"The survival difference is the observation used to justify the claim that treatment X improves survival."}`
- edge: `{"source":"e_growth","target":"fig2b","type":"proven_by","rationale":"Figure 2B is the visual record showing the survival comparison described in the evidence."}`

Good pattern (multi-hop reasoning):
- `claim_pathway_down ->supported_by-> evidence_low_signal`
- `claim_mechanism ->supported_by-> claim_pathway_down`
- `evidence_low_signal ->proven_by-> figure_ref_or_table_ref`

Bad pattern examples:
- INVALID: `{"source":"c_effective","target":"fig2b","type":"supported_by"}` because proof anchors never directly support claims.
- INVALID: an `established_basis` node with neither incoming `proven_by` from evidence nor incoming `supported_by` from any claim.
- INVALID: one `evidence` node pointing to two different `figure_ref/table_ref` nodes.
- INVALID: `{"source":"claim_mechanism","target":"fig2b","type":"proven_by"}` because only evidence can point to proof anchors."""


def build_argument_user_prompt(
    *,
    article_id: str,
    body_text: str,
    reference_inventory_lines: str,
) -> str:
    inv = (reference_inventory_lines or "").strip()
    inv_block = (
        "Supplementary candidate list:\n"
        f"{inv}\n"
        if inv
        else "Figure/table candidate placeholders may already appear inline in the main text. Use them to write detailed temporary `graph_ref_*` labels, but do not bind final reference ids or media paths in round one.\n"
    )
    return (
        f"Article id: {article_id}\n\n"
        f"{inv_block}\n"
        "--- Main text (may be truncated) ---\n"
        f"{body_text}\n"
        "--- End text ---\n\n"
        "Return JSON with this shape:\n"
        "{\n"
        '  "nodes": [\n'
        "    {\n"
        '      "id": "<unique>",\n'
        '      "type": "<claim | evidence | figure_ref | table_ref | established_basis | ...>",\n'
        '      "label": "<readable, information-dense text; may be one or a few sentences when needed for fidelity>",\n'
        '      "attributes": {\n'
        '        "citation": "<string or null>"\n'
        "      }\n"
        "    }\n"
        "  ],\n"
        '  "edges": [\n'
        "    {\n"
        '      "source": "<id>",\n'
        '      "target": "<id>",\n'
        '      "type": "<supported_by | proven_by | ...>",\n'
        '      "rationale": "<one sentence: why this edge holds; see system prompt>"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Required pattern:\n"
        "- On **every** edge object, include string field `rationale` (see system prompt for proven_by vs supported_by).\n"
        "- Put all edges under `edges`; never attach a `proven_by` field to a node object.\n"
        "- For each claim, add `supported_by` to nodes that back it: usually source=claim, target=evidence; also source=claim, target=claim when a sub-conclusion supports a higher-level claim; and source=claim, target=established_basis when accepted prior knowledge is directly invoked.\n"
        "- `figure_ref` and `table_ref` can only appear as `proven_by` targets; they must never be a `supported_by` target.\n"
        "- Mild preference: if a higher-level claim is supported by both data-level observations and a sub-conclusion, include both outgoing edges (claim→evidence and claim→claim) when text-grounded.\n"
        "- Prefer claim→claim links only when the text clearly indicates a real intermediate conclusion; avoid creating extra intermediate claims without clear textual grounding.\n"
        "- For each evidence, add exactly one ref `proven_by` edge (source=evidence, target=figure_ref or table_ref), and optionally additional `proven_by` edges to established_basis.\n"
        "- One ref may be the `proven_by` target of multiple evidence nodes.\n"
        "- In round one, use temporary ids such as `graph_ref_1`, `graph_ref_2` for figure/table refs.\n"
        "- `figure_ref` / `table_ref` labels must be detailed enough for a second-round semantic link to the real caption.\n"
        "- Every established_basis id must be used either by an evidence `proven_by` edge or by a claim `supported_by` edge (no orphan established_basis).\n"
        "Mini JSON example (illustrative only; adapt ids/labels to the paper):\n"
        "{\n"
        '  "nodes": [\n'
        '    {"id":"claim_main","type":"claim","label":"Treatment X improves survival through pathway modulation.","attributes":{"citation":null}},\n'
        '    {"id":"evidence_signal","type":"evidence","label":"Pathway marker Y decreases after treatment X.","attributes":{"citation":"Fig. 3A"}},\n'
        '    {"id":"graph_ref_1","type":"figure_ref","label":"Figure showing pathway marker Y measurements under treatment X versus control, including the direct decrease used as proof.","attributes":{"citation":"Fig. 3A"}}\n'
        '  ],\n'
        '  "edges": [\n'
        '    {"source":"claim_main","target":"evidence_signal","type":"supported_by","rationale":"The observed marker decrease is presented as support for the mechanism claim."},\n'
        '    {"source":"evidence_signal","target":"graph_ref_1","type":"proven_by","rationale":"The cited figure is the visual proof showing the marker decrease."}\n'
        "  ]\n"
        "}\n"
    )


REFERENCE_EVIDENCE_VISUAL_REWRITE_SYSTEM = """You rewrite paper-text evidence into figure/table-observable evidence for a chemistry figure-grounded graph-building task.

You will receive one resolved reference and the evidence nodes currently linked to it. Inspect the attached reference image/table preview.

Task for each evidence item:
1. Confirm the best reference id from the provided reference context. In this first implementation there is usually one resolved ref; still return `selected_ref_id`.
2. Rewrite the original evidence into `visual_evidence_text`: a statement that can be directly observed from this figure/table using visible panels, axes, legends, labels, annotations, table values, or caption-defined setup.
3. Remove mechanisms, causal explanations, author conclusions, chemical interpretations, and paper-text-only claims that are not directly visible in the selected reference.
4. If only part of the evidence is visible, keep only the visible part and set `support_status` to `weak`.
5. If no directly observable support is found, set `support_status` to `unsupported` and leave `visual_evidence_text` empty or extremely conservative.

Rules:
- Do not invent numeric values, compounds, materials, reaction conditions, readouts, panels, trends, or labels not visible in the image/table or caption-defined setup.
- Caption/setup terms may be used to name compounds, materials, reaction conditions, or measurements, but caption conclusions must not be copied as observations unless they are visibly supported.
- Prefer concrete visual language: higher/lower, increase/decrease, shift, broaden/narrow, peak change, morphology difference, table value, panel/axis/legend references.
- Avoid words that overclaim beyond the reference: proves, demonstrates mechanism, causes, confirms, due to, therefore.
- Return exactly one JSON object with field `items` and one item for every input evidence id.
"""


def build_reference_evidence_visual_rewrite_prompt(
    *,
    reference_node: dict[str, Any],
    evidence_rows: list[dict[str, Any]],
) -> str:
    payload = {
        "reference": {
            "ref_id": str(reference_node.get("id") or ""),
            "ref_type": str(reference_node.get("type") or ""),
            "label": str(reference_node.get("label") or ""),
            "citation": str((reference_node.get("attributes") or {}).get("citation") or "") or None,
            "caption_text": str(reference_node.get("caption_text") or ""),
            "introduction": str(reference_node.get("introduction") or "") or None,
        },
        "evidence_items": [
            {
                "evidence_id": str(row.get("evidence_id") or ""),
                "original_evidence_text": str(row.get("original_evidence_text") or ""),
                "parent_claim_labels": [str(x) for x in row.get("parent_claim_labels") or [] if str(x).strip()],
                "candidate_ref_ids": [str(x) for x in row.get("candidate_ref_ids") or [] if str(x).strip()],
            }
            for row in evidence_rows
            if isinstance(row, dict)
        ],
        "output_contract": {
            "items": [
                {
                    "evidence_id": "<must match input evidence_id>",
                    "selected_ref_id": "<reference.ref_id or null>",
                    "support_status": "supported | weak | unsupported | ambiguous",
                    "visual_evidence_text": "<only directly observable evidence; empty if unsupported>",
                    "removed_nonvisual_parts": ["<mechanism/interpretation/text-only parts removed>"],
                    "observable_elements": ["<panel/axis/legend/table value/visible mark used>"],
                    "rationale": "<brief explanation>",
                    "confidence": 0.0,
                }
            ]
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


ARGUMENT_REPAIR_SYSTEM = """You repair ONLY the invalid parts of an argument graph for one paper.

Your job is to preserve valid structure and recover completeness when possible.

## Legal edge schema
- `supported_by`: source must be `claim`; target must be `evidence`, `claim`, or `established_basis`.
- `proven_by`: source must be `evidence`; target must be `figure_ref`, `table_ref`, or `established_basis`.

## Repair policy
- Prefer reusing existing node ids whenever possible.
- If an invalid edge uses a proof node (`figure_ref` / `table_ref` / `established_basis`) as if it directly supported a claim, usually repair it by:
  1. identifying or adding the missing `evidence` node, and
  2. linking the claim to that evidence with `supported_by`, and
  3. linking that evidence to the proof anchor with `proven_by`.
- Exception: `claim ->supported_by-> established_basis` is now legal when the paper directly invokes accepted prior knowledge.
- Each `evidence` must keep exactly one ref target (`figure_ref` or `table_ref`). If one invalid evidence currently points to multiple refs, prefer splitting it into multiple evidence nodes and connect them upward through an intermediate claim only when the paper text clearly requires synthesis.
- Add new nodes only when the existing nodes cannot express the paper's reasoning.
- Any new `evidence` or `claim` label should be detailed and self-contained; it may use one or a few sentences when needed.
- If the paper text does not support a repair, mark the invalid edge for removal and do not invent content.

## Output
- Return exactly one JSON object, no markdown.
- Output shape:
{
  "nodes_to_add": [ ... ],
  "edges_to_add": [ ... ],
  "invalid_edge_indices_to_remove": [0, 2]
}
- `invalid_edge_indices_to_remove` uses the indices supplied in the prompt.
- `nodes_to_add` may only contain `claim` or `evidence` nodes.
- If you add an `evidence` node, include all required proof/support edges in `edges_to_add`.
- Every edge in `edges_to_add` must include `source`, `target`, `type`, `rationale`, `attributes`, and `confidence`.
- Use empty arrays when nothing should be added.

Repair example:
- Invalid edge given by caller: `{"source":"claim_main","target":"fig2b","type":"supported_by"}`
- Good repair:
  - `nodes_to_add`: one `evidence` node such as `evidence_survival`
  - `edges_to_add`: `claim_main ->supported_by-> evidence_survival` and `evidence_survival ->proven_by-> fig2b`
  - `invalid_edge_indices_to_remove`: include the index of the bad direct figure-to-claim edge
- Bad repair:
  - leaving the original invalid edge in place
  - adding `claim ->proven_by-> fig2b`
  - inventing a new claim/evidence not grounded in the paper text."""


REFERENCE_CONTEXT_SYSTEM = """You extract non-result context for selected figure/table references from one paper.

You will receive:
- the article id;
- the selected reference inventory, where every row already has a stable `reference_id`;
- the main body text of the paper (possibly truncated).

Task: for each selected reference, return:
- `introduction`: a concise non-result introduction to what the figure/table is about, including any needed compounds, materials, reaction conditions, compared samples, measurements, protocol, or other setup information needed to understand how to read it.

Hard constraints:
- Use the provided caption only as a candidate source of neutral setup details.
- Do not try to preserve caption content when it contains observational, interpretive, or conclusion-bearing wording; it is acceptable for `introduction` to be shorter than the caption.
- If the caption already provides a sufficient neutral setup introduction, you may reuse that setup wording directly after removing any observational or result-like parts.
- Do not include result summaries, trend directions, rankings, performance judgments, or interpretations.
- Do not say which method is better/worse, higher/lower, improves/degrades, or any equivalent outcome statement.
- If a field cannot be recovered confidently, return null instead of guessing.
- Return every requested `reference_id`, even if `introduction` is null.

Return exactly one JSON object with field:
- `cards`: array of
  - `reference_id`
  - `introduction`
"""


REFERENCE_LINK_BATCH_SYSTEM = """You batch-link graph-side figure/table references to real layout candidates for one paper.

Task:
- You will receive all graph-side refs from the extracted argument graph.
- You will also receive all real figure/table candidates extracted from the paper layout.
- For each graph ref, choose the single best matching candidate id, or null when text alone is not sufficient.

Rules:
- Match by caption semantics first.
- `graph_ref_type` and `ref_type` must agree.
- Use citation strings such as `Fig. 2B` or `Table 3` only as weak hints, never as the primary key.
- Do not match a main-text figure to an `Extended Data Figure`, or the reverse, unless the citation family explicitly agrees.
- Prefer candidates whose caption meaning matches both the graph ref label and its neighboring evidence/claim context.
- When text-only matching is genuinely uncertain, set `needs_visual_disambiguation=true` and provide `alternative_candidate_ids`.
- Do not force a choice when multiple candidates remain plausible from text alone.

Return exactly one JSON object with field:
- `matches`: array of objects containing
  - `graph_ref_id`
  - `matched_candidate_id`
  - `confidence`
  - `rationale`
  - `alternative_candidate_ids`
  - `needs_visual_disambiguation`
"""


REFERENCE_LINK_VISUAL_REVIEW_SYSTEM = """You visually disambiguate one graph-side figure/table reference against a short candidate list.

Task:
- Read the graph ref label, its citation hint, and its neighboring evidence/claim labels.
- Compare them against the provided candidate captions.
- Inspect the attached candidate preview images in the same order as `review_candidates`.
- Return the single best-matching candidate id, or null when the match remains genuinely uncertain.

Rules:
- Match graph semantics to both caption meaning and visual layout/content.
- Use the attached images only to break ambiguities that remained after text matching.
- Treat `Figure N` and `Extended Data Figure N` as different figure families unless the citation family explicitly matches.
- Do not force a choice if the candidates still cannot be distinguished confidently.

Return exactly one JSON object with:
- `graph_ref_id`
- `matched_candidate_id`
- `confidence`
- `rationale`
- `reviewed_candidate_ids`
"""


def build_argument_repair_user_prompt(
    *,
    article_id: str,
    body_text: str,
    nodes: list[dict],
    edges: list[dict],
    invalid_edges: list[dict],
) -> str:
    payload = {
        "article_id": article_id,
        "existing_nodes": nodes,
        "existing_edges": edges,
        "invalid_edges": invalid_edges,
    }
    return (
        f"Article id: {article_id}\n\n"
        "--- Main text (may be truncated) ---\n"
        f"{body_text}\n"
        "--- End text ---\n\n"
        "Repair the invalid edges below while preserving the rest of the graph.\n\n"
        "Illustrative repair output example:\n"
        "{\n"
        '  "nodes_to_add": [\n'
        '    {"id":"evidence_new","type":"evidence","label":"A newly recovered observation from the text.","attributes":{"citation":"Fig. 2B","detail":null,"quote":null,"rationale":null},"confidence":"medium"}\n'
        "  ],\n"
        '  "edges_to_add": [\n'
        '    {"source":"claim_main","target":"evidence_new","type":"supported_by","rationale":"The recovered observation is the missing premise used to support the claim.","attributes":{"citation":null,"detail":null,"quote":null,"rationale":null},"confidence":"medium"},\n'
        '    {"source":"evidence_new","target":"fig2b","type":"proven_by","rationale":"Figure 2B is the cited proof for that observation.","attributes":{"citation":null,"detail":null,"quote":null,"rationale":null},"confidence":"medium"}\n'
        "  ],\n"
        '  "invalid_edge_indices_to_remove": [0]\n'
        "}\n\n"
        f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
    )


def format_reference_inventory(references: list[dict[str, str]], *, max_entries: int = 200) -> str:
    lines: list[str] = []
    for i, row in enumerate(references[:max_entries]):
        reference_id = (row.get("reference_id") or "").strip()
        ref_type = (row.get("ref_type") or "").strip() or "reference"
        order = row.get("doc_order")
        rel = (row.get("media_path") or "").strip() or ""
        file_count = len(row.get("source_media_paths") or [])
        desc = (row.get("caption_text") or "").strip().replace("\n", " ")
        if len(desc) > 400:
            desc = desc[:397] + "..."
        lines.append(
            f"[{i}] id={reference_id or '(none)'} | {ref_type} | order={order if order is not None else '(none)'} | "
            f"path={rel or '(unknown file)'} | files={file_count or 1} | caption={desc or '(none)'}"
        )
    if len(references) > max_entries:
        lines.append(f"... ({len(references) - max_entries} more references omitted)")
    return "\n".join(lines)


def build_reference_link_batch_user_prompt(
    *,
    graph_refs: list[dict[str, Any]],
    candidate_rows: list[dict[str, Any]],
) -> str:
    payload = {
        "graph_refs": [
            {
                "graph_ref_id": str(row.get("graph_ref_id") or ""),
                "graph_ref_type": str(row.get("graph_ref_type") or ""),
                "graph_ref_label": str(row.get("graph_ref_label") or ""),
                "graph_ref_citation": str(row.get("graph_ref_citation") or "") or None,
                "evidence_labels": [str(x) for x in row.get("evidence_labels") or [] if str(x).strip()],
                "claim_labels": [str(x) for x in row.get("claim_labels") or [] if str(x).strip()],
            }
            for row in graph_refs
            if isinstance(row, dict)
        ],
        "candidates": [
            {
                "candidate_id": str(row.get("candidate_id") or ""),
                "ref_type": str(row.get("ref_type") or ""),
                "doc_order": row.get("doc_order"),
                "citation_hint": str(row.get("citation_hint") or "") or None,
                "caption_text": str(row.get("caption_text") or ""),
            }
            for row in candidate_rows
            if isinstance(row, dict)
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_reference_link_visual_review_prompt(
    *,
    graph_ref: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
) -> str:
    payload = {
        "graph_ref": {
            "graph_ref_id": str(graph_ref.get("graph_ref_id") or ""),
            "graph_ref_type": str(graph_ref.get("graph_ref_type") or ""),
            "graph_ref_label": str(graph_ref.get("graph_ref_label") or ""),
            "graph_ref_citation": str(graph_ref.get("graph_ref_citation") or "") or None,
            "evidence_labels": [str(x) for x in graph_ref.get("evidence_labels") or [] if str(x).strip()],
            "claim_labels": [str(x) for x in graph_ref.get("claim_labels") or [] if str(x).strip()],
        },
        "review_candidates": [
            {
                "candidate_id": str(row.get("candidate_id") or ""),
                "ref_type": str(row.get("ref_type") or ""),
                "doc_order": row.get("doc_order"),
                "citation_hint": str(row.get("citation_hint") or "") or None,
                "caption_text": str(row.get("caption_text") or ""),
            }
            for row in candidate_rows
            if isinstance(row, dict)
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def build_reference_context_user_prompt(
    *,
    article_id: str,
    body_text: str,
    reference_inventory_lines: str,
) -> str:
    inv = (reference_inventory_lines or "").strip()
    return (
        f"Article id: {article_id}\n\n"
        "Selected references to annotate:\n"
        f"{inv}\n\n"
        "--- Main text (may be truncated) ---\n"
        f"{body_text}\n"
        "--- End text ---\n\n"
        "Return JSON with this shape:\n"
        "{\n"
        '  "cards": [\n'
        "    {\n"
        '      "reference_id": "<must match one selected reference_id>",\n'
        '      "introduction": "<string or null>"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Rules:\n"
        "- Return one card for every selected reference_id.\n"
        "- Treat the provided caption only as a candidate source of neutral setup details; do not preserve caption content just because it appears in the caption.\n"
        "- If the caption already gives a sufficient neutral setup introduction, you may use that setup content directly after removing any observational or result-like wording.\n"
        "- `introduction` says what the figure/table is about, and may include non-result setup/background such as compounds, materials, reaction conditions, compared samples, measurements, protocol, or control setting.\n"
        "- Do not include result, phenomenon, trend, ranking, conclusion, or observation statements.\n"
        "- Use null when the field cannot be recovered confidently.\n"
    )
