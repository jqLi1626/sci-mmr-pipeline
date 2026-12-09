"""Pure rule-based QueryProfile generation for evaluation samples.

No LLM involvement — all rules follow Section 5.2 of the execution plan.
"""

from __future__ import annotations

from .evaluation_schemas import QueryProfile


def _classify_evidence_breadth(
    required_reference_ids: list[str],
    required_evidence_nodes: list[str],
) -> str:
    """Classify evidence_breadth: low | medium | high.

    Rules:
    - low: ref_count <= 2 AND evidence_count <= 2
    - medium: ref_count in [3,4] OR evidence_count in [3,4]
    - high: ref_count >= 5 OR evidence_count >= 5
    - Conflict: take the higher tier.
    """
    ref_count = len(required_reference_ids)
    evidence_count = len(required_evidence_nodes)

    result = "low"
    if ref_count >= 5 or evidence_count >= 5:
        result = "high"
    elif ref_count >= 3 or evidence_count >= 3:
        result = "medium"

    return result


def _classify_support_openness(
    *,
    question: str,
    required_basis_nodes: list[str],
    missing_knowledge_units: list[str],
    final_claim_statement: str,
) -> str:
    """Classify support_openness: closed | contextual | research_open.

    Priority order:
    1. research_open: question explicitly asks for external retrieval, mechanism
       explanation, future work/limitation/broader implication.
    2. contextual: required_basis_nodes non-empty, missing_knowledge_units non-empty,
       or final claim not closable by pure visual observation.
    3. closed: otherwise.
    """
    question_lower = question.lower()

    research_open_keywords = [
        "external retrieval", "mechanism explanation", "future work",
        "limitation", "broader implication", "external context",
        "research line", "beyond the figure", "beyond the table",
        "broader scientific", "follow-up experiment",
    ]
    for kw in research_open_keywords:
        if kw in question_lower:
            return "research_open"

    if required_basis_nodes:
        return "contextual"
    if missing_knowledge_units:
        return "contextual"

    claim_lower = final_claim_statement.lower()
    visual_patterns = ["visible", "shown in figure", "shown in table",
                       "depicted", "illustrated", "plotted"]
    has_visual_pattern = any(p in claim_lower for p in visual_patterns)

    if not has_visual_pattern:
        return "contextual"

    return "closed"


def _classify_derivation_depth(
    required_intermediate_claims: list[dict[str, str]],
    dependency_path: list[str],
    dependency_depths: dict[int, int] | None = None,
) -> str:
    """Classify derivation_depth: shallow_derivation | medium_derivation | deep_derivation.

    Rules:
    - shallow: max_dependency_depth <= 3
    - medium: max_dependency_depth == 4
    - deep: max_dependency_depth >= 5

    dependency_depths stores one or more graph-derived depth values.
    If not provided, uses dependency_path length as a fallback proxy.
    """
    if dependency_depths:
        max_depth = max(dependency_depths.values()) if dependency_depths else 0
    else:
        # Fallback for legacy samples that only carry an ordered dependency path.
        max_depth = len(dependency_path)

    result = "shallow_derivation"
    if max_depth >= 5:
        result = "deep_derivation"
    elif max_depth == 4:
        result = "medium_derivation"

    return result


def build_query_profile(
    *,
    required_reference_ids: list[str],
    required_evidence_nodes: list[str],
    required_intermediate_claims: list[dict[str, str]],
    required_basis_nodes: list[str],
    missing_knowledge_units: list[str],
    final_claim_statement: str,
    question: str,
    dependency_path: list[str] | None = None,
    dependency_depths: dict[int, int] | None = None,
) -> QueryProfile:
    """Build a QueryProfile from structured rules (no LLM)."""
    return QueryProfile(
        evidence_breadth=_classify_evidence_breadth(
            required_reference_ids, required_evidence_nodes
        ),
        support_openness=_classify_support_openness(
            question=question,
            required_basis_nodes=required_basis_nodes,
            missing_knowledge_units=missing_knowledge_units,
            final_claim_statement=final_claim_statement,
        ),
        derivation_depth=_classify_derivation_depth(
            required_intermediate_claims=required_intermediate_claims,
            dependency_path=dependency_path or [],
            dependency_depths=dependency_depths,
        ),
    )


__all__ = ["build_query_profile"]
