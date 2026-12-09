"""Evaluation schemas for the figure-grounded scientific agent MVP evaluation.

Output structure (per EvaluationResult):
  rule + llm_judge (graph / correctness / requirement / reasoning / communication
  / instruction / exploration / tool_use / axis_scores) + capability_scores + is_correct
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


# ---------------------------------------------------------------------------
# Sample & profile (unchanged)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QueryProfile:
    evidence_breadth: str  # "low" | "medium" | "high"
    support_openness: str  # "closed" | "contextual" | "research_open"
    derivation_depth: str  # "shallow_derivation" | "medium_derivation" | "deep_derivation"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationSample:
    sample_id: str
    article_id: str
    candidate_id: str
    question: str
    selected_reference_ids: list[str]
    witness_node_ids: list[str]
    required_reference_ids: list[str]
    required_evidence_nodes: list[str]
    required_intermediate_claims: list[dict[str, str]]
    required_basis_nodes: list[str]
    missing_knowledge_units: list[str]
    final_claim: dict[str, str]
    dependency_path: list[str]
    standard_answer: str
    subgraph: dict[str, Any]
    query_profile: QueryProfile

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["query_profile"] = self.query_profile.to_dict()
        return data


# ---------------------------------------------------------------------------
# Rule diagnostics
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RuleDiagnostics:
    """Pure rule-based / derived fields. No LLM output."""
    has_final_answer: bool
    format_valid: bool
    required_reference_coverage: float
    matched_reference_ids: list[str]
    missing_reference_ids: list[str]
    has_required_intermediate_claims: bool
    has_judgeable_tool_actions: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# LLM judge sub-results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GraphJudgeResult:
    """Graph judge — coverage only. No correctness fields."""
    witness_evidence_coverage: float | None
    intermediate_claim_coverage: float | None
    evidence_node_judgments: list[dict[str, Any]] = field(default_factory=list)
    intermediate_claim_judgments: list[dict[str, Any]] = field(default_factory=list)
    matched_evidence_node_ids: list[str] = field(default_factory=list)
    missing_evidence_node_ids: list[str] = field(default_factory=list)
    matched_intermediate_claim_node_ids: list[str] = field(default_factory=list)
    missing_intermediate_claim_node_ids: list[str] = field(default_factory=list)
    judge_rationale: str = ""
    judge_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CorrectnessJudgeResult:
    """Independent correctness judge — sole source of is_correct."""
    final_claim_correct: bool | None
    item_scores: dict[str, Any]
    judge_rationale: str
    judge_metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AxisJudgeResult:
    """Generic axis judge result for requirement / reasoning / communication /
    instruction / exploration judges."""
    axis_name: str
    axis_score: float | None
    item_scores: dict[str, Any]
    judge_rationale: str
    judge_metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ToolUseJudgeResult:
    """Tool-use step-by-step usefulness judgments. Not part of 6-axis axis_scores."""
    judged_steps: list[dict[str, Any]]
    judged_tool_action_count: int
    useful_score_sum: float
    tool_use_quality: float | None
    judge_rationale: str = ""
    judge_metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Capability scores (5 heads)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CapabilityScores:
    figure_grounding: float | None
    scientific_reasoning: float | None
    report_quality: float | None
    tool_use_quality: float | None
    extra_exploration: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Main result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvaluationResult:
    sample_id: str
    setting: str  # "direct_vision" | "full_agent"
    query_profile: QueryProfile
    answer_record: dict[str, Any]
    is_correct: bool | None
    rule: dict[str, Any]
    llm_judge: dict[str, Any]
    token_usage: dict[str, Any]
    capability_scores: dict[str, Any]
    review_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "setting": self.setting,
            "query_profile": self.query_profile.to_dict(),
            "answer_record": self.answer_record,
            "is_correct": self.is_correct,
            "rule": self.rule,
            "llm_judge": self.llm_judge,
            "token_usage": self.token_usage,
            "capability_scores": self.capability_scores,
            "review_flags": self.review_flags,
        }


# ---------------------------------------------------------------------------
# Internal structures (not in main evaluation output)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrajectoryDiagnostics:
    """Internal trajectory diagnostics for tool-use judge and debugging."""
    trajectory_event_count: int
    search_count: int
    fetch_count: int
    image_observation_count: int
    redundant_action_ratio: float
    action_usefulness_ratio: float | None = None
    search_appropriateness: str = ""
    recovery_after_failure: bool | None = None
    tool_selection_precision: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Judge input contracts (internal)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LLMGraphJudgeInput:
    question: str
    answer_text: str
    required_reference_ids: list[str]
    required_evidence_nodes: list[dict[str, str]]
    required_intermediate_claims: list[dict[str, str]]
    query_profile: dict[str, Any]
    deterministic_context: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LLMCorrectnessJudgeInput:
    question: str
    gold_standard_answer: str
    answer_text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LLMAxisJudgeInput:
    question: str
    answer_text: str
    query_profile: dict[str, Any]
    hints: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LLMToolUseJudgeInput:
    question: str
    query_profile: dict[str, Any]
    agent_final_answer: str
    judgeable_actions: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Aggregate structures
# ---------------------------------------------------------------------------

@dataclass
class BucketSummary:
    sample_count: int
    rule_means: dict[str, float]
    graph_means: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "rule_means": self.rule_means,
            "graph_means": self.graph_means,
        }


@dataclass
class EvaluationAggregateSummary:
    overall_sample_count: int
    setting_summaries: dict[str, dict[str, Any]]
    derivation_depth_summary: dict[str, dict[str, Any]]
    direct_vs_full_agent_delta: dict[str, dict[str, Any]]
    diagnostics_summary: dict[str, Any]
    correct_rate: dict[str, float | None]
    mean_axis_scores: dict[str, dict[str, float | None]]
    token_usage_summary: dict[str, Any]
    failure_mode_counts: dict[str, int]
    review_sample_ids: list[str]
    case_study_candidate_ids: list[str]
    capability_summary: dict[str, Any] = field(default_factory=dict)
    capability_depth_summary: dict[str, Any] = field(default_factory=dict)
    capability_delta_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


__all__ = [
    "AxisJudgeResult",
    "BucketSummary",
    "CapabilityScores",
    "CorrectnessJudgeResult",
    "EvaluationAggregateSummary",
    "EvaluationResult",
    "EvaluationSample",
    "GraphJudgeResult",
    "LLMAxisJudgeInput",
    "LLMCorrectnessJudgeInput",
    "LLMGraphJudgeInput",
    "LLMToolUseJudgeInput",
    "QueryProfile",
    "RuleDiagnostics",
    "ToolUseJudgeResult",
    "TrajectoryDiagnostics",
]
