"""Shared QA constants."""

QUESTION_RUBRIC_PASSING_SCORE = 85

QUESTION_RUBRIC_DIMENSIONS: tuple[str, ...] = (
    "anchor_coverage",
    "anchor_localization",
    "evidence_path_coverage",
    "reasoning_dependency",
    "target_specificity",
    "stem_naturalness",
    "non_leakage",
    "answer_shaping",
)

QUESTION_RUBRIC_DIMENSION_WEIGHTS: dict[str, int] = {
    "anchor_coverage": 12,
    "anchor_localization": 8,
    "evidence_path_coverage": 14,
    "reasoning_dependency": 14,
    "target_specificity": 10,
    "stem_naturalness": 22,
    "non_leakage": 15,
    "answer_shaping": 5,
}

QUESTION_RUBRIC_CRITICAL_DIMENSIONS: tuple[str, ...] = (
    "anchor_coverage",
    "reasoning_dependency",
    "non_leakage",
)
