"""Dedicated package surface for QA evaluation."""

from .core.evaluation_runner import run_evaluation, run_evaluation_from_run_dir

__all__ = ["run_evaluation", "run_evaluation_from_run_dir"]
