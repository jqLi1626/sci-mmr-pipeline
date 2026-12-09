from __future__ import annotations

import unittest

from scimmr.construction.core.qa.hard_checks import evaluate_question_hard_checks


class QAHardChecksTests(unittest.TestCase):
    def check_ids(self, question: str, *, discipline: str = "computer") -> set[str]:
        result = evaluate_question_hard_checks(question, discipline=discipline)
        return set(result["failed_check_ids"])

    def test_detects_exam_essay_style(self) -> None:
        self.assertIn(
            "exam_essay_style",
            self.check_ids("How fully is the claim that method X improves accuracy supported by Figure 1?"),
        )

    def test_detects_claim_support_phrasing(self) -> None:
        self.assertIn(
            "exam_essay_style",
            self.check_ids("What direct evidence supports the claim that model X is better?"),
        )

    def test_detects_procedural_scaffolding(self) -> None:
        self.assertIn(
            "procedural_scaffolding",
            self.check_ids("Using Figure 1 and Figure 2 to form an intermediate conclusion, what follows?"),
        )

    def test_detects_over_generic_stem(self) -> None:
        self.assertIn("over_generic_stem", self.check_ids("What do these figures show?"))

    def test_detects_science_tool_provider_leakage_when_configured(self) -> None:
        result = evaluate_question_hard_checks(
            "How do the computed spectra compare with RRUFF experimental data in Figures 1 and 2?",
            discipline="physics",
            forbidden_provider_names=["RRUFF"],
        )

        self.assertIn("science_tool_provider_leakage", result["failed_check_ids"])

    def test_biology_detects_readout_stack(self) -> None:
        self.assertIn(
            "biology_readout_stack",
            self.check_ids(
                "Given the day-7 B-cell subset, serology, and transcriptomic response in Figures 1 and 2, what follows?",
                discipline="biology",
            ),
        )

    def test_biology_detects_direction_leakage(self) -> None:
        self.assertIn(
            "biology_direction_leakage",
            self.check_ids(
                "Why does Figure 1 show that the vaccinated group has higher HAI titers and stronger plasmablast response than the baseline group?",
                discipline="biology",
            ),
        )

    def test_biology_detects_answer_shape_leakage(self) -> None:
        self.assertIn(
            "biology_answer_shape_leakage",
            self.check_ids(
                "Given the day-7 B-cell subset, serology, transcriptomic response, cytokine, plasma assay, and activation gene results in Figures 1 and 2, what overall interpretation follows about what immune mechanism is operating?",
                discipline="biology",
            ),
        )

    def test_biology_answer_shape_uses_common_conclusion_shell(self) -> None:
        self.assertIn(
            "biology_answer_shape_leakage",
            self.check_ids(
                "Given the B-cell subset, serology, cytokine, and transcriptomic response results in Figures 1 and 2, what overall picture emerges?",
                discipline="biology",
            ),
        )

    def test_computer_detects_eval_stack(self) -> None:
        self.assertIn(
            "computer_eval_stack",
            self.check_ids(
                "Given the benchmark accuracy, latency, hallucination rate, and calibration results in Figures 1 and 2, what follows?",
                discipline="computer",
            ),
        )

    def test_computer_detects_direction_leakage(self) -> None:
        self.assertIn(
            "computer_direction_leakage",
            self.check_ids(
                "Why does Figure 1 show that the proposed model is more robust and lower latency than the baseline?",
                discipline="computer",
            ),
        )

    def test_computer_detects_answer_shape_leakage(self) -> None:
        self.assertIn(
            "computer_answer_shape_leakage",
            self.check_ids(
                "Given the benchmark accuracy, latency, hallucination rate, and retrieval ablation results in Figures 1 and 2, what overall conclusion follows about why the proposed method wins?",
                discipline="computer",
            ),
        )

    def test_physics_detects_observable_stack(self) -> None:
        self.assertIn(
            "physics_observable_stack",
            self.check_ids(
                "Given the field, temperature, phase transition, spectrum peak, and conductivity response in Figures 1 and 2, what follows?",
                discipline="physics",
            ),
        )

    def test_physics_detects_direction_leakage(self) -> None:
        self.assertIn(
            "physics_direction_leakage",
            self.check_ids(
                "Why does Figure 1 show that the conductivity response shifts to lower temperature and crosses the threshold earlier than the baseline condition?",
                discipline="physics",
            ),
        )

    def test_physics_detects_answer_shape_leakage(self) -> None:
        self.assertIn(
            "physics_answer_shape_leakage",
            self.check_ids(
                "Given the field, temperature, phase transition, spectrum peak, conductivity response, and band dispersion results in Figures 1 and 2, what overall interpretation follows about what mechanism is operating?",
                discipline="physics",
            ),
        )

    def test_physics_answer_shape_triggers_at_four_handles(self) -> None:
        self.assertIn(
            "physics_answer_shape_leakage",
            self.check_ids(
                "Given the field, temperature, phase transition, and conductivity response results in Figures 1 and 2, what overall picture emerges?",
                discipline="physics",
            ),
        )

    def test_chemistry_detects_readout_stack(self) -> None:
        self.assertIn(
            "chemistry_readout_stack",
            self.check_ids(
                "Given the yield, selectivity, conversion, catalyst, spectrum peak, and morphology results in Figures 1 and 2, what follows?",
                discipline="chemistry",
            ),
        )

    def test_chemistry_detects_direction_leakage(self) -> None:
        self.assertIn(
            "chemistry_direction_leakage",
            self.check_ids(
                "Why does Figure 2 show that the catalyst gives higher yield and selectivity with a stronger binding response than the baseline material?",
                discipline="chemistry",
            ),
        )

    def test_chemistry_detects_answer_shape_leakage(self) -> None:
        self.assertIn(
            "chemistry_answer_shape_leakage",
            self.check_ids(
                "Given the yield, selectivity, conversion, catalyst, morphology, and spectrum peak results in Figures 1 and 2, what overall conclusion follows about why the catalyst works better?",
                discipline="chemistry",
            ),
        )


if __name__ == "__main__":
    unittest.main()
