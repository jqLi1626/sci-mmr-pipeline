"""Rule-first quality checks for generated QA stems."""

from __future__ import annotations

import re
from typing import Any


_EXAM_ESSAY = re.compile(
    r"(how\s+fully\s+is\s+the\s+claim\s+that|to\s+what\s+extent\s+is\s+the\s+claim\s+that|"
    r"direct\s+evidence|the\s+cited\s+study|supports\s+the\s+claim\s+that|"
    r"直接证据|所引用的研究|支持了以下主张)",
    re.IGNORECASE,
)
_PROOF_TASK = re.compile(
    r"(how\s+can\s+one\s+prove|why\s+does\s+.+\b(?:prove|show|demonstrate)\s+that|"
    r"\bproves?\s+that\b|已证明|已证实)",
    re.IGNORECASE,
)
_PROCEDURAL = re.compile(
    r"(using\s+.+\s+to\s+form|taking\s+.+\s+as\s+evidence|step\s+by\s+step|"
    r"first\s+.+\s+then\s+.+\s+finally|intermediate\s+conclusion|"
    r"dependency\s+relationship|overall\s+judg(?:e)?ment|"
    r"逐步|中间结论|依赖关系|总体判断)",
    re.IGNORECASE,
)
_OVER_GENERIC = re.compile(
    r"^\s*(what\s+do\s+(?:these|the)\s+(?:figures|tables|materials)\s+show\??|"
    r"what\s+viewpoint\s+does\s+the\s+paper\s+propose\??)\s*$",
    re.IGNORECASE,
)
_ANSWER_LEAKAGE = re.compile(
    r"(why\s+does\s+the\s+paper\s+(?:show|prove|demonstrate)\s+that|"
    r"\b(?:show|prove|demonstrate)s?\s+that\b)",
    re.IGNORECASE,
)
_ANSWER_SHAPE_ABSTRACT_SHELL = re.compile(
    r"(overall\s+(?:conclusion|interpretation|picture|explanation)|"
    r"what\s+(?:[a-z]+\s+){0,2}(?:mechanism|explanation|account))",
    re.IGNORECASE,
)
_BIOLOGY_WHY_OBJECT = re.compile(
    r"why\s+the\s+(?:treatment|vaccine|intervention|immune\s+response|phenotype|condition|program)",
    re.IGNORECASE,
)
_COMPUTER_WHY_OBJECT = re.compile(
    r"why\s+the\s+(?:proposed\s+)?(?:method|model|system|approach|agent|pipeline)",
    re.IGNORECASE,
)
_PHYSICS_WHY_OBJECT = re.compile(
    r"why\s+the\s+(?:phase|state|transition|system|response|interaction|ordering|mechanism)",
    re.IGNORECASE,
)
_CHEMISTRY_WHY_OBJECT = re.compile(
    r"why\s+the\s+(?:proposed\s+)?(?:catalyst|reaction|material|surface|pathway|intermediate|mechanism)",
    re.IGNORECASE,
)
_ANSWER_SHAPE_MIN_HITS = 4

_BIOLOGY_TERMS = re.compile(
    r"(day[- ]?\d+|timepoint|cell(?:ular)?|b[- ]?cell|t[- ]?cell|plasmablast|"
    r"memory|subset|serolog(?:y|ical)|transcriptom(?:e|ic)|immunoglobulin|"
    r"\bigg\b|hai|flow\s+cytometry|scrna[- ]?seq|activation\s+genes?|"
    r"cytokine|assay|plasma|response|expression|titer|titre|frequency|abundance|"
    r"expansion|binding|neutralization)",
    re.IGNORECASE,
)
_BIOLOGY_DIRECTION = re.compile(
    r"((?:higher|lower|stronger|weaker|earlier|later|increases?|decreases?|"
    r"expands?|contracts?|reduced|elevated|impaired|enhanced|depleted|"
    r"enriched|broader|narrower).{0,80}(?:day[- ]?\d+|timepoint|cell(?:ular)?|"
    r"b[- ]?cell|t[- ]?cell|plasmablast|memory|subset|serolog(?:y|ical)|"
    r"transcriptom(?:e|ic)|immunoglobulin|\bigg\b|hai|flow\s+cytometry|"
    r"scrna[- ]?seq|activation\s+genes?|cytokine|assay|plasma|response|"
    r"expression|titer|titre|frequency|abundance|expansion|binding|neutralization))|"
    r"((?:day[- ]?\d+|timepoint|cell(?:ular)?|b[- ]?cell|t[- ]?cell|plasmablast|"
    r"memory|subset|serolog(?:y|ical)|transcriptom(?:e|ic)|immunoglobulin|"
    r"\bigg\b|hai|flow\s+cytometry|scrna[- ]?seq|activation\s+genes?|cytokine|"
    r"assay|plasma|response|expression|titer|titre|frequency|abundance|expansion|"
    r"binding|neutralization).{0,80}(?:higher|lower|stronger|weaker|earlier|later|"
    r"increases?|decreases?|expands?|contracts?|reduced|elevated|impaired|enhanced|"
    r"depleted|enriched|broader|narrower))|"
    r"(older\s+adults?.{0,50}(?:weaker|poorer|lower|reduced|impaired|less)|"
    r"(?:weaker|poorer|lower|reduced|impaired|less).{0,50}older\s+adults?|"
    r"aged[- ]?vs[- ]?young\s+outcome|老年.{0,20}(?:更弱|更低|减少|受损))",
    re.IGNORECASE,
)
_COMPUTER_TERMS = re.compile(
    r"(accuracy|latency|throughput|memory|robust(?:ness)?|benchmark|dataset|method|model|"
    r"ablation|calibration|retrieval|staleness|hallucination|generalization|reward|"
    r"termination|confidence|error|f1|bleu|rouge|pass@k|win\s*rate)",
    re.IGNORECASE,
)
_COMPUTER_DIRECTION = re.compile(
    r"((?:better|best|higher|lower|faster|slower|more\s+robust|less\s+robust|"
    r"fewer\s+hallucinations|stronger\s+generalization|wins?\s+on|outperforms?|"
    r"improves?|reduces?).{0,60}(?:accuracy|latency|memory|robust(?:ness)?|benchmark|"
    r"error|hallucination|generalization|reward|confidence|staleness))|"
    r"((?:accuracy|latency|memory|robust(?:ness)?|benchmark|error|hallucination|"
    r"generalization|reward|confidence|staleness).{0,60}(?:better|best|higher|lower|"
    r"faster|slower|more\s+robust|less\s+robust|wins?\s+on|outperforms?|improves?|reduces?))",
    re.IGNORECASE,
)
_PHYSICS_DIRECTION = re.compile(
    r"((?:higher|lower|larger|smaller|stronger|weaker|broader|narrower|shift(?:ed|s)?|"
    r"saturat(?:es|ed|ing)|cross(?:es|ed|ing)\s+(?:a\s+)?threshold|opens?\s+a\s+gap|"
    r"closes?\s+a\s+gap|increases?|decreases?).{0,80}(?:field|temperature|pressure|phase|"
    r"transition|spectrum|spectra|peak|conductivity|resistance|magneti[cz]ation|energy|"
    r"band|dispersion|frequency|wavelength|scaling|threshold|crossover|response))|"
    r"((?:field|temperature|pressure|phase|transition|spectrum|spectra|peak|conductivity|"
    r"resistance|magneti[cz]ation|energy|band|dispersion|frequency|wavelength|scaling|"
    r"threshold|crossover|response).{0,80}(?:higher|lower|larger|smaller|stronger|weaker|"
    r"broader|narrower|shift(?:ed|s)?|saturat(?:es|ed|ing)|cross(?:es|ed|ing)\s+(?:a\s+)?"
    r"threshold|opens?\s+a\s+gap|closes?\s+a\s+gap|increases?|decreases?))",
    re.IGNORECASE,
)
_CHEMISTRY_DIRECTION = re.compile(
    r"((?:higher|lower|larger|smaller|stronger|weaker|better|worse|faster|slower|"
    r"more\s+selective|less\s+selective|more\s+active|less\s+active|improves?|reduces?|"
    r"increases?|decreases?|shift(?:ed|s)?|broad(?:ens|ened|ening)|narrow(?:s|ed|ing)).{0,80}"
    r"(?:yield|selectivity|conversion|rate|binding|adsorption|desorption|morphology|"
    r"concentration|spectrum|spectra|peak|response|assay))|"
    r"((?:yield|selectivity|conversion|rate|binding|adsorption|desorption|morphology|"
    r"concentration|spectrum|spectra|peak|response|assay).{0,80}(?:higher|lower|larger|"
    r"smaller|stronger|weaker|better|worse|faster|slower|more\s+selective|less\s+selective|"
    r"more\s+active|less\s+active|improves?|reduces?|increases?|decreases?|shift(?:ed|s)?|"
    r"broad(?:ens|ened|ening)|narrow(?:s|ed|ing)))",
    re.IGNORECASE,
)
_PHYSICS_TERMS = re.compile(
    r"(field|temperature|pressure|phase|transition|spectrum|spectra|peak|conductivity|"
    r"resistance|magneti[cz]ation|energy|band|dispersion|frequency|wavelength|"
    r"scaling|threshold|crossover|sample|device|parameter|response)",
    re.IGNORECASE,
)
_CHEMISTRY_TERMS = re.compile(
    r"(yield|selectivity|conversion|rate|catalyst|reaction|compound|molecule|material|"
    r"concentration|spectrum|spectra|peak|binding|adsorption|desorption|morphology|"
    r"nanoparticle|ligand|solvent|substrate|product|assay|response)",
    re.IGNORECASE,
)


def _contains_forbidden_name(text: str, names: list[str]) -> str:
    for name in names:
        cleaned = str(name or "").strip()
        if not cleaned:
            continue
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(cleaned)}(?![A-Za-z0-9])", text, flags=re.IGNORECASE):
            return cleaned
    return ""


def _finding(check_id: str, severity: str, reason: str, rewrite_advice: str) -> dict[str, str]:
    return {
        "check_id": check_id,
        "severity": severity,
        "reason": reason,
        "rewrite_advice": rewrite_advice,
    }


def _has_answer_shape_shell(text: str, *, why_object_pattern: re.Pattern[str]) -> bool:
    return bool(_ANSWER_SHAPE_ABSTRACT_SHELL.search(text) or why_object_pattern.search(text))


def evaluate_question_hard_checks(
    question: str,
    *,
    discipline: str,
    forbidden_provider_names: list[str] | None = None,
) -> dict[str, Any]:
    """Return deterministic bad-pattern findings for one question stem."""

    text = str(question or "").strip()
    findings: list[dict[str, str]] = []
    forbidden_name = _contains_forbidden_name(text, list(forbidden_provider_names or []))
    if forbidden_name:
        findings.append(
            _finding(
                "science_tool_provider_leakage",
                "high",
                f"The stem names a tool, package, API, database, or provider: {forbidden_name}.",
                "Remove provider/tool names from the stem; describe the scientific input or evidence type generically.",
            )
        )
    if _EXAM_ESSAY.search(text):
        findings.append(
            _finding(
                "exam_essay_style",
                "high",
                "The stem uses exam-essay or claim-support framing.",
                "Rewrite as a natural research question without phrases like 'supports the claim that'.",
            )
        )
    if _PROOF_TASK.search(text):
        findings.append(
            _finding(
                "proof_task_or_assertive_premise",
                "high",
                "The stem asks the respondent to prove or accepts a conclusion as already shown.",
                "Convert the premise into a neutral, testable question.",
            )
        )
    if _PROCEDURAL.search(text):
        findings.append(
            _finding(
                "procedural_scaffolding",
                "high",
                "The stem describes the reasoning procedure instead of asking a scientific question.",
                "Remove procedural phrases and ask the underlying scientific uncertainty directly.",
            )
        )
    if _OVER_GENERIC.search(text):
        findings.append(
            _finding(
                "over_generic_stem",
                "high",
                "The stem is too generic to anchor the intended reasoning path.",
                "Name the selected anchors and a neutral object, condition, or response context.",
            )
        )
    if _ANSWER_LEAKAGE.search(text):
        findings.append(
            _finding(
                "answer_leakage",
                "high",
                "The stem appears to state the answer relation before asking the question.",
                "Remove stated outcomes, directions, and claim-like wording.",
            )
        )

    if str(discipline or "").strip().lower() in {"biology", "test"}:
        biology_hits = _BIOLOGY_TERMS.findall(text)
        unique_hits = {str(hit).lower() for hit in biology_hits}
        if len(unique_hits) >= 3:
            findings.append(
                _finding(
                    "biology_readout_stack",
                    "medium",
                    "The stem stacks several biological readout or category terms.",
                    "Compress the readout list into one or two higher-level biological handles.",
                )
            )
        if _BIOLOGY_DIRECTION.search(text):
            findings.append(
                _finding(
                    "biology_direction_leakage",
                    "high",
                    "The stem leaks the direction or response shape of a biology comparison.",
                    "Keep the biological comparison neutral and let the figures determine the direction or response shape.",
                )
            )
        if len(unique_hits) >= _ANSWER_SHAPE_MIN_HITS and _has_answer_shape_shell(
            text,
            why_object_pattern=_BIOLOGY_WHY_OBJECT,
        ):
            findings.append(
                _finding(
                    "biology_answer_shape_leakage",
                    "high",
                    "The stem bundles several biological readouts or contexts into an implied final biological interpretation.",
                    "Ask about one biological unknown and avoid stacking multiple readouts or response contexts in a way that pre-shapes the answer.",
                )
            )

    if str(discipline or "").strip().lower() == "computer":
        computer_hits = _COMPUTER_TERMS.findall(text)
        unique_hits = {str(hit).lower() for hit in computer_hits}
        if len(unique_hits) >= 3:
            findings.append(
                _finding(
                    "computer_eval_stack",
                    "medium",
                    "The stem stacks several computer evaluation categories, metrics, datasets, or method handles.",
                    "Compress the metric/dataset/method list into one or two higher-level technical handles.",
                )
            )
        if _COMPUTER_DIRECTION.search(text):
            findings.append(
                _finding(
                    "computer_direction_leakage",
                    "high",
                    "The stem leaks the direction or winner-shape of a computer-system comparison.",
                    "Keep the comparison neutral and let the figures determine the direction.",
                )
            )
        if len(unique_hits) >= _ANSWER_SHAPE_MIN_HITS and _has_answer_shape_shell(
            text,
            why_object_pattern=_COMPUTER_WHY_OBJECT,
        ):
            findings.append(
                _finding(
                    "computer_answer_shape_leakage",
                    "high",
                    "The stem shapes the answer by bundling several evaluation categories into an implied final winner/explanation.",
                    "Ask about one technical unknown and avoid listing multiple evaluation categories that pre-shape the answer.",
                )
            )

    if str(discipline or "").strip().lower() == "physics":
        physics_hits = _PHYSICS_TERMS.findall(text)
        unique_hits = {str(hit).lower() for hit in physics_hits}
        if len(unique_hits) >= 4:
            findings.append(
                _finding(
                    "physics_observable_stack",
                    "medium",
                    "The stem stacks several physics observables, regimes, parameters, or measurement handles.",
                    "Compress the observable/regime list into one or two higher-level physics handles.",
                )
            )
        if _PHYSICS_DIRECTION.search(text):
            findings.append(
                _finding(
                    "physics_direction_leakage",
                    "high",
                    "The stem leaks the direction or response shape of a physics comparison.",
                    "Keep the physical comparison neutral and let the figures determine the direction or response shape.",
                )
            )
        if len(unique_hits) >= _ANSWER_SHAPE_MIN_HITS and _has_answer_shape_shell(
            text,
            why_object_pattern=_PHYSICS_WHY_OBJECT,
        ):
            findings.append(
                _finding(
                    "physics_answer_shape_leakage",
                    "high",
                    "The stem bundles several observables or regimes into an implied final physical interpretation.",
                    "Ask about one physical unknown and avoid stacking multiple observables or regimes in a way that pre-shapes the answer.",
                )
            )

    if str(discipline or "").strip().lower() == "chemistry":
        chemistry_hits = _CHEMISTRY_TERMS.findall(text)
        unique_hits = {str(hit).lower() for hit in chemistry_hits}
        if len(unique_hits) >= 4:
            findings.append(
                _finding(
                    "chemistry_readout_stack",
                    "medium",
                    "The stem stacks several chemistry readouts, conditions, compounds, or material handles.",
                    "Compress the readout/condition/material list into one or two higher-level chemistry handles.",
                )
            )
        if _CHEMISTRY_DIRECTION.search(text):
            findings.append(
                _finding(
                    "chemistry_direction_leakage",
                    "high",
                    "The stem leaks the direction or winner-shape of a chemistry comparison.",
                    "Keep the chemical comparison neutral and let the figures determine the direction or winner-shape.",
                )
            )
        if len(unique_hits) >= _ANSWER_SHAPE_MIN_HITS and _has_answer_shape_shell(
            text,
            why_object_pattern=_CHEMISTRY_WHY_OBJECT,
        ):
            findings.append(
                _finding(
                    "chemistry_answer_shape_leakage",
                    "high",
                    "The stem bundles several readouts or conditions into an implied final chemistry explanation.",
                    "Ask about one chemical unknown and avoid listing multiple readouts or conditions that pre-shape the answer.",
                )
            )

    return {
        "findings": findings,
        "has_high_risk": any(item.get("severity") == "high" for item in findings),
        "failed_check_ids": [item["check_id"] for item in findings],
    }


def summarize_hard_check_findings(result: dict[str, Any]) -> list[dict[str, str]]:
    findings = result.get("findings") if isinstance(result, dict) else []
    return [item for item in findings if isinstance(item, dict)]
