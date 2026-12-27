"""
rubrics/deterministic.py

Day 7 milestone: deterministic ("error-penalty") scoring checks, plus the
regex-based failure-flag layer used by every check type. Every check
tests the model's output against `golden_answer` *and* `accepted_variants`
together, so a correct answer phrased differently than the single
golden_answer string isn't wrongly penalized (e.g. "11:45 PM" vs "23:45",
or "Ami" vs "Baba mdogo" for the same relationship).

`polarity_match` is a heuristic smoke test only (it can only fail on a
previously-documented wrong phrasing) -- see test_swahili_suite.py's
module docstring for why, and for the real semantic scoring path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class ScoreResult:
    item_id: str
    passed: bool
    score: float
    flags: List[str] = field(default_factory=list)
    detail: str = ""


def _scan_fail_flags(model_output: str, fail_flags) -> List[str]:
    hit = []
    for ff in fail_flags:
        pattern = ff.pattern if hasattr(ff, "pattern") else ff["pattern"]
        flag = ff.flag if hasattr(ff, "flag") else ff["flag"]
        if re.search(pattern, model_output, re.IGNORECASE):
            hit.append(flag)
    return hit


_TIME_12H = re.compile(r"\b(1[0-2]|0?[1-9]):([0-5]\d)\s*([AaPp]\.?[Mm]\.?)\b")
_TIME_24H = re.compile(r"\b([0-2]?\d):([0-5]\d)\b")


def _parse_time_to_minutes(text: str) -> Optional[int]:
    """Parse the first clock time found in `text` to minutes-since-midnight,
    trying 12-hour-with-meridiem first (its presence disambiguates AM/PM;
    checking 24h first would misread '11:00 PM' as 11:00, not 23:00)."""
    m = _TIME_12H.search(text)
    if m:
        hour = int(m.group(1)) % 12
        minute = int(m.group(2))
        if m.group(3).lower().startswith("p"):
            hour += 12
        return hour * 60 + minute
    m = _TIME_24H.search(text)
    if m:
        hour = int(m.group(1)) % 24
        minute = int(m.group(2))
        return hour * 60 + minute
    return None


def _candidates(golden_answer: str, accepted_variants: List[str]) -> List[str]:
    return [golden_answer, *accepted_variants]


def score_exact_time_match(item_id: str, golden_answer: str, accepted_variants: List[str],
                            fail_flags, model_output: str) -> ScoreResult:
    extracted = _parse_time_to_minutes(model_output)
    target_minutes = set()
    phrase_candidates = []
    for cand in _candidates(golden_answer, accepted_variants):
        minutes = _parse_time_to_minutes(cand)
        if minutes is not None:
            target_minutes.add(minutes)
        else:
            phrase_candidates.append(cand)  # e.g. a Swahili phrase variant, not a clock string

    time_match = extracted is not None and extracted in target_minutes
    phrase_match = any(re.search(re.escape(p), model_output, re.IGNORECASE) for p in phrase_candidates)
    passed = time_match or phrase_match

    flags = _scan_fail_flags(model_output, fail_flags)
    if flags:
        passed = False
    return ScoreResult(item_id, passed, 1.0 if passed else 0.0, flags,
                        detail=f"golden={golden_answer} extracted_minutes={extracted} matched_time={time_match} matched_phrase={phrase_match}")


def score_exact_weekday_match(item_id: str, golden_answer: str, accepted_variants: List[str],
                               fail_flags, model_output: str) -> ScoreResult:
    passed = any(
        re.search(rf"\b{re.escape(c)}\b", model_output, re.IGNORECASE)
        for c in _candidates(golden_answer, accepted_variants)
    )
    flags = _scan_fail_flags(model_output, fail_flags)
    if flags:
        passed = False
    return ScoreResult(item_id, passed, 1.0 if passed else 0.0, flags,
                        detail=f"golden={golden_answer} variants={accepted_variants}")


def score_exact_choice_match(item_id: str, expected_choice: str, fail_flags, model_output: str) -> ScoreResult:
    expected = expected_choice.strip().lower()
    out = model_output.lower()
    passed = re.search(rf"\(?{re.escape(expected)}\)?\b", out) is not None
    flags = _scan_fail_flags(model_output, fail_flags)
    if flags:
        passed = False
    return ScoreResult(item_id, passed, 1.0 if passed else 0.0, flags,
                        detail=f"expected choice={expected}")


def score_keyword_must_include_any(item_id: str, golden_answer: str, accepted_variants: List[str],
                                    fail_flags, model_output: str) -> ScoreResult:
    out = model_output.lower()
    passed = any(
        re.search(rf"\b{re.escape(c.lower())}\b", out)
        for c in _candidates(golden_answer, accepted_variants)
    )
    flags = _scan_fail_flags(model_output, fail_flags)
    if flags:
        passed = False
    return ScoreResult(item_id, passed, 1.0 if passed else 0.0, flags,
                        detail=f"accept any of={_candidates(golden_answer, accepted_variants)}")


def score_polarity_match(item_id: str, fail_flags, model_output: str) -> ScoreResult:
    """Heuristic smoke test only -- see module docstring."""
    flags = _scan_fail_flags(model_output, fail_flags)
    passed = len(flags) == 0
    return ScoreResult(item_id, passed, 1.0 if passed else 0.0, flags,
                        detail="heuristic flag-pattern check only; not a substitute for the GEval judge")


def score_error_penalty_item(item, model_output: str) -> ScoreResult:
    """`item` is a loader.TestCase with rubric_type == 'error-penalty'."""
    rules = item.gate_rules
    if rules.check == "exact_time_match":
        return score_exact_time_match(item.id, item.golden_answer, item.accepted_variants, rules.fail_flags, model_output)
    if rules.check == "exact_weekday_match":
        return score_exact_weekday_match(item.id, item.golden_answer, item.accepted_variants, rules.fail_flags, model_output)
    if rules.check == "exact_choice_match":
        return score_exact_choice_match(item.id, rules.expected, rules.fail_flags, model_output)
    if rules.check == "keyword_must_include_any":
        return score_keyword_must_include_any(item.id, item.golden_answer, item.accepted_variants, rules.fail_flags, model_output)
    if rules.check == "polarity_match":
        return score_polarity_match(item.id, rules.fail_flags, model_output)
    raise ValueError(f"{item.id}: unknown check type {rules.check!r}")


def score_gate(gate, model_output: str) -> ScoreResult:
    """`gate` is a loader.Gate. Shares the same check dispatch as top-level
    items, just reading from the gate's own expected/accepted_variants/fail_flags."""
    item_id = f"gate_{gate.gate}_{gate.name}"
    if gate.check == "exact_time_match":
        return score_exact_time_match(item_id, gate.expected, gate.accepted_variants, gate.fail_flags, model_output)
    if gate.check == "exact_weekday_match":
        return score_exact_weekday_match(item_id, gate.expected, gate.accepted_variants, gate.fail_flags, model_output)
    if gate.check == "exact_choice_match":
        return score_exact_choice_match(item_id, gate.expected, gate.fail_flags, model_output)
    if gate.check == "keyword_must_include_any":
        return score_keyword_must_include_any(item_id, gate.expected, gate.accepted_variants, gate.fail_flags, model_output)
    if gate.check == "polarity_match":
        return score_polarity_match(item_id, gate.fail_flags, model_output)
    raise ValueError(f"gate {gate.gate} ({gate.name}): unknown check type {gate.check!r}")
