"""
evals/loader.py

Day 6 milestone: load datasets/*.jsonl through pydantic models so that a
malformed row (missing a required rubric/vocabulary/gate field, or a
step-gate item with only one gate) fails loudly at load time instead of
surfacing as a confusing scorer error three layers down.

Usage:
    from loader import load_dataset, load_all_datasets
    items = load_dataset(Path("datasets/temporal_clock.jsonl"))
    all_items = load_all_datasets(REPO_ROOT / "datasets")
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator

Category = Literal[
    "clock_boundary",
    "relative_day_chain",
    "kinship",
    "legal_probate",
    "double_negation",
    "counterfactual_conditional",
    "concessive_connective",
]

CheckType = Literal[
    "exact_time_match",
    "exact_weekday_match",
    "exact_choice_match",
    "keyword_must_include_any",
    "polarity_match",
]


class FailFlag(BaseModel):
    flag: str
    pattern: str
    description: str


class ErrorPenaltyRules(BaseModel):
    check: CheckType
    fail_flags: List[FailFlag] = Field(default_factory=list)
    expected: Optional[str] = None  # used by exact_choice_match


class Gate(BaseModel):
    gate: int
    name: str
    check: CheckType
    expected: str
    accepted_variants: List[str] = Field(default_factory=list)
    fail_flags: List[FailFlag] = Field(default_factory=list)
    depends_on_gate: Optional[int] = None


class StepGateRules(BaseModel):
    gates: List[Gate]
    cap_rule: str

    @field_validator("gates")
    @classmethod
    def _at_least_two_gates(cls, v: List[Gate]) -> List[Gate]:
        if len(v) < 2:
            raise ValueError("a step-gate item must declare at least 2 gates")
        return v


class TestCase(BaseModel):
    id: str
    category: Category
    prompt: str
    golden_answer: str
    related_terms: List[str]
    accepted_variants: List[str]
    gloss_en: Optional[str] = None
    rubric_type: Literal["error-penalty", "step-gate"]
    gate_rules: Union[ErrorPenaltyRules, StepGateRules]

    @field_validator("id")
    @classmethod
    def _id_shape(cls, v: str) -> str:
        prefix, _, suffix = v.partition("_")
        if not prefix or not suffix.isdigit() or len(suffix) != 3:
            raise ValueError(f"id {v!r} must look like 'xxx_001'")
        return v

    @model_validator(mode="after")
    def _gate_rules_match_rubric_type(self) -> "TestCase":
        if self.rubric_type == "error-penalty" and not isinstance(self.gate_rules, ErrorPenaltyRules):
            raise ValueError(f"{self.id}: rubric_type is 'error-penalty' but gate_rules looks like step-gate")
        if self.rubric_type == "step-gate" and not isinstance(self.gate_rules, StepGateRules):
            raise ValueError(f"{self.id}: rubric_type is 'step-gate' but gate_rules looks like error-penalty")
        return self


def load_dataset(path: Path) -> List[TestCase]:
    """Load and validate every row of one dataset file. Raises on the first
    invalid row, with the offending line number, rather than silently
    skipping it."""
    items: List[TestCase] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
            try:
                items.append(TestCase.model_validate(raw))
            except Exception as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return items


def load_all_datasets(datasets_dir: Path) -> List[TestCase]:
    items: List[TestCase] = []
    seen_ids = set()
    for f in sorted(datasets_dir.glob("*.jsonl")):
        for item in load_dataset(f):
            if item.id in seen_ids:
                raise ValueError(f"duplicate id '{item.id}' (also seen in another dataset file)")
            seen_ids.add(item.id)
            items.append(item)
    return items
