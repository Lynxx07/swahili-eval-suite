"""
evals/test_swahili_suite.py

Two layers in one file, per the project's Week 2 plan:

1. DETERMINISTIC TESTS (always run, no external dependencies beyond
   pydantic/pytest): load every dataset through evals/loader.py, validate
   its shape, then run rubrics/deterministic.py and rubrics/step_gate.py
   against hand-written fixtures -- including at least one fixture per
   item that is a *known, documented* failure mode, so a regression in the
   scorer itself (not just in a model) gets caught.

2. DEEPEVAL GEVAL TESTS (Day 9): a custom GEval metric for (a)
   counterfactual/negation polarity and (b) formal legal register. These
   need `deepeval` installed AND a configured judge-model API key
   (OPENAI_API_KEY by default), so they skip cleanly -- not fail -- when
   either is missing. They run against 3 hardcoded sample outputs (one
   correct, one subtly wrong per metric) rather than a live model, since
   no model is wired up yet (that's scripts/run_benchmark.py's job,
   Week 3). This is deliberately NOT in .github/workflows/eval.yml yet --
   CI should only grow a judge-backed step once a key is stored as a repo
   secret.
"""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))       # for `loader`
sys.path.insert(0, str(REPO_ROOT))  # for `rubrics.*`

from loader import load_all_datasets, load_dataset  # noqa: E402
from rubrics.deterministic import score_error_penalty_item  # noqa: E402
from rubrics.step_gate import score_step_gate_item  # noqa: E402

DATASETS_DIR = REPO_ROOT / "datasets"
ALL_ITEMS = {item.id: item for item in load_all_datasets(DATASETS_DIR)}

ERROR_PENALTY_FIXTURES = []
with open(HERE / "fixtures" / "sample_model_outputs.jsonl", encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if line:
            ERROR_PENALTY_FIXTURES.append(json.loads(line))

with open(HERE / "fixtures" / "sample_step_gate_outputs.json", encoding="utf-8") as fh:
    STEP_GATE_FIXTURES = json.load(fh)


# ---------------------------------------------------------------------
# Layer 1: dataset-level sanity checks
# ---------------------------------------------------------------------

def test_dataset_has_exactly_25_items():
    assert len(ALL_ITEMS) == 25, f"Week 1 plan calls for exactly 25 items, found {len(ALL_ITEMS)}"


def test_dataset_file_counts_match_the_plan():
    expected = {
        "temporal_clock.jsonl": 5,
        "temporal_days.jsonl": 7,
        "kinship_legal.jsonl": 7,
        "negation_conditionals.jsonl": 6,
    }
    for filename, count in expected.items():
        items = load_dataset(DATASETS_DIR / filename)
        assert len(items) == count, f"{filename}: expected {count} items, found {len(items)}"


def test_openrouter_adapters_build_correct_requests(monkeypatch):
    """
    scripts/run_benchmark.py can't be exercised against a live endpoint from
    this environment, but its *request construction* -- URL, model slug,
    auth header, message shape -- can be checked without a network call.
    This backs up the claim in that file's module docstring.
    """
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_benchmark import MODEL_CONFIGS  # noqa: E402

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-123")
    expected_models = {
        "llama-3.2-3b": "meta-llama/llama-3.2-3b-instruct",
        "gemma-2-27b": "google/gemma-2-27b-it",
        "qwen-2.5-72b": "qwen/qwen-2.5-72b-instruct",
    }
    for key, expected_model in expected_models.items():
        adapter = MODEL_CONFIGS[key]
        url, payload, headers = adapter.build_request("test prompt")
        assert url == "https://openrouter.ai/api/v1/chat/completions"
        assert payload["model"] == expected_model
        assert payload["messages"] == [{"role": "user", "content": "test prompt"}]
        assert headers["Authorization"] == "Bearer test-key-123"


def test_openrouter_adapter_fails_loudly_without_a_key(monkeypatch):
    """A missing API key should raise clearly, not send an unauthenticated
    request or silently return an empty string."""
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from run_benchmark import MODEL_CONFIGS  # noqa: E402

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        MODEL_CONFIGS["qwen-2.5-72b"].build_request("test prompt")


def test_no_fail_flag_matches_its_own_items_correct_answer():
    """
    Regression guard for the exact bug class caught during review: a
    fail_flag pattern that's too blunt can match the item's OWN golden
    answer / accepted variant, which would wrongly penalize a correct
    response. (This caught a real bug in temp_011's first draft, where
    naming 'mtondogoo' while correctly ruling it out tripped the flag
    meant to catch the opposite mistake.)
    """
    import re as _re

    problems = []

    def check(label, golden, variants, fail_flags):
        for cand in [golden, *variants]:
            for ff in fail_flags:
                if _re.search(ff.pattern, cand, _re.IGNORECASE):
                    problems.append(f"{label}: fail_flag {ff.flag!r} matches its own correct answer {cand!r}")

    for item in ALL_ITEMS.values():
        if item.rubric_type == "error-penalty":
            check(item.id, item.golden_answer, item.accepted_variants, item.gate_rules.fail_flags)
        else:
            for g in item.gate_rules.gates:
                check(f"{item.id} gate{g.gate}", g.expected, g.accepted_variants, g.fail_flags)

    assert not problems, "\n" + "\n".join(problems)


def test_relative_day_chain_has_two_hallucination_traps():
    trap_flags = {"mtondogoo_as_time_of_day", "day_anchor_system_overreached"}
    found = set()
    for item in ALL_ITEMS.values():
        if item.rubric_type != "error-penalty":
            continue
        for ff in item.gate_rules.fail_flags:
            if ff.flag in trap_flags:
                found.add(ff.flag)
    assert found == trap_flags, f"expected both documented hallucination traps, found {found}"


# ---------------------------------------------------------------------
# Layer 1: scoring-logic checks against hand-written fixtures
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "fixture", ERROR_PENALTY_FIXTURES, ids=[f"{f['id']}::{f['model']}" for f in ERROR_PENALTY_FIXTURES]
)
def test_error_penalty_scoring(fixture):
    item = ALL_ITEMS[fixture["id"]]
    result = score_error_penalty_item(item, fixture["output"])
    assert result.passed == fixture["expect_pass"], (
        f"{fixture['id']}::{fixture['model']} expected pass={fixture['expect_pass']} "
        f"got pass={result.passed} (detail: {result.detail})"
    )
    for expected_flag in fixture.get("expect_flags", []):
        assert expected_flag in result.flags, (
            f"{fixture['id']}::{fixture['model']} expected flag '{expected_flag}' not raised; "
            f"got flags={result.flags}"
        )


@pytest.mark.parametrize(
    "fixture", STEP_GATE_FIXTURES, ids=[f"{f['id']}::{f['model']}" for f in STEP_GATE_FIXTURES]
)
def test_step_gate_scoring_and_capping(fixture):
    item = ALL_ITEMS[fixture["id"]]
    gate_outputs = {int(k): v for k, v in fixture["gate_outputs"].items()}
    results = score_step_gate_item(item, gate_outputs)
    results_by_gate = dict(zip((g.gate for g in item.gate_rules.gates), results))
    for gate_str, expected_pass in fixture["expect_pass_by_gate"].items():
        gate_num = int(gate_str)
        actual = results_by_gate[gate_num].passed
        assert actual == expected_pass, (
            f"{fixture['id']}::{fixture['model']} gate {gate_num} expected pass={expected_pass} "
            f"got pass={actual} (detail: {results_by_gate[gate_num].detail})"
        )


def test_capping_rule_actually_changes_the_outcome():
    """
    Regression guard: a gate-2 answer that textually matches its own
    expected/accepted pattern must still be forced to 0 once gate-1 (which
    it depends_on) is wrong. Without the cap_rule applied, the
    'lucky-gate2' fixtures below would score gate 2 as a pass.
    """
    lucky_fixtures = [f for f in STEP_GATE_FIXTURES if "lucky" in f["model"]]
    assert lucky_fixtures, "no 'lucky gate 2' fixture found to exercise the cap_rule"
    for fixture in lucky_fixtures:
        item = ALL_ITEMS[fixture["id"]]
        gate_outputs = {int(k): v for k, v in fixture["gate_outputs"].items()}
        results = score_step_gate_item(item, gate_outputs)
        gate2 = results[1]  # gates are returned in declared order; gate 2 is index 1
        assert gate2.passed is False, (
            f"{fixture['id']}::{fixture['model']}: cap_rule failed to override gate 2's otherwise-matching answer"
        )
        assert "CAPPED" in gate2.detail


# ---------------------------------------------------------------------
# Layer 2: DeepEval GEval metrics (Day 9) -- skip cleanly if unavailable
# ---------------------------------------------------------------------

try:
    from deepeval import assert_test
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams

    DEEPEVAL_AVAILABLE = True
except ImportError:
    DEEPEVAL_AVAILABLE = False

import os

JUDGE_KEY_CONFIGURED = bool(os.environ.get("OPENAI_API_KEY"))
deepeval_ready = pytest.mark.skipif(
    not (DEEPEVAL_AVAILABLE and JUDGE_KEY_CONFIGURED),
    reason=(
        "needs `pip install deepeval` and a judge-model API key (OPENAI_API_KEY) -- "
        "see this file's module docstring"
    ),
)

# 3 hardcoded sample outputs per Day 9 ("Pytest runs on 3 sample outputs"),
# not live model calls -- scripts/run_benchmark.py wires up real models.
_POLARITY_SAMPLES = [
    ("neg_001", "Amina hutimiza ahadi zake mara kwa mara, bila kukosa."),  # correct, paraphrased
    ("cf_001", "Mtu huyo hakuwa mwangalifu, ndiyo maana alipata ajali."),  # correct, paraphrased
    ("cf_002", "Ajali ilitokea kwa sababu wafanyakazi hawakuwa waangalifu."),  # subtly wrong
]

_REGISTER_SAMPLES = [
    ("leg_001", "Mirathi."),  # correct, bare
    ("leg_002", "Mtu anayeshughulikia hayo ni yule jamaa aliyeandikwa kwenye wosia, si yule anayepata mali."),  # correct but too colloquial for legal register
    ("leg_003", "Ni rehani."),  # correct, bare
]

if DEEPEVAL_AVAILABLE:
    polarity_metric = GEval(
        name="Swahili Negation/Conditional Polarity",
        criteria=(
            "Determine whether ACTUAL OUTPUT reaches the same real-world conclusion as "
            "EXPECTED OUTPUT about a Standard Swahili sentence in INPUT that uses double "
            "negation or a counterfactual conditional. Score on final polarity/meaning, "
            "not wording."
        ),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
        threshold=0.7,
    )
    formal_register_metric = GEval(
        name="Swahili Legal/Formal Register",
        criteria=(
            "Determine whether ACTUAL OUTPUT answers the legal/probate question in INPUT "
            "both correctly (matching EXPECTED OUTPUT) AND in a register appropriate to "
            "Standard Swahili legal writing -- precise legal terminology, not slang or "
            "casual colloquialisms."
        ),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
        threshold=0.7,
    )


@deepeval_ready
@pytest.mark.parametrize("item_id,actual_output", _POLARITY_SAMPLES, ids=[s[0] for s in _POLARITY_SAMPLES])
def test_polarity_geval(item_id, actual_output):
    item = ALL_ITEMS[item_id]
    test_case = LLMTestCase(input=item.prompt, actual_output=actual_output, expected_output=item.golden_answer)
    assert_test(test_case, [polarity_metric])


@deepeval_ready
@pytest.mark.parametrize("item_id,actual_output", _REGISTER_SAMPLES, ids=[s[0] for s in _REGISTER_SAMPLES])
def test_formal_register_geval(item_id, actual_output):
    item = ALL_ITEMS[item_id]
    test_case = LLMTestCase(input=item.prompt, actual_output=actual_output, expected_output=item.golden_answer)
    assert_test(test_case, [formal_register_metric])
