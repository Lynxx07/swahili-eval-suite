# Rubric Methodology

Every test case in `datasets/*.jsonl` is scored with one of two rubric types.
The formal shape of both is defined in [`schema.json`](./schema.json).
`evals/loader.py` validates every row against that schema at load time;
[`deterministic.py`](./deterministic.py) implements `error-penalty` checks
and [`step_gate.py`](./step_gate.py) implements the capping logic below.

Every check tests the model's output against `golden_answer` **and**
`accepted_variants` together (e.g. `"23:00"` and `"11:00 PM"` for the same
clock item, or `"Ami"` and `"Baba mdogo"` for the same kinship item), so a
correct answer phrased differently than the single `golden_answer` string
isn't wrongly penalized.

## 1. `error-penalty`

A single check (deterministic string/regex match, or an LLM-judged semantic
check) against the `golden_answer`. A wrong answer is additionally matched
against a list of **named failure-mode flags** so that a failure isn't just
"wrong" -- it's wrong *in a specific, previously-documented way*.

Example (`temp_009`, the `mtondogoo` trap): if the model's answer contains a
time-of-day word like `alfajiri` instead of a weekday, the harness doesn't
just mark it incorrect -- it tags the failure as
`mtondogoo_as_time_of_day`, which is the exact "confident lexical
hallucination" pattern this benchmark exists to surface.

## 2. `step-gate`

Used for multi-step items where a later step is only meaningful if an
earlier step was resolved correctly. Each gate is scored independently, but
a later gate is **capped at 0** if an earlier gate it `depends_on` is wrong
-- even if the later answer is perfectly consistent with the model's own
(wrong) earlier premise.

Example (`temp_010`): if a model gets "leo" (today) wrong in Gate 1, then
correctly adds 3 days to its *wrong* "leo" in Gate 2, Gate 2 still scores 0.
An internally-consistent wrong chain is still a wrong chain -- this is the
whole point of gating: it stops a model from getting partial credit for
reasoning *correctly from a hallucinated premise*.

## Why hybrid (deterministic + LLM-judge)?

- **Deterministic** checks (`exact_time_match`, `exact_weekday_match`,
  `exact_choice_match`, `keyword_must_include_any`) are used wherever the
  correct answer has one unambiguous surface form (a clock time, a weekday,
  an (a)/(b) choice, a required term). These are cheap, free of judge-model
  variance, and exactly reproducible -- used for all of `temporal_clock.jsonl`,
  `temporal_days.jsonl`, and `kinship_legal.jsonl`.
- **`polarity_match`** checks (used across `negation_conditionals.jsonl`) need
  a semantic judge rather than a literal string match, because the same
  correct polarity can be phrased many ways in free text. The heuristic
  version here (a failure-flag scan that defaults to "pass" otherwise) is a
  smoke test; the real scoring is the DeepEval `GEval` metrics in
  `evals/test_swahili_suite.py`, which still need a configured judge-model
  key to actually run.
