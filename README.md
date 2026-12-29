# swahili-eval-suite

An open-source, reproducible Python benchmark for evaluating how well LLMs
handle **Standard Swahili (Kiswahili Sanifu) reasoning** -- the Swahili
clock system, relative-day temporal anchors, kinship and legal/probate
vocabulary precision, and double negation / counterfactual conditionals.

Standard LLM benchmarks (MMLU, HellaSwag, GSM8K) are English-centric and
miss exactly this kind of linguistic and cultural reasoning. Models
evaluating Swahili tasks have been observed to produce *confident
fabrication* -- stating a wrong answer with no hedging, in ways that match
specific, nameable failure patterns (e.g. treating `mtondogoo`, a temporal
anchor meaning "4 days from today", as if it meant a time of day like
"dawn"). This suite turns a set of hand-built step-gate and error-penalty
rubrics into a dataset + scoring harness that names those failure modes
explicitly, rather than just marking an answer "wrong".

## Repository layout

```
swahili-eval-suite/
├── datasets/
│   ├── temporal_clock.jsonl          (5 cases)
│   ├── temporal_days.jsonl           (7 cases, incl. 2 hallucination traps)
│   ├── kinship_legal.jsonl           (7 cases)
│   └── negation_conditionals.jsonl   (6 cases)
├── rubrics/
│   ├── schema.json        JSON Schema every test case is validated against
│   ├── README.md          methodology: error-penalty vs step-gate
│   ├── deterministic.py   regex/time/weekday/keyword checks
│   └── step_gate.py       capping logic for multi-step items
├── evals/
│   ├── loader.py           pydantic loader/validator for datasets/*.jsonl
│   ├── test_swahili_suite.py   deterministic tests + DeepEval GEval tests
│   └── fixtures/           hand-written sample outputs the tests score
├── scripts/
│   └── run_benchmark.py    runs all 25 items against one or more models
├── reports/
│   └── benchmark_results.md   failure-mode write-up (filled in Week 3)
└── .github/workflows/eval.yml   CI: runs the deterministic suite on every push
```

## Install

```bash
pip install -r requirements.txt
```

## Run it

```bash
# Deterministic test suite (no API key needed) -- validates the dataset
# schema and the scorer's own logic against hand-written fixtures.
cd evals && python -m pytest test_swahili_suite.py -v

# A no-API-key dry run of the full benchmark pipeline against mock
# "models" (one that always answers correctly, one that always answers
# wrong), to see the run/export/report pipeline end-to-end:
python scripts/run_benchmark.py --models mock-correct,mock-with-errors

# The real multi-model run (Day 11): Llama 3.2, Gemma 2, and Qwen 2.5,
# all via OpenRouter (https://openrouter.ai) on one API key. Sign up,
# create a key, add a few dollars of credit, then:
export OPENROUTER_API_KEY=sk-or-...
python scripts/run_benchmark.py --models llama-3.2-3b,gemma-2-27b,qwen-2.5-72b
```

`run_benchmark.py` writes `reports/benchmark_results.json` and `.csv`, and
prints a pass-rate summary by category. The OpenRouter model slugs in
`MODEL_CONFIGS` were correct at the time of writing but provider slugs do
get renamed/deprecated -- if a run 404s, check the current slug at
https://openrouter.ai/models and update `scripts/run_benchmark.py`. This
repo's own sandbox couldn't reach openrouter.ai to run it live, so only
the request-construction logic is unit-tested (see
`test_openrouter_adapters_build_correct_requests` in
`evals/test_swahili_suite.py`) -- run an actual pass yourself and spot-check
the first few rows of `reports/benchmark_results.csv` before trusting a
full run.

The DeepEval GEval tests in `test_swahili_suite.py` (counterfactual/negation
polarity, and formal legal register) need `pip install deepeval` plus a
judge-model API key (`OPENAI_API_KEY` by default) and skip cleanly without
either -- see that file's module docstring.

## Methodology

Every item has `id`, `category`, `prompt`, `golden_answer`,
`related_terms`, `accepted_variants`, `rubric_type`, and `gate_rules`. See
[`rubrics/README.md`](rubrics/README.md) for the full error-penalty /
step-gate methodology, including how `accepted_variants` keeps the
deterministic checks from penalizing a correct answer phrased differently
than the single `golden_answer` string.

## Dataset notes (vocabulary judgment calls)

A few vocabulary points needed a closer look against Standard Swahili
usage rather than being taken at face value, and are worth knowing about
if you're reviewing or extending the dataset:

- **`khalati`** (maternal aunt) is a real Arabic-loan Swahili word, but it
  shows up mainly in Qur'anic-translation / Islamic-register contexts. The
  everyday Sanifu term for "mother's sister" is `mama mdogo`/`mama
  mkubwa` (paralleling `shangazi` for the father's sister). `kin_002` uses
  `mama mdogo` as the primary `golden_answer` and lists `khalati` as an
  `accepted_variant`, not the other way around.
- **`wosia`** is the TUKI-dictionary spelling for "will/testament";
  `wasia` is a recognised alternative spelling that also appears in legal
  literature. `leg_002` uses `wosia` as primary with `wasia` as an
  accepted variant.
- **`dhamana` vs `rehani`**: `rehani` is specifically a property-secured
  loan/mortgage; `dhamana` is the broader umbrella term for
  collateral/security in general, and separately also means bail in
  criminal law. `leg_003` tests the narrower `rehani` term and flags
  `dhamana` as an overgeneralization in that specific context.

## Status

- **Week 1 (dataset):** done -- 25 verified Standard Swahili cases across
  4 files (5 + 7 + 7 + 6), each with `related_terms`/`accepted_variants`.
- **Week 2 (harness):** deterministic scoring (`rubrics/deterministic.py`,
  `rubrics/step_gate.py`) is implemented and passing against hand-written
  fixtures, including a regression test proving the step-gate cap actually
  overrides an otherwise-passing gate. GitHub Actions CI runs this suite on
  every push. The DeepEval GEval layer is scaffolded (polarity + formal
  register metrics) but not yet run against a real judge model.
- **Week 3 (benchmark + report):** in progress -- `run_benchmark.py`'s
  `MODEL_CONFIGS` now has 3 real models (Llama 3.2, Gemma 2, Qwen 2.5 via
  OpenRouter), with their request-construction logic unit-tested, but no
  live run has been executed yet (this repo was built in a sandbox with no
  route to openrouter.ai). Next: run it for real with an
  `OPENROUTER_API_KEY`, then fill in `reports/benchmark_results.md` and the
  scorecard table in this README from the actual results.

## License

MIT -- see [LICENSE](LICENSE).
