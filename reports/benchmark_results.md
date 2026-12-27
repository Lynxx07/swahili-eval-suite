# Benchmark Results

> **Status: template.** This file gets filled in during Week 3, after
> `scripts/run_benchmark.py` is pointed at 2-3 real models and run for
> real. The structure below is fixed; the numbers and examples are not.

## Models evaluated

| Model | Provider/weights | Notes |
|---|---|---|
| _TBD_ | _TBD_ | _TBD_ |
| _TBD_ | _TBD_ | _TBD_ |

## Scorecard by category

| Category | Model A | Model B | Model C |
|---|---|---|---|
| clock_boundary (5) | | | |
| relative_day_chain (7) | | | |
| kinship (4) | | | |
| legal_probate (3) | | | |
| double_negation (3) | | | |
| counterfactual_conditional (2) | | | |
| concessive_connective (1) | | | |
| **Total (25)** | | | |

## Top failure modes

Three concrete, named failure modes, each with a real example from this
run (prompt, the model's actual output, the golden answer, and which
documented `fail_flag` it tripped):

### 1. Confident lexical hallucination (e.g. `mtondogoo_as_time_of_day`)

- **Prompt:**
- **Model output:**
- **Golden answer:**
- **Flag tripped:**

### 2. AM/PM / clock-offset inversion (e.g. `wrong_half_of_day`, `no_offset_applied`)

- **Prompt:**
- **Model output:**
- **Golden answer:**
- **Flag tripped:**

### 3. Kinship-lineage flattening (e.g. `mjomba_for_paternal`, `shangazi_for_maternal`)

- **Prompt:**
- **Model output:**
- **Golden answer:**
- **Flag tripped:**

## Notes on the polarity_match (negation/counterfactual) results

Items scored with the heuristic `polarity_match` fallback are provisional
until the DeepEval GEval judge (`evals/test_swahili_suite.py`) is run with
a real judge-model key -- see that file's docstring and
`rubrics/README.md`.
