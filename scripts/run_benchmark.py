#!/usr/bin/env python3
"""
scripts/run_benchmark.py

Day 11-12 driver: run all 25 dataset items against one or more models,
score with rubrics/deterministic.py + rubrics/step_gate.py, and export a
CSV/JSON report to reports/.

Usage:
    python scripts/run_benchmark.py --models mock-correct,mock-with-errors
    python scripts/run_benchmark.py --models qwen2.5-72b --out reports/

Model adapters are pluggable:
  - MockAdapter: returns the golden_answer verbatim, or (with
    inject_errors=True) a generic wrong answer -- exercises this script's
    run/export pipeline without spending API calls. It is a crude
    stand-in, not a realistic model simulator; the scorer's actual
    failure-mode-flag detection is already verified against hand-written
    fixtures in evals/test_swahili_suite.py.
  - OpenAICompatibleAdapter: calls any OpenAI-chat-completions-compatible
    HTTP endpoint (OpenAI, Groq, Together, a local Ollama server with its
    OpenAI-compatible shim, etc.) via an env-var-configured API key.

Which 2-3 real models to benchmark (Llama 3.2 / Gemma 2 / Qwen 2.5 / a
frontier API model, per the project plan) is a Day 11 decision -- add real
OpenAICompatibleAdapter entries to MODEL_CONFIGS below once chosen, then
point --models at their keys. This file has NOT been run against a real
API endpoint; only the MockAdapter path has been verified.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "evals"))
sys.path.insert(0, str(REPO_ROOT))

from loader import load_all_datasets  # noqa: E402
from rubrics.deterministic import score_error_penalty_item  # noqa: E402
from rubrics.step_gate import score_step_gate_item  # noqa: E402


class ModelAdapter(ABC):
    name: str

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Return the model's raw text response to a single prompt."""


class MockAdapter(ModelAdapter):
    """No network call. See module docstring for what this is (and isn't) good for."""

    def __init__(self, name: str, inject_errors: bool = False):
        self.name = name
        self.inject_errors = inject_errors

    def generate_for_text(self, golden_text: str) -> str:
        if self.inject_errors:
            return "(simulated wrong answer for --inject-errors demo run)"
        return golden_text

    def generate(self, prompt: str) -> str:  # pragma: no cover
        raise NotImplementedError("MockAdapter is driven per-item; see generate_for_text")


class OpenAICompatibleAdapter(ModelAdapter):
    """Calls any OpenAI-chat-completions-compatible HTTP endpoint."""

    def __init__(self, name: str, base_url: str, api_key_env: str, model: str):
        self.name = name
        self.base_url = base_url
        self.api_key_env = api_key_env
        self.model = model

    def generate(self, prompt: str) -> str:
        import urllib.request

        api_key = os.environ.get(self.api_key_env, "")
        if not api_key:
            raise RuntimeError(f"Set ${self.api_key_env} before benchmarking '{self.name}'")
        payload = json.dumps(
            {"model": self.model, "messages": [{"role": "user", "content": prompt}], "temperature": 0}
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"]


# Add real models here once Day 11 picks them. Each key is what --models expects.
MODEL_CONFIGS: Dict[str, ModelAdapter] = {
    "mock-correct": MockAdapter("mock-correct", inject_errors=False),
    "mock-with-errors": MockAdapter("mock-with-errors", inject_errors=True),
    # "qwen2.5-72b": OpenAICompatibleAdapter(
    #     name="qwen2.5-72b", base_url="https://api.together.xyz/v1",
    #     api_key_env="TOGETHER_API_KEY", model="Qwen/Qwen2.5-72B-Instruct-Turbo",
    # ),
}


def run_item(item, adapter: ModelAdapter) -> List[dict]:
    if item.rubric_type == "error-penalty":
        output = (
            adapter.generate_for_text(item.golden_answer)
            if isinstance(adapter, MockAdapter)
            else adapter.generate(item.prompt)
        )
        result = score_error_penalty_item(item, output)
        return [
            {
                "item_id": item.id,
                "gate": None,
                "check_type": item.gate_rules.check,
                "passed": result.passed,
                "score": result.score,
                "flags": ";".join(result.flags),
                "model_output": output,
            }
        ]

    gates = item.gate_rules.gates
    if isinstance(adapter, MockAdapter):
        gate_outputs = {g.gate: adapter.generate_for_text(g.expected) for g in gates}
    else:
        gate_outputs = {g.gate: adapter.generate(f"{item.prompt} (Gate {g.gate}: {g.name})") for g in gates}
    results = score_step_gate_item(item, gate_outputs)
    return [
        {
            "item_id": item.id,
            "gate": g.gate,
            "check_type": g.check,
            "passed": r.passed,
            "score": r.score,
            "flags": ";".join(r.flags),
            "model_output": gate_outputs.get(g.gate, ""),
        }
        for g, r in zip(gates, results)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="mock-correct", help="Comma-separated keys from MODEL_CONFIGS")
    parser.add_argument("--out", default=str(REPO_ROOT / "reports"), help="Output directory for CSV/JSON results")
    args = parser.parse_args()

    items = load_all_datasets(REPO_ROOT / "datasets")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    model_keys = [m.strip() for m in args.models.split(",")]
    for model_key in model_keys:
        if model_key not in MODEL_CONFIGS:
            raise SystemExit(f"Unknown model key '{model_key}'. Known: {list(MODEL_CONFIGS)}")
        adapter = MODEL_CONFIGS[model_key]
        for item in items:
            for row in run_item(item, adapter):
                row["model"] = model_key
                row["category"] = item.category
                all_rows.append(row)

    json_path = out_dir / "benchmark_results.json"
    csv_path = out_dir / "benchmark_results.csv"

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(all_rows, fh, ensure_ascii=False, indent=2)

    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["model", "category", "item_id", "gate", "check_type", "passed", "score", "flags", "model_output"],
        )
        writer.writeheader()
        writer.writerows(all_rows)

    for model_key in model_keys:
        rows = [r for r in all_rows if r["model"] == model_key]
        passed = sum(1 for r in rows if r["passed"])
        print(f"{model_key}: {passed}/{len(rows)} scored rows passed ({passed / len(rows):.1%})")

        # Per-category breakdown -- Day 12 asks for a "summary CSV/JSON table by category"
        by_cat: Dict[str, List[dict]] = {}
        for r in rows:
            by_cat.setdefault(r["category"], []).append(r)
        for cat, cat_rows in sorted(by_cat.items()):
            cat_passed = sum(1 for r in cat_rows if r["passed"])
            print(f"    {cat}: {cat_passed}/{len(cat_rows)}")

        heuristic_rows = [r for r in rows if r["check_type"] == "polarity_match"]
        if heuristic_rows:
            h_passed = sum(1 for r in heuristic_rows if r["passed"])
            print(
                f"  NOTE: {len(heuristic_rows)} of those rows used the heuristic polarity_match "
                f"fallback ({h_passed}/{len(heuristic_rows)} passed) -- it only fails on "
                "previously-documented wrong phrasings and defaults to a pass otherwise. Treat "
                "these as provisional until the DeepEval GEval judge in test_swahili_suite.py is "
                "wired up with a real model and a judge-model API key."
            )
    print(f"Wrote {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
