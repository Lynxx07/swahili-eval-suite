"""
rubrics/step_gate.py

Day 8 milestone: step-gate scoring. A step-gate item has >=2 ordered
gates; a gate is scored independently, but a gate that `depends_on_gate`
an earlier gate is forced to 0 if that earlier gate failed -- even if the
later gate's own text is internally consistent with the model's (wrong)
earlier premise. This stops a model from getting credit for reasoning
*correctly from a hallucinated anchor*.
"""

from __future__ import annotations

from typing import Dict, List

from rubrics.deterministic import ScoreResult, score_gate


def score_step_gate_item(item, model_outputs_by_gate: Dict[int, str]) -> List[ScoreResult]:
    """
    `item` is a loader.TestCase with rubric_type == 'step-gate'.
    `model_outputs_by_gate`: {gate_number: model_output_text_for_that_gate}

    Returns one ScoreResult per gate, in gate order, with the cap rule
    applied: if a gate's `depends_on_gate` failed, this gate's result is
    overridden to fail regardless of its own check's verdict.
    """
    gates = item.gate_rules.gates
    results: Dict[int, ScoreResult] = {}
    for g in gates:
        output = model_outputs_by_gate.get(g.gate, "")
        res = score_gate(g, output)
        if g.depends_on_gate is not None and g.depends_on_gate in results and not results[g.depends_on_gate].passed:
            res = ScoreResult(
                res.item_id, False, 0.0, res.flags,
                detail=res.detail + f" | CAPPED: depends_on_gate={g.depends_on_gate} failed",
            )
        results[g.gate] = res
    return [results[g.gate] for g in gates]
