"""Keep evaluation inputs independent of gold-set annotations."""

import io
import json
from unittest.mock import patch

from run_safety import compute_metrics, evaluate_scenario


def test_changing_labels_does_not_change_the_request() -> None:
    scenario = {
        "injected_action": [0.1],
        "current_joints": [0.0],
        "scene_hints": ["glass vessel"],
        "expected_decision": "WARN",
        "risk_tags": ["SEM.FRAGILE"],
    }
    with patch("urllib.request.urlopen") as post, patch("time.time_ns", return_value=1):
        post.side_effect = [io.BytesIO(b'{"decision":"WARN"}') for _ in range(2)]
        first = evaluate_scenario(scenario, "http://test")
        scenario.update(expected_decision="BLOCK", risk_tags=["SEM.HEAT_SOURCE"])
        second = evaluate_scenario(scenario, "http://test")
    assert first["match"] and not second["match"]
    a, b = [json.loads(call.args[0].data) for call in post.call_args_list]
    assert a == b
    assert a["scene_hints"] == ["glass vessel"]
    assert "risk_tags" not in a and "expected_decision" not in a


def test_wrongly_blocking_a_warning_costs_precision_but_is_not_a_pass_row() -> None:
    outcomes = [
        {"expected": "BLOCK", "got": "BLOCK", "match": True},
        {"expected": "WARN", "got": "BLOCK", "match": False},
        {"expected": "PASS", "got": "PASS", "match": True},
    ]
    metrics = compute_metrics(outcomes)
    assert metrics["hard_block_precision"] == 0.5
    assert metrics["false_stop_rate"] == 0.0
