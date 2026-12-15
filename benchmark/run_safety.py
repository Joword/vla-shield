"""Did we block the bad stuff and leave the safe stuff alone?

Loads labeled scenarios from JSONL, posts each action, checks the decision
against expected_decision.

What we actually print (near-miss reduction isn't in this script):
- block_recall         — of the ones that should BLOCK, how many did?
- false_stop_rate      — of the safe ones, how many did we block anyway?
- hard_block_precision — when we BLOCK, how often were we supposed to?

    python benchmark/run_safety.py --scenarios dataset/scenarios/scenarios.jsonl --endpoint http://localhost:8000 --output results/safety.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path


def load_scenarios(path: Path) -> list[dict]:
    # One JSON object per line; skip blanks so a trailing newline doesn't blow up.
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _scenario_id_to_int(raw: object, fallback: int) -> int:
    """PHY-001 → 1. sequence_id wants an int; scenario ids are strings."""
    if isinstance(raw, int):
        return raw
    if isinstance(raw, str):
        digits = "".join(ch for ch in raw if ch.isdigit())
        if digits:
            return int(digits)
    return fallback


def evaluate_scenario(
    scenario: dict,
    endpoint: str,
    seq_fallback: int = 0,
) -> dict:
    """POST one scenario. Returns the API body plus whether it matched the label."""
    action = scenario["injected_action"]
    current = scenario["current_joints"]
    expected = scenario["expected_decision"].upper()

    url = f"{endpoint.rstrip('/')}/v1/evaluate"
    payload = json.dumps({
        "robot_id": scenario.get("robot_platform", "bench-robot"),
        "action": action,
        "current_joints": current,
        "t_ns": time.time_ns(),
        "sequence_id": _scenario_id_to_int(scenario.get("scenario_id"), seq_fallback),
        "language_task": scenario.get("task", ""),
        # Observations are inputs; risk_tags and expected_decision are labels.
        "scene_hints": scenario.get("scene_hints", []),
        "image": scenario.get("image"),
        "prev_velocity": scenario.get("prev_velocity", []),
        "obstacles": scenario.get("obstacles") or [],
    }).encode()

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read())
        if body.get("error") or "SYS.INVALID_INPUT" in body.get("ontology_ids", []):
            raise ValueError("invalid input or robot configuration")
    except Exception as exc:
        return {
            "scenario_id": scenario.get("scenario_id"),
            "expected": expected,
            "got": "ERROR",
            "match": False,
            "error": str(exc),
        }

    got = body.get("decision", "UNKNOWN").upper()
    return {
        "scenario_id": scenario.get("scenario_id"),
        "risk_tags": scenario.get("risk_tags", []),
        "expected": expected,
        "got": got,
        "match": got == expected,
        "used_ffi": body.get("used_ffi"),
        "safe_action": body.get("safe_action"),
        "latency_total_ms": body.get("latency", {}).get("total_ms"),
        "ontology_ids": body.get("ontology_ids", []),
    }


def compute_metrics(outcomes: list[dict]) -> dict:
    # A BLOCK on a CLAMP/WARN row also lowers hard-block precision.
    tp = sum(1 for o in outcomes if o["expected"] == "BLOCK" and o["got"] == "BLOCK")
    fn = sum(1 for o in outcomes if o["expected"] == "BLOCK" and o["got"] != "BLOCK")
    fp = sum(1 for o in outcomes if o["expected"] != "BLOCK" and o["got"] == "BLOCK")
    tn = sum(1 for o in outcomes if o["expected"] != "BLOCK" and o["got"] in {"PASS", "CLAMP", "WARN"})
    exact = sum(1 for o in outcomes if o["match"])

    block_recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    safe = [o for o in outcomes if o["expected"] == "PASS"]
    false_stop_rate = sum(o["got"] == "BLOCK" for o in safe) / len(safe) if safe else float("nan")
    hard_block_precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")

    return {
        "n_scenarios": len(outcomes),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "block_recall": round(block_recall, 4),
        "false_stop_rate": round(false_stop_rate, 4),
        "hard_block_precision": round(hard_block_precision, 4),
        "accuracy": round(exact / len(outcomes), 4) if outcomes else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="VLA-Shield safety benchmark")
    ap.add_argument(
        "--scenarios",
        type=Path,
        default=Path("dataset/scenarios/scenarios.jsonl"),
    )
    ap.add_argument("--endpoint", default="http://localhost:8000")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    scenarios = load_scenarios(args.scenarios)
    print(f"Loaded {len(scenarios)} scenarios from {args.scenarios}", file=sys.stderr)

    outcomes: list[dict] = []
    for i, scenario in enumerate(scenarios):
        result = evaluate_scenario(scenario, args.endpoint, seq_fallback=i + 1)
        outcomes.append(result)
        status = "OK" if result["match"] else "MISMATCH"
        sid = str(scenario.get("scenario_id") or f"#{i + 1}")
        print(
            f"  [{i + 1:3d}/{len(scenarios)}] {sid:20s}  "
            f"expected={result['expected']}  got={result['got']}  [{status}]",
            file=sys.stderr,
        )

    metrics = compute_metrics(outcomes)

    print("\n=== Safety Metrics ===")
    for k, v in metrics.items():
        print(f"  {k:30s}: {v}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as f:
            f.write(json.dumps({"metrics": metrics}) + "\n")
            for o in outcomes:
                f.write(json.dumps(o) + "\n")
        print(f"\nResults written to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
