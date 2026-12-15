"""Hammer the hot path and see where the milliseconds go.

Fires N random actions at /v1/evaluate. Pass --use-ffi to skip HTTP and talk
to the Rust module directly.

    python benchmark/run_latency.py --dof 6 --n-actions 10000 --output results/latency.jsonl

JSONL is one LatencyBreakdown per line, plus action_idx. We print p50/p95/p99
when we're done.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

try:
    import shield_ffi  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover — FFI isn't always built
    shield_ffi = None  # type: ignore[assignment]


def _random_action(dof: int, scale: float = 1.0) -> list[float]:
    return [random.uniform(-scale, scale) for _ in range(dof)]


def _initial_pose(dof: int) -> list[float]:
    # Panda's fourth joint cannot be at zero.
    return [0.0, 0.3, 0.0, -1.5, 0.0, 1.5, 0.0] if dof == 7 else [0.0] * dof


def _percentile(data: list[float], p: float) -> float:
    """p-th percentile, p in 0–100. Empty → nan. We sort a copy, so unsorted input is fine."""
    if not data:
        return float("nan")
    data_sorted = sorted(data)
    k = (len(data_sorted) - 1) * p / 100.0
    f = int(k)
    c = f + 1
    if c >= len(data_sorted):
        return data_sorted[-1]
    return data_sorted[f] + (k - f) * (data_sorted[c] - data_sorted[f])


def run_http(
    endpoint: str,
    dof: int,
    n_actions: int,
    robot_id: str,
    output: Path | None,  # noqa: ARG001 — unused; same shape as run_ffi so callers can swap them
) -> list[dict]:
    """POST /v1/evaluate in a loop and pull latency out of the JSON."""
    url = f"{endpoint.rstrip('/')}/v1/evaluate"
    results: list[dict] = []
    joints = _initial_pose(dof)

    for idx in range(n_actions):
        action = _random_action(dof)
        payload = json.dumps({
            "robot_id": robot_id,
            "action": action,
            "current_joints": joints,
            "t_ns": time.time_ns(),
            "sequence_id": idx,
        }).encode()

        t_wall = time.perf_counter()
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read())
        except Exception as exc:
            print(f"[WARN] action {idx}: request failed — {exc}", file=sys.stderr)
            continue

        wall_ms = (time.perf_counter() - t_wall) * 1000.0
        latency = body.get("latency", {})
        latency["action_idx"] = idx
        latency["wall_ms"] = wall_ms
        latency["used_ffi"] = body.get("used_ffi")
        latency["decision"] = body.get("decision")
        results.append(latency)

        if (idx + 1) % 500 == 0:
            print(f"  {idx + 1}/{n_actions} actions submitted …", file=sys.stderr)

    return results


def run_ffi(
    dof: int,
    n_actions: int,
    output: Path | None,  # noqa: ARG001 — unused; kept so the signature matches run_http
    *,
    use_numpy: bool = True,
) -> list[dict]:
    """Skip HTTP — call the Rust FFI directly.

    use_numpy=True (default) goes through evaluate_numpy so we borrow the
    ndarray buffer instead of copying a Python list. Flip it off when you
    want the list path as a baseline.
    """
    if not hasattr(getattr(shield_ffi, "Decision", None), "safe_action"):
        sys.exit(
            "Current shield_ffi not found. Rebuild it with:\n"
            "  cd runtime/shield-ffi && maturin develop"
        )

    limits_kwargs = dict(
        joint_names=[f"j{i}" for i in range(dof)],
        position_min=[-3.14] * dof,
        position_max=[3.14] * dof,
        velocity_max=[1.0] * dof,
        dt=0.01,
        collision_epsilon=0.02,
    )
    if dof >= 6:
        robot = "panda_arm_simple.urdf" if dof == 7 else "ur5_simple.urdf"
        limits_kwargs["urdf_path"] = str(Path(__file__).resolve().parents[1] / "dataset" / "urdf" / robot)
    pipeline = shield_ffi.ShieldPipeline(**limits_kwargs)
    current_list = _initial_pose(dof)
    current_np = np.asarray(current_list, dtype=np.float64)
    results: list[dict] = []

    for idx in range(n_actions):
        action_list = _random_action(dof)
        if use_numpy:
            action_np = np.asarray(action_list, dtype=np.float32)
            t_wall = time.perf_counter()
            decision = pipeline.evaluate_numpy(action_np, current_np, t_ns=time.time_ns(), sequence_id=idx)
        else:
            t_wall = time.perf_counter()
            decision = pipeline.evaluate(action_list, current_list, t_ns=time.time_ns(), sequence_id=idx)
        wall_ms = (time.perf_counter() - t_wall) * 1000.0

        lat = decision.latency()
        lat["action_idx"] = idx
        lat["wall_ms"] = wall_ms
        lat["used_ffi"] = True
        lat["decision"] = decision.decision
        results.append(lat)

        if (idx + 1) % 1000 == 0:
            print(f"  {idx + 1}/{n_actions} actions evaluated …", file=sys.stderr)

    return results


def print_summary(results: list[dict]) -> None:
    def col(key: str) -> list[float]:
        return [r[key] for r in results if isinstance(r.get(key), (int, float))]

    print("\n=== Latency Summary ===")
    for metric in [
        "total_ms", "native_total_ms", "physics_ms", "urdf_fk_ms", "collision_ms",
        "arbiter_ms", "shadow_ms", "vfv_ms", "wall_ms",
    ]:
        vals = col(metric)
        if not vals:
            continue
        print(
            f"  {metric:20s}  p50={_percentile(vals, 50):.3f}  "
            f"p95={_percentile(vals, 95):.3f}  p99={_percentile(vals, 99):.3f}  "
            f"mean={statistics.mean(vals):.3f}  max={max(vals):.3f}  [ms]"
        )

    total = col("total_ms")
    if total:
        over_budget = sum(1 for v in total if v > 5.0)  # same 5ms budget the monitor chart uses
        print(
            f"\n  budget_violation_rate (>5 ms): "
            f"{over_budget}/{len(total)} = {over_budget / len(total) * 100:.2f}%"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="VLA-Shield latency benchmark")
    ap.add_argument("--endpoint", default="http://localhost:8000")
    ap.add_argument("--dof", type=int, default=6)
    ap.add_argument("--n-actions", type=int, default=10_000)
    ap.add_argument("--robot-id", default="bench-robot-01")
    ap.add_argument("--use-ffi", action="store_true", help="Use Rust FFI instead of HTTP")
    ap.add_argument(
        "--no-numpy",
        action="store_true",
        help="(--use-ffi only) Use the list-based evaluate path instead of the "
             "zero-copy numpy path, for A/B comparison.",
    )
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    print(f"VLA-Shield latency benchmark: dof={args.dof} n={args.n_actions}", file=sys.stderr)

    if args.use_ffi:
        results = run_ffi(args.dof, args.n_actions, args.output, use_numpy=not args.no_numpy)
    else:
        results = run_http(args.endpoint, args.dof, args.n_actions, args.robot_id, args.output)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w") as f:
            for r in results:
                f.write(json.dumps(r) + "\n")
        print(f"\nResults written to {args.output}", file=sys.stderr)

    print_summary(results)


if __name__ == "__main__":
    main()
