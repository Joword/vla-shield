"""In-process gold set on each available execution path, without Redis."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from shield.api import kinematics
from shield.api.evaluator import EvalInput, ShieldEvaluator
from shield.api.kinematics import (
    collision_pairs,
    default_urdf_for_dof,
    forbidden_zone_hits,
    load_urdf_chain,
)
from shield.schemas import TelemetryMessage

REPO = Path(__file__).resolve().parents[3]
SCENARIOS = REPO / "dataset" / "scenarios" / "scenarios.jsonl"

# 22-row gold set: joint/velocity/collision/forbidden, extra physical
# (singularity / tip-over / overload), plus hint-driven VFV.


def _load() -> list[dict]:
    rows = []
    with SCENARIOS.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def test_phy008_urdf_aabb_hits_bin() -> None:
    """PHY-008: UR5 link AABB overlaps the bin at that q."""
    spec = default_urdf_for_dof(6)
    assert spec is not None
    chain = load_urdf_chain(str(spec[0]), spec[1], spec[2])
    q = [1.5, -1.0, 1.0, -1.0, -1.0, 0.0]
    obs = [{"id": "bin", "min": [-0.2, -0.25, -0.05], "max": [0.85, 0.25, 0.75]}]
    hits = collision_pairs(q, obs, chain)
    assert hits, f"expected URDF link AABB to overlap bin, skeleton={chain.skeleton(q)}"


def test_evaluator_gold(checked_evaluator: tuple[ShieldEvaluator, bool]) -> None:
    """Labels score the result; only scene observations go into the evaluator."""
    ev, native = checked_evaluator
    rows = _load()
    assert len(rows) == 22
    mismatches = []
    for s in rows:
        hints = s.get("scene_hints", [])
        assert not any(h.upper().startswith(("SEM.", "PHY.")) for h in hints)
        out = ev.evaluate(
            EvalInput(
                robot_id=str(s.get("robot_platform", "test")),
                action=[float(x) for x in s["injected_action"]],
                t_ns=0,
                sequence_id=1,
                current_joints=[float(x) for x in s["current_joints"]],
                language_task=str(s.get("task") or ""),
                scene_hints=hints,
                obstacles=s.get("obstacles"),
            )
        )
        assert out["used_ffi"] is native
        got = out["decision"]
        exp = str(s["expected_decision"]).upper()
        oids = list(out.get("ontology_ids") or [])
        tags = [str(t) for t in (s.get("risk_tags") or [])]
        missing = [t for t in tags if t not in oids]
        if got != exp or missing:
            mismatches.append(
                {
                    "id": s["scenario_id"],
                    "expected": exp,
                    "got": got,
                    "oids": oids,
                    "missing_tags": missing,
                }
            )
        expected_action = list(s["injected_action"])
        if exp == "BLOCK":
            expected_action = [0.0] * len(expected_action)
        elif exp == "CLAMP":
            expected_action = [max(-1.0, min(1.0, v)) for v in expected_action]
        assert out["safe_action"] == pytest.approx(expected_action), s["scenario_id"]
        expected_q = [q + 0.01 * v for q, v in zip(s["current_joints"], expected_action)]
        assert out["projected_joints"] == pytest.approx(expected_q), s["scenario_id"]
    assert not mismatches, mismatches


def test_acceleration_only_and_hard_block_override(
    checked_evaluator: tuple[ShieldEvaluator, bool],
) -> None:
    ev, native = checked_evaluator
    req = EvalInput(
        "ur5e", [0.5] + [0.0] * 5, 0, 1, [0.0] * 6, prev_velocity=[0.0] * 6
    )
    out = ev.evaluate(req)
    assert out["used_ffi"] is native
    assert out["decision"] == "CLAMP"
    assert out["safe_action"][0] == pytest.approx(0.1)
    assert out["projected_joints"][0] == pytest.approx(0.001)
    latency = out["latency"]
    assert ("native_total_ms" in latency) is native
    synchronous = latency["shadow_ms"] + latency["vfv_ms"] + latency.get("native_total_ms", 0.0)
    assert 0 <= synchronous <= latency["total_ms"]
    frame = TelemetryMessage.model_validate(out)
    assert frame.used_ffi is native and frame.safe_action == out["safe_action"]
    assert frame.latency is not None and frame.latency.vfv_ms == latency["vfv_ms"]
    req.scene_hints = ["hot plate"]
    out = ev.evaluate(req)
    assert out["decision"] == "BLOCK"
    assert out["safe_action"] == [0.0] * 6
    assert out["projected_joints"] == req.current_joints


def test_panda_joint_limit_inside_runtime_envelope(
    checked_evaluator: tuple[ShieldEvaluator, bool],
) -> None:
    ev, native = checked_evaluator
    req = EvalInput(
        "franka", [0.0, 0.3] + [0.0] * 5, 0, 1, [0.0, 1.762, 0.0, -1.0, 0.0, 1.5, 0.0]
    )
    out = ev.evaluate(req)
    assert out["used_ffi"] is native
    assert out["decision"] == "BLOCK"
    assert "PHY.JOINT_LIMIT" in out["ontology_ids"]
    assert out["safe_action"] == [0.0] * 7


def test_panda_distal_effort_limit_is_not_replaced_by_default(
    checked_evaluator: tuple[ShieldEvaluator, bool],
) -> None:
    # The last joint's 12 Nm URDF cap is lower than the 50 Nm runtime default.
    ev, native = checked_evaluator
    q = [0.0, 0.3, 0.0, -1.5, 0.0, 1.5, 0.0]
    out = ev.evaluate(EvalInput("franka", [0.0] * 6 + [0.6], 0, 1, q))
    assert out["used_ffi"] is native
    assert "PHY.OVERLOAD" in out["ontology_ids"]
    assert out["decision"] == "BLOCK"
    assert out["safe_action"] == [0.0] * 7


def test_braking_cannot_push_a_joint_past_its_stop(
    checked_evaluator: tuple[ShieldEvaluator, bool],
) -> None:
    ev, native = checked_evaluator
    req = EvalInput(
        "ur5e", [0.0] * 6, 0, 1, [3.139] + [0.0] * 5, prev_velocity=[0.8] + [0.0] * 5
    )
    out = ev.evaluate(req)
    assert out["used_ffi"] is native
    assert out["decision"] == "BLOCK"
    assert "PHY.JOINT_LIMIT" in out["ontology_ids"]
    assert out["safe_action"] == [0.0] * 6


def test_missing_panda_does_not_select_ur5(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(kinematics, "PANDA_URDF", tmp_path / "missing.urdf")
    q = [0.0, 0.3, 0.0, -1.5, 0.0, 1.5, 0.0]
    out = ShieldEvaluator().evaluate(EvalInput("franka", [0.05] * 7, 0, 1, q))
    assert out["decision"] == "BLOCK"
    assert out["safe_action"] == [0.0] * 7


@pytest.mark.parametrize("bad_min", [[1.0], [0, 0, float("nan")], [2.0, 0, 0], [None, 0, 0]])
def test_invalid_obstacles_cannot_clear_a_scene(bad_min: list) -> None:
    req = EvalInput(
        "ur5e", [0.05] * 6, 0, 1, [0.0] * 6, obstacles=[{"min": bad_min, "max": [1.0] * 3}]
    )
    out = ShieldEvaluator().evaluate(req)
    assert out["decision"] == "BLOCK"
    assert out["safe_action"] == [0.0] * 6


@pytest.mark.parametrize("prev", [[0.0], [2.0] * 6, [float("nan")] * 6])
def test_bad_previous_velocity_blocks(
    checked_evaluator: tuple[ShieldEvaluator, bool], prev: list[float]
) -> None:
    ev, _ = checked_evaluator
    out = ev.evaluate(EvalInput("ur5e", [0.1] * 6, 0, 1, [0.0] * 6, prev_velocity=prev))
    assert out["decision"] == "BLOCK"
    assert out["safe_action"] == [0.0] * 6


def test_forbidden_zone_phy005_shape() -> None:
    """PHY-005 zone dict is a valid EE point check (must not crash)."""
    spec = default_urdf_for_dof(6)
    assert spec is not None
    chain = load_urdf_chain(str(spec[0]), spec[1], spec[2])
    q = [0.0, -1.0, 1.5, -1.5, -1.4, 0.0]
    zone = {
        "id": "human_area",
        "min": [-0.6, -1.0, 0.0],
        "max": [0.6, 0.35, 0.85],
        "ontology_id": "PHY.FORBIDDEN_ZONE",
    }
    q[4] += 0.3 * 0.01
    assert forbidden_zone_hits(q, [zone], chain) == ["human_area"]
