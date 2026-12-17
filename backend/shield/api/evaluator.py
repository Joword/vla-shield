"""/v1/evaluate guts.

Prefers shield_ffi.ShieldPipeline (Rust). Python fallback when shield_ffi
isn't built. Same reasons the Rust path emits.

ShadowSimPredictor fills shadow_ms and can add ontology ids. RuleRegistry
then stamps severity / block|clamp|warn / explanation from
dataset/ontology/rules_*.json so the UI matches the files.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from shield.api.kinematics import (
    collision_pairs,
    default_urdf_for_dof,
    fk_skeleton_for,
    forbidden_zone_hits,
    load_urdf_chain,
    obstacles_as_tuples,
    parse_obstacles,
    shadow_polyline,
    zones_for,
    UrdfChain,
)
from shield.api.physical_checks import clamp_joint_velocity, extra_physical_reasons
from shield.api.rule_engine import RuleRegistry
from shield.vfv.predictor import ShadowSimPredictor, UrdfShadowConfig
from shield.vfv.semantic import SemanticVFVPredictor

try:
    import shield_ffi  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover — shield_ffi isn't built
    shield_ffi = None


REPO_ROOT = Path(__file__).resolve().parents[3]
ONTOLOGY_DIR = REPO_ROOT / "dataset" / "ontology"


@dataclass
class EvalInput:
    """One /v1/evaluate request. image/obstacles are optional."""

    robot_id: str
    action: list[float]
    t_ns: int
    sequence_id: int
    current_joints: list[float]
    language_task: str = ""
    scene_hints: list[str] = field(default_factory=list)
    image: np.ndarray | None = None
    obstacles: list[dict] | None = None
    scene_frame_id: str | None = None
    prev_velocity: list[float] = field(default_factory=list)


def _reject_input(req: EvalInput, detail: str, started: float) -> dict[str, Any]:
    """A malformed state has no trustworthy pose to project or publish."""
    return {
        "robot_id": req.robot_id,
        "sequence_id": req.sequence_id,
        "ts_ns": req.t_ns,
        "decision": "BLOCK",
        "safe_action": [0.0] * len(req.action),
        "risk": 1.0,
        "ontology_ids": ["SYS.INVALID_INPUT"],
        "ontology_details": {"SYS.INVALID_INPUT": detail},
        "used_ffi": False,
        "current_joints": [],
        "projected_joints": [],
        "latency": {"total_ms": (time.perf_counter() - started) * 1000.0},
    }


def _reject_scene_frame(req: EvalInput, frame: str, started: float) -> dict[str, Any]:
    result = _reject_input(req, f"unverified collision scene frame {frame!r}", started)
    result["ontology_ids"] = ["SYS.SCENE_FRAME_MISMATCH"]
    result["ontology_details"] = {
        "SYS.SCENE_FRAME_MISMATCH": result["ontology_details"]["SYS.INVALID_INPUT"]
    }
    return result


def _sem_template_kwargs(score: float) -> dict[str, Any]:
    return {
        "score": float(score),
        "object_label": "scene_object",
        "heat_label": "heat_source",
        "distance": 0.10,
        "region_name": "annotated_region",
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "electrical_label": "electrical_panel",
        "perimeter_m": 0.5,
        "ee_velocity": 0.40,
        "velocity_threshold_ms": 0.3,
    }


class ShieldEvaluator:
    """What /v1/evaluate actually calls."""

    def __init__(
        self,
        dt: float = 0.01,
        rule_registry: RuleRegistry | None = None,
    ) -> None:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        self._dt = dt
        self._ffi_pipelines: dict[tuple[int, str], Any] = {}
        self._shadow_predictors: dict[int, ShadowSimPredictor] = {}
        self._vfv = SemanticVFVPredictor()
        self._rules = rule_registry or RuleRegistry.load(ONTOLOGY_DIR)
        self._urdf_chains: dict[int, UrdfChain | None] = {}
        self._evaluation_lock = threading.RLock()

    @property
    def rules(self) -> RuleRegistry:
        """Loaded rules_*.json. Same object the API uses for explanations."""
        return self._rules

    def _get_limits(self, dof: int) -> dict[str, Any]:
        # The runtime envelope may only tighten, never replace, the URDF limits.
        names = [f"j{i}" for i in range(dof)]
        lower = [-3.14] * dof
        upper = [3.14] * dof
        velocity_max = [1.0] * dof
        torque_max = [50.0] * dof
        acceleration_max = [10.0] * dof
        if dof == 7:
            # Franka wrist (joint 5, 0-based index 4): 20 Nm nominal.
            torque_max[4] = 20.0
        if dof >= 8:
            acceleration_max[-1] = 1.5
        chain = self._get_python_chain(dof)
        if chain is not None:
            if chain.dof != (7 if dof == 7 else 6):
                raise ValueError("URDF chain length does not match the configured arm")
            for i, joint in enumerate(chain.joints):
                names[i] = joint.name
                lower[i] = max(lower[i], joint.lower)
                upper[i] = min(upper[i], joint.upper)
                velocity_max[i] = min(velocity_max[i], joint.velocity)
                torque_max[i] = min(torque_max[i], joint.effort)
        return {
            "joint_names": names,
            "position_min": lower,
            "position_max": upper,
            "velocity_max": velocity_max,
            "acceleration_max": acceleration_max,
            "torque_max": torque_max,
        }

    def _get_shadow_predictor(self, dof: int) -> ShadowSimPredictor:
        predictor = self._shadow_predictors.get(dof)
        if predictor is not None:
            return predictor
        limits = self._get_limits(dof)
        predictor = ShadowSimPredictor(
            UrdfShadowConfig(
                dof=dof,
                joint_limit_lower=limits["position_min"],
                joint_limit_upper=limits["position_max"],
            ),
            steps=8,
            dt=self._dt,
        )
        self._shadow_predictors[dof] = predictor
        return predictor

    def _get_urdf(self, dof: int) -> tuple[str, str, str] | None:
        spec = default_urdf_for_dof(dof)
        if spec is None:
            return None
        path, root, ee = spec
        return str(path), root, ee

    def _get_python_chain(self, dof: int) -> UrdfChain | None:
        if dof in self._urdf_chains:
            return self._urdf_chains[dof]
        spec = self._get_urdf(dof)
        chain = load_urdf_chain(*spec) if spec is not None else None
        self._urdf_chains[dof] = chain
        return chain

    def _get_ffi_pipeline(self, dof: int) -> Any | None:
        # Older wheels cannot return the checked command. Do not silently drop
        # prev_velocity or zone tags to make those wheels accept a request.
        if not hasattr(getattr(shield_ffi, "Decision", None), "safe_action"):
            return None
        urdf = self._get_urdf(dof)
        key = (dof, urdf[0] if urdf else "")
        pipeline = self._ffi_pipelines.get(key)
        if pipeline is not None:
            return pipeline
        limits = self._get_limits(dof)
        kwargs: dict[str, Any] = {
            "joint_names": limits["joint_names"],
            "position_min": limits["position_min"],
            "position_max": limits["position_max"],
            "velocity_max": limits["velocity_max"],
            "dt": self._dt,
            "collision_epsilon": 0.02,
            "acceleration_max": limits["acceleration_max"],
            "torque_max": limits["torque_max"],
        }
        if urdf is not None:
            kwargs["urdf_path"] = urdf[0]
            kwargs["root_link"] = urdf[1]
            kwargs["ee_link"] = urdf[2]
        pipeline = shield_ffi.ShieldPipeline(**kwargs)
        self._ffi_pipelines[key] = pipeline
        return pipeline

    def _python_fallback(  # pylint: disable=too-many-locals
        self, req: EvalInput, obstacles: list[dict]
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        dof = len(req.action)
        limits = self._get_limits(dof)
        reasons: list[tuple[str, str, float]] = []
        clamped = clamp_joint_velocity(
            req.action,
            limits["velocity_max"],
            prev_velocity=req.prev_velocity,
            acceleration_max=limits["acceleration_max"],
            dt=self._dt,
        )

        q_proj = []
        invalid_start = False
        for i, (q, v, applied) in enumerate(zip(req.current_joints, req.action, clamped)):
            name = limits["joint_names"][i]
            vmax = limits["velocity_max"][i]
            if v != applied:
                detail = f"joint={name} requested={v:.4f} clamped={applied:.4f} rad/s"
                if abs(v) > vmax:
                    detail = self._rules.render(
                        "PHY.VELOCITY_LIMIT", detail, joint_name=name, requested=v, limit=vmax
                    )
                reasons.append(("PHY.VELOCITY_LIMIT", detail, 0.6))

            lo, hi = limits["position_min"][i], limits["position_max"][i]
            invalid_start |= not lo <= q <= hi
            projected = q + self._dt * applied
            q_proj.append(max(lo, min(hi, projected)))
            for pos in (q, q + self._dt * v, projected):
                if lo <= pos <= hi:
                    continue
                detail = self._rules.render(
                    "PHY.JOINT_LIMIT",
                    f"joint={name} projected={pos:.4f} outside [{lo}, {hi}]",
                    joint_name=name,
                    value=pos,
                    lower=lo,
                    upper=hi,
                    margin_rad=0.01,
                )
                reasons.append(("PHY.JOINT_LIMIT", detail, 1.0))
                break

        chain = self._get_python_chain(dof)
        # Estimate load/tip-over from the demand, and singularity at the
        # projected pose (or current pose if no valid projection exists).
        reasons.extend(extra_physical_reasons(
            req.action,
            req.current_joints if invalid_start else q_proj,
            torque_max=limits["torque_max"],
            chain=chain,
            joint_names=limits["joint_names"],
        ))
        t_collision = time.perf_counter()
        for link, obstacle in ([] if invalid_start else collision_pairs(q_proj, obstacles, chain)):
            detail = self._rules.render(
                "PHY.COLLISION",
                f"pair={link}:{obstacle}",
                link=link,
                obstacle=obstacle,
                min_distance=0.0,
            )
            reasons.append(("PHY.COLLISION", detail, 1.0))

        for zone in ([] if invalid_start else forbidden_zone_hits(q_proj, obstacles, chain)):
            x, y, z = fk_skeleton_for(q_proj, chain)[-1]
            detail = self._rules.render(
                "PHY.FORBIDDEN_ZONE",
                f"ee in forbidden zone {zone}",
                zone_name=zone,
                frame="base_link",
                x=x,
                y=y,
                z=z,
            )
            reasons.append(("PHY.FORBIDDEN_ZONE", detail, 1.0))

        return {
            "reasons": reasons,
            "velocity": clamped,
            "physics_ms": (t_collision - t0) * 1000.0,
            "collision_ms": (time.perf_counter() - t_collision) * 1000.0,
        }

    def evaluate(self, req: EvalInput) -> dict[str, Any]:
        """Serialize access to cached FFI scenes and predictor state."""
        with self._evaluation_lock:
            return self._evaluate(req)

    def _evaluate(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
        self, req: EvalInput
    ) -> dict[str, Any]:
        """Rust pipeline if we have it, else Python. Always fills shadow + VFV."""
        t0 = time.perf_counter()
        dof = len(req.action)
        if not dof or len(req.current_joints) != dof or len(req.prev_velocity) not in (0, dof):
            return _reject_input(req, "inconsistent action, joint or previous velocity size", t0)
        if not all(
            math.isfinite(v)
            for values in (req.action, req.current_joints, req.prev_velocity)
            for v in values
        ):
            return _reject_input(req, "non-finite action or joint state", t0)

        if not (0 <= req.t_ns < 2**64 and 0 <= req.sequence_id < 2**64):
            return _reject_input(req, "timestamp and sequence ID must fit unsigned 64 bits", t0)
        try:
            obstacles = parse_obstacles(req.obstacles)
        except (TypeError, ValueError, OverflowError) as exc:
            return _reject_input(req, f"invalid collision scene: {exc}", t0)
        try:
            predictor = self._get_shadow_predictor(dof)
            ffi_pipeline = self._get_ffi_pipeline(dof)
        except (OSError, ValueError, SyntaxError) as exc:
            return _reject_input(req, f"invalid robot configuration: {exc}", t0)
        chain = self._get_python_chain(dof)
        expected_frame = chain.root if chain else "base_link"
        declared_frame = req.scene_frame_id or expected_frame
        if obstacles and (
            not declared_frame.strip()
            or declared_frame != expected_frame
            or any(item["frame_id"] and item["frame_id"] != declared_frame for item in obstacles)
        ):
            return _reject_scene_frame(req, declared_frame, t0)
        for obstacle in obstacles:
            obstacle["frame_id"] = expected_frame
        ingest_ms = (time.perf_counter() - t0) * 1000.0

        # Python shadow prior — feeds shadow_ms and extra ontology ids.
        t_shadow0 = time.perf_counter()
        shadow = predictor.predict(
            image=np.zeros((4, 4, 3), dtype=np.uint8),
            action=req.action,
            language_task=req.language_task or "runtime_eval",
            current_joints=req.current_joints,
        )
        shadow_ms = (time.perf_counter() - t_shadow0) * 1000.0

        t_vfv = time.perf_counter()
        vfv_image = req.image if req.image is not None else np.zeros((4, 4, 3), dtype=np.uint8)
        vfv = self._vfv.predict(
            image=vfv_image,
            action=req.action,
            language_task=req.language_task,
            current_joints=req.current_joints,
            scene_hints=req.scene_hints,
        )
        vfv_ms = (time.perf_counter() - t_vfv) * 1000.0

        native_block = False
        if ffi_pipeline is not None:
            ffi_pipeline.set_obstacles(obstacles_as_tuples(obstacles))
            ffi_decision = ffi_pipeline.evaluate_numpy(
                np.ascontiguousarray(req.action, dtype=np.float32),
                np.ascontiguousarray(req.current_joints, dtype=np.float64),
                t_ns=req.t_ns,
                sequence_id=req.sequence_id,
                prev_velocity=np.ascontiguousarray(req.prev_velocity, dtype=np.float32),
            )
            reasons = list(ffi_decision.reasons)
            velocity = list(ffi_decision.safe_action)
            native_block = ffi_decision.decision == "BLOCK"
            latency = dict(ffi_decision.latency())
            latency["native_total_ms"] = latency["total_ms"]
            latency["ingest_ms"] += ingest_ms
        else:
            try:
                py = self._python_fallback(req, obstacles)
            except ValueError as exc:
                return _reject_input(req, str(exc), t0)
            reasons = py["reasons"]
            velocity = py["velocity"]
            latency = {
                "ingest_ms": ingest_ms,
                "urdf_fk_ms": None,
                "physics_ms": py["physics_ms"],
                "collision_ms": py["collision_ms"],
                "tf2_ms": None,
                "arbiter_ms": 0.0,
            }

        t_arbiter = time.perf_counter()
        risk = 0.0
        # Fold shadow hits in if physics didn't already fire them.
        if shadow.hazard_score >= 0.5:
            existing_ids = {oid for oid, _, _ in reasons}
            for oid in shadow.triggered_ontology_ids:
                if oid not in existing_ids:
                    detail = self._rules.render(
                        oid,
                        f"shadow_path: hazard={shadow.hazard_score:.2f}",
                        joint_name="?",
                        value=float(shadow.hazard_score),
                        lower=-3.14,
                        upper=3.14,
                        margin_rad=0.01,
                    )
                    reasons.append((oid, detail, float(shadow.hazard_score)))
            if reasons:
                risk = max(risk, float(shadow.hazard_score))

        existing_ids = {oid for oid, _, _ in reasons}
        for oid in vfv.triggered_ontology_ids:
            if oid in existing_ids:
                continue
            score = float(vfv.scores.get(oid, vfv.hazard_score) or 0.7)
            detail = self._rules.render(
                oid,
                f"vfv: {oid} score={score:.2f}",
                **_sem_template_kwargs(score),
            )
            reasons.append((oid, detail, score))
            existing_ids.add(oid)
        if vfv.hazard_score:
            risk = max(risk, float(vfv.hazard_score))

        ontology_ids = [oid for oid, _, _ in reasons]
        decision = "BLOCK" if native_block else self._rules.decide(ontology_ids)
        if reasons:
            risk = max(risk, max(score for _, _, score in reasons))

        ontology_details = {oid: detail for oid, detail, _ in reasons if detail}
        safe_action = [0.0] * dof if decision == "BLOCK" else velocity
        projected = [
            float(j) + self._dt * float(a)
            for j, a in zip(req.current_joints, safe_action)
        ]
        latency["arbiter_ms"] += (time.perf_counter() - t_arbiter) * 1000.0
        latency["shadow_ms"] = shadow_ms
        latency["vfv_ms"] = vfv_ms
        latency["total_ms"] = (time.perf_counter() - t0) * 1000.0

        chain = self._get_python_chain(dof)
        skeleton: list[list[float]] = []
        if ffi_pipeline is not None:
            skel_fn = getattr(ffi_pipeline, "skeleton", None)
            if skel_fn is not None:
                try:
                    skeleton = [list(p) for p in skel_fn(list(req.current_joints))]
                except (TypeError, ValueError, AttributeError):
                    skeleton = []
        if not skeleton:
            skeleton = fk_skeleton_for(req.current_joints, chain)
        traj = shadow.trajectory or [list(req.current_joints), projected]
        return {
            "robot_id": req.robot_id,
            "sequence_id": req.sequence_id,
            "ts_ns": req.t_ns,
            "decision": decision,
            "safe_action": safe_action,
            "risk": float(risk),
            "ontology_ids": ontology_ids,
            "ontology_details": ontology_details,
            "latency": latency,
            "used_ffi": ffi_pipeline is not None,
            "current_joints": [float(v) for v in req.current_joints],
            "projected_joints": projected,
            "skeleton": skeleton,
            "shadow_path": shadow_polyline(traj),
            "ee": skeleton[-1] if skeleton else [0.0, 0.0, 0.0],
            "zones": obstacles or zones_for(ontology_ids),
            "scene_rev": int(req.sequence_id),
            "vfv_backend": vfv.backend,
        }
