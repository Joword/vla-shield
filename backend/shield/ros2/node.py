"""ROS overlay topic bindings. rclpy if present; otherwise in-process.

Same names/QoS as runtime/shield-ros2 overlay. A real node does:

    for b in OVERLAY_BINDINGS:
        if b["direction"] == "in":
            node.create_subscription(...)
        else:
            node.create_publisher(...)
"""

from __future__ import annotations

import importlib
import threading
from time import monotonic_ns
from typing import Any

from ..api.evaluator import EvalInput, ShieldEvaluator

OVERLAY_BINDINGS: tuple[dict[str, Any], ...] = (
    {
        "topic": "/vla_shield/action",
        "msg": "vla_shield_msgs/msg/ActionProposal",
        "direction": "in",
        "reliability": "reliable",
        "durability": "volatile",
        "depth": 1,
    },
    {
        "topic": "/joint_states",
        "msg": "sensor_msgs/msg/JointState",
        "direction": "in",
        "reliability": "best_effort",
        "durability": "volatile",
        "depth": 1,
    },
    {
        "topic": "/vla_shield/decision",
        "msg": "vla_shield_msgs/msg/SafetyDecision",
        "direction": "out",
        "reliability": "reliable",
        "durability": "transient_local",
        "depth": 1,
    },
    {
        "topic": "/vla_shield/telemetry",
        "msg": "vla_shield_msgs/msg/RiskTelemetry",
        "direction": "out",
        "reliability": "reliable",
        "durability": "transient_local",
        "depth": 1,
    },
)


def rclpy_available() -> bool:
    """True when the optional ROS 2 Python client can be imported."""
    try:
        importlib.import_module("rclpy")
    except ImportError:
        return False
    return True


class ShieldRosNode:
    """In-process overlay. Empty `current_joints` uses the last joint_state."""

    def __init__(
        self, evaluator: ShieldEvaluator | None = None, *, joint_state_timeout_ms: int = 200
    ) -> None:
        if joint_state_timeout_ms < 0:
            raise ValueError("joint_state_timeout_ms must be nonnegative")
        self.evaluator = evaluator or ShieldEvaluator()
        self._joint_timeout_ns = joint_state_timeout_ms * 1_000_000
        self._joint_state: tuple[int, list[float]] | None = None
        self._joint_state_lock = threading.Lock()
        self.rclpy_available = rclpy_available()

    @property
    def last_joints(self) -> list[float]:
        q, _ = self._joint_state_snapshot()
        return q

    def _joint_state_snapshot(self) -> tuple[list[float], str | None]:
        with self._joint_state_lock:
            sample = self._joint_state
            if sample is None:
                return [], "SYS.MISSING_JOINT_STATE"
            if monotonic_ns() - sample[0] > self._joint_timeout_ns:
                return [], "SYS.STALE_JOINT_STATE"
            return list(sample[1]), None

    def on_joint_state(self, q: list[float]) -> None:
        """Record receipt time together with the positions."""
        sample = (monotonic_ns(), [float(v) for v in q]) if q else None
        with self._joint_state_lock:
            self._joint_state = sample

    def on_action(  # pylint: disable=too-many-arguments
        self,
        action: list[float],
        *,
        current_joints: list[float] | None = None,
        prev_velocity: list[float] | None = None,
        sequence_id: int = 0,
        t_ns: int = 0,
        robot_id: str = "default-robot",
        obstacles: list[dict] | None = None,
    ) -> dict[str, Any]:
        """Evaluate one `/vla_shield/action` and return a decision payload."""
        if current_joints:
            q, reason = list(current_joints), None
        else:
            q, reason = self._joint_state_snapshot()
        if reason is not None:
            return {
                "topic": "/vla_shield/decision",
                "sequence_id": sequence_id,
                "decision": "BLOCK",
                "safe_action_data": [0.0] * len(action),
                "ontology_ids": [reason],
                "risk": 1.0,
                "telemetry_topic": "/vla_shield/telemetry",
            }
        out = self.evaluator.evaluate(
            EvalInput(
                robot_id=robot_id,
                action=[float(v) for v in action],
                t_ns=t_ns,
                sequence_id=sequence_id,
                current_joints=q,
                obstacles=obstacles,
                prev_velocity=list(prev_velocity or []),
            )
        )
        return {
            "topic": "/vla_shield/decision",
            "sequence_id": out["sequence_id"],
            "decision": out["decision"],
            "safe_action_data": list(out["safe_action"]),
            "ontology_ids": list(out["ontology_ids"]),
            "risk": out["risk"],
            "telemetry_topic": "/vla_shield/telemetry",
        }
