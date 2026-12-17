"""Focused regression coverage for evaluation state and scene frame handling."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from threading import get_ident

import pytest

import shield.api.app as api_module
from shield.api.evaluator import EvalInput, ShieldEvaluator


def test_evaluator_rejects_obstacles_in_an_unverified_frame() -> None:
    evaluator = ShieldEvaluator()
    result = evaluator.evaluate(
        EvalInput(
            robot_id="ur5e",
            action=[0.0] * 6,
            t_ns=0,
            sequence_id=1,
            current_joints=[0.0] * 6,
            scene_frame_id="world",
            obstacles=[
                {
                    "id": "box",
                    "min": [5.0] * 3,
                    "max": [6.0] * 3,
                    "frame_id": "world",
                }
            ],
        )
    )
    assert result["decision"] == "BLOCK"
    assert result["safe_action"] == [0.0] * 6
    assert result["ontology_ids"] == ["SYS.SCENE_FRAME_MISMATCH"]


def test_panda_obstacle_frames_follow_the_urdf_root(
    checked_evaluator: tuple[ShieldEvaluator, bool],
) -> None:
    evaluator, native = checked_evaluator
    for frame, expected in [("panda_link0", "PASS"), ("base_link", "BLOCK")]:
        result = evaluator.evaluate(
            EvalInput(
                robot_id="franka",
                action=[0.0] * 7,
                t_ns=0,
                sequence_id=1,
                current_joints=[0.0, 0.3, 0.0, -1.5, 0.0, 1.5, 0.0],
                scene_frame_id=frame,
                obstacles=[
                    {
                        "id": "far",
                        "min": [5.0] * 3,
                        "max": [6.0] * 3,
                        "frame_id": frame,
                    }
                ],
            )
        )
        assert result["decision"] == expected
        if expected == "BLOCK":
            assert result["used_ffi"] is False
            assert result["ontology_ids"] == ["SYS.SCENE_FRAME_MISMATCH"]
        else:
            assert result["used_ffi"] is native


@pytest.mark.asyncio
async def test_evaluate_endpoint_offloads_image_decode_and_shield_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main_thread = get_ident()
    worker_threads: list[int] = []

    class Evaluator:
        def evaluate(self, request: EvalInput) -> dict:
            worker_threads.append(get_ident())
            return {
                "ontology_ids": [],
                "latency": {},
                "risk": 0.0,
                "decision": "PASS",
                "sequence_id": request.sequence_id,
                "ts_ns": request.t_ns,
                "safe_action": request.action,
                "used_ffi": False,
                "ontology_details": {},
                "scene_rev": 0,
                "current_joints": request.current_joints,
                "projected_joints": request.current_joints,
                "skeleton": [],
                "shadow_path": [],
                "ee": None,
                "zones": [],
                "vfv_backend": "none",
            }

    class RedisPipeline:
        def __init__(self) -> None:
            self.commands = 0

        def setex(self, *_args: object) -> None:
            self.commands += 1

        def hset(self, *_args: object, **_kwargs: object) -> None:
            self.commands += 1

        def expire(self, *_args: object) -> None:
            self.commands += 1

        async def execute(self) -> list[object]:
            return []

    class Redis:
        def pipeline(self, **_kwargs: object) -> RedisPipeline:
            return RedisPipeline()

        async def xadd(self, *_args: object, **_kwargs: object) -> None:
            return None

    def decode(_raw: object) -> None:
        worker_threads.append(get_ident())
        return None

    monkeypatch.setattr(api_module.app.state, "evaluator", Evaluator(), raising=False)
    monkeypatch.setattr(api_module.app.state, "redis", Redis(), raising=False)
    monkeypatch.setattr(api_module, "_decode_image", decode)
    result = await api_module.evaluate_action(
        {"action": [0.1], "current_joints": [0.0], "image": "not-base64"}
    )
    assert result["decision"] == "PASS"
    assert len(worker_threads) == 2
    assert all(thread_id != main_thread for thread_id in worker_threads)


def test_shared_evaluator_serializes_cache_users() -> None:
    evaluator = ShieldEvaluator()
    lock = threading.Lock()
    first_started = threading.Event()
    second_started = threading.Event()
    release_first = threading.Event()
    active = 0
    max_active = 0
    calls = 0

    def evaluate(_request: EvalInput) -> int:
        nonlocal active, max_active, calls
        with lock:
            calls += 1
            call = calls
            active += 1
            max_active = max(max_active, active)
        (first_started if call == 1 else second_started).set()
        if call == 1 and not release_first.wait(timeout=2):
            raise TimeoutError("test did not release the first evaluation")
        with lock:
            active -= 1
        return call

    evaluator._evaluate = evaluate  # type: ignore[method-assign]
    request = EvalInput("test", [0.0], 0, 0, [0.0])
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(evaluator.evaluate, request)
        assert first_started.wait(timeout=2)
        second = pool.submit(evaluator.evaluate, request)
        try:
            assert not second_started.wait(timeout=0.05)
        finally:
            release_first.set()
        assert first.result(timeout=2) == 1
        assert second.result(timeout=2) == 2
    assert max_active == 1
