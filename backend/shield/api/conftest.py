"""Exercise the fallback even on workstations with a native wheel installed."""

import pytest

from shield.api import evaluator


@pytest.fixture(params=[False, True], ids=["python", "ffi"])
def checked_evaluator(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> tuple[evaluator.ShieldEvaluator, bool]:
    monkeypatch.setenv("SHIELD_VFV_CLIP", "0")
    if not request.param:
        monkeypatch.setattr(evaluator, "shield_ffi", None)
    elif not hasattr(getattr(evaluator.shield_ffi, "Decision", None), "safe_action"):
        pytest.skip("rebuild shield_ffi to test the native safe_action interface")
    return evaluator.ShieldEvaluator(), request.param
