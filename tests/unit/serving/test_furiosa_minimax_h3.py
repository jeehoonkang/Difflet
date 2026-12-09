"""Furiosa RNGD MiniMax-H3: step-cache decisions and replica chip binding (no hardware)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from difflet.backends.furiosa.minimax_h3.teacache import EngineCacheConfig, EngineCachePolicy
from difflet.pipeline.teacache import TeaCacheCalibration
from difflet.platforms import furiosa

_CALIBRATION = (
    Path(__file__).resolve().parents[3]
    / "difflet/backends/furiosa/minimax_h3/teacache_768x1344.json"
)


def _run(policy: EngineCachePolicy, means, calls: int) -> list[bool]:
    decisions = []
    for step in range(calls):
        decisions.append(policy.decide(None if step == 0 else means(step)))
        policy.record(torch.full((1, 4, 2), float(step + 1)))
    return decisions


def _profile(**fields):
    values = dict(
        teacache_cadence=None,
        teacache_online_delta=None,
        teacache_speedup=None,
        teacache_calibration_data=None,
    )
    values.update(fields)
    return SimpleNamespace(**values)


def test_cache_off_without_flags():
    assert EngineCacheConfig.from_profile(_profile()) is None


def test_cadence_skips_every_nth_step_inside_window():
    config = EngineCacheConfig.from_profile(_profile(teacache_cadence=2))
    policy = EngineCachePolicy(config, num_steps=49)
    decisions = _run(policy, lambda step: (0.0, 1.0), 49)
    assert all(decisions[:5]) and all(decisions[-5:])
    window = decisions[5:44]
    assert window == [index % 2 == 0 for index in range(len(window))]
    assert policy.cached_steps == decisions.count(False) == 19
    assert policy.full_steps + policy.cached_steps == 49


def test_adaptive_matches_vllm_teacache_policy():
    calibration = TeaCacheCalibration.from_json(_CALIBRATION)
    config = EngineCacheConfig.from_profile(
        _profile(teacache_speedup=1.2, teacache_calibration_data=calibration)
    )
    # vLLM-Omni's H3 hook: np.poly1d (highest power first) over mean_diff / mean_prev.
    vllm = [2.283704065852778e03, -7.775977277886368e02, 9.408414741359490e01,
            -4.232669906169421e00, 2.173782527946167e-01]
    rescale = lambda x: sum(c * x ** (len(vllm) - 1 - i) for i, c in enumerate(vllm))  # noqa: E731

    def means(step):
        return (0.02 + 0.001 * (step % 7), 1.0)

    expected, accumulated = [], 0.0
    for step in range(50):
        if step == 0:
            expected.append(True)
            continue
        distance, norm = means(step)
        accumulated += abs(rescale(distance / (norm + 1e-8)))
        if accumulated < 0.17:
            expected.append(False)
        else:
            accumulated = 0.0
            expected.append(True)
    policy = EngineCachePolicy(config, num_steps=50)
    assert _run(policy, means, 50) == expected
    assert 0 < policy.cached_steps < 50


def test_online_delta_never_caches_twice_in_a_row():
    config = EngineCacheConfig.from_profile(_profile(teacache_online_delta=10.0))
    policy = EngineCachePolicy(config, num_steps=30)
    decisions = _run(policy, lambda step: (0.0, 1.0), 30)
    assert policy.cached_steps > 0
    assert not any(not a and not b for a, b in zip(decisions, decisions[1:]))


def test_cadence_below_two_is_refused():
    with pytest.raises(ValueError):
        EngineCacheConfig.from_profile(_profile(teacache_cadence=1))


def test_calibration_is_difflet_schema():
    raw = json.loads(_CALIBRATION.read_text())
    calibration = TeaCacheCalibration.from_dict(raw)
    assert calibration.model == "minimax_h3" and calibration.shape_label == "768x1344"
    assert calibration.accumulate and calibration.threshold == pytest.approx(0.17)


def test_visible_chips_take_groups_of_four(monkeypatch):
    monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", "0,1,2,3,4,5,6,7")
    assert furiosa.visible_chip_ids() == tuple(range(8))
    monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", "0,1,2")
    with pytest.raises(ValueError):
        furiosa.visible_chip_ids()


def test_replica_binds_its_own_chips(monkeypatch):
    monkeypatch.setenv("FURIOSA_VISIBLE_CHIPS", "4,5,6,7,0,1,2,3")
    assert furiosa.replica_positions(1) == (4, 5, 6, 7)
    assert furiosa.bind_replica_chips(furiosa.replica_positions(1)) == (0, 1, 2, 3)
    assert furiosa.visible_chip_ids() == (0, 1, 2, 3)
    with pytest.raises(ValueError):
        furiosa.bind_replica_chips((4, 5, 6, 7))  # only four chips remain visible


def test_factory_gives_each_furiosa_replica_four_chips():
    import dataclasses

    from difflet.serving.factory import _replica_runtime

    @dataclasses.dataclass(frozen=True)
    class Environment:
        available_core_ids: tuple

    @dataclasses.dataclass(frozen=True)
    class Plan:
        stages: tuple
        environment: Environment

    @dataclasses.dataclass(frozen=True)
    class Runtime:
        runtime_plan: Plan

    stage = SimpleNamespace(placement="furiosa")
    runtime = Runtime(Plan((stage,), Environment((0, 1, 2, 3))))
    assert _replica_runtime(runtime, 0).runtime_plan.environment.available_core_ids == (0, 1, 2, 3)
    assert _replica_runtime(runtime, 1).runtime_plan.environment.available_core_ids == (4, 5, 6, 7)
