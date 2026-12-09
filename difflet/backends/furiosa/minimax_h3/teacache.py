"""Difflet's TeaCache modes as decisions for the opt-engine's cached H3 transformer call.

The engine keeps the step cache on RNGD: ``PreparedStep.forward_cached(decide)`` runs the
block-0 probe on the device, calls ``decide`` once with the probe's BF16 ``(distance, norm)``
means (``None`` when no valid prior rows exist), and either runs every transformer block
(``True``) or reuses the retained block residual (``False``). Python only chooses.

Difflet's three serving modes map onto that one decision:

- fixed cadence (``--teacache-cadence N``): skip every N-th step inside the
  ``[warmup, steps - cooldown)`` window, ignoring the probe;
- online delta (``--teacache-online-delta ALPHA``): skip when the previous full step's output
  rel-L1 change is below ``ALPHA`` times the first measured change, never twice in a row;
- adaptive (``--teacache-speedup`` with a calibration): rescale the probe's relative L1 through
  the calibration polynomial and accumulate it, running a full step when the sum crosses the
  threshold (the TeaCache / vLLM-Omni policy).
"""

from __future__ import annotations

from dataclasses import dataclass

# Difflet's probe-free defaults (TeaCacheCalibration's warmup/cooldown).
_PROBE_FREE_WARMUP = 5
_PROBE_FREE_COOLDOWN = 5


@dataclass(frozen=True)
class EngineCacheConfig:
    """One serving profile's step-cache mode; exactly one of the three is set."""

    cadence: int = 0
    online_delta_alpha: float = 0.0
    poly_coef: tuple[float, ...] = ()
    threshold: float = 0.0
    warmup_steps: int = _PROBE_FREE_WARMUP
    cooldown_steps: int = _PROBE_FREE_COOLDOWN

    @property
    def adaptive(self) -> bool:
        return self.cadence <= 0 and self.online_delta_alpha <= 0.0

    @property
    def label(self) -> str:
        if self.cadence > 0:
            return f"cadence={self.cadence}"
        if self.online_delta_alpha > 0.0:
            return f"online_delta={self.online_delta_alpha:g}"
        return f"adaptive threshold={self.threshold:g}"

    @classmethod
    def from_profile(cls, profile) -> EngineCacheConfig | None:
        """The profile's mode, or None when step caching is off."""
        if profile.teacache_cadence is not None:
            if int(profile.teacache_cadence) < 2:
                raise ValueError("--teacache-cadence must be at least 2")
            return cls(cadence=int(profile.teacache_cadence))
        if profile.teacache_online_delta is not None:
            alpha = float(profile.teacache_online_delta)
            if not 0.0 < alpha:
                raise ValueError("--teacache-online-delta must be positive")
            return cls(online_delta_alpha=alpha)
        calibration = profile.teacache_calibration_data
        if profile.teacache_speedup is None or calibration is None:
            return None
        if not calibration.accumulate:
            raise ValueError(
                "the RNGD MiniMax-H3 calibration must use accumulate mode (the engine probe "
                "reports a per-step relative L1, which TeaCache accumulates)"
            )
        return cls(
            poly_coef=tuple(float(c) for c in calibration.poly_coef),
            threshold=float(calibration.threshold),
            warmup_steps=int(calibration.warmup_steps),
            cooldown_steps=int(calibration.cooldown_steps),
        )


class EngineCachePolicy:
    """Per-request decision state. ``decide`` is the engine callback; ``record`` follows each
    call with its outputs so online delta can measure the trajectory."""

    def __init__(self, config: EngineCacheConfig, num_steps: int) -> None:
        self.config = config
        self.num_steps = int(num_steps)
        self.step = 0
        self.full_steps = 0
        self.cached_steps = 0
        self._accumulated = 0.0
        self._decision: bool | None = None
        self._previous_full = None
        self._last_full_delta: float | None = None
        self._baseline_delta: float | None = None
        self._just_cached = False

    def _in_window(self) -> bool:
        return (
            self.config.warmup_steps <= self.step < self.num_steps - self.config.cooldown_steps
        )

    def decide(self, means: tuple[float, float] | None) -> bool:
        """True runs every block; False reuses the engine's retained residual."""
        full = self._decide(means)
        self._decision = full
        return full

    def _decide(self, means: tuple[float, float] | None) -> bool:
        config = self.config
        if means is None or self.full_steps == 0:
            # No valid retained rows (first call, or a failed/cancelled one): a full step
            # establishes the residual anchor.
            self._accumulated = 0.0
            return True
        if not self._in_window():
            self._accumulated = 0.0
            return True
        if config.cadence > 0:
            position = self.step - config.warmup_steps
            return position % config.cadence != config.cadence - 1
        if config.online_delta_alpha > 0.0:
            if self._just_cached or self._last_full_delta is None or self._baseline_delta is None:
                return True
            return not self._last_full_delta < config.online_delta_alpha * self._baseline_delta
        distance, norm = means
        relative = float(distance) / (float(norm) + 1e-8)
        rescaled, power = 0.0, 1.0
        for coefficient in config.poly_coef:  # Difflet's ascending-power polynomial
            rescaled += coefficient * power
            power *= relative
        self._accumulated += abs(rescaled)
        if self._accumulated < config.threshold:
            return False
        self._accumulated = 0.0
        return True

    def record(self, video_prediction) -> None:
        """Account the call just made; ``video_prediction`` is its host FP32 video velocity."""
        full = self._decision is not False
        self._decision = None
        self.step += 1
        if not full:
            self.cached_steps += 1
            self._just_cached = True
            return
        self.full_steps += 1
        self._just_cached = False
        if self.config.online_delta_alpha > 0.0:
            previous = self._previous_full
            if previous is not None:
                denominator = float(previous.abs().mean()) or 1e-8
                delta = float((video_prediction - previous).abs().mean()) / denominator
                self._last_full_delta = delta
                if self._baseline_delta is None:
                    self._baseline_delta = delta
            self._previous_full = video_prediction.detach().clone()


__all__ = ["EngineCacheConfig", "EngineCachePolicy"]
