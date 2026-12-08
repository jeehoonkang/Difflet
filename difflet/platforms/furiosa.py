"""Furiosa RNGD serving platform."""

from __future__ import annotations

import os
import resource

from difflet.platforms.base import Platform, PlatformCapabilities

RNGD_CHIP_COUNT = 4
RNGD_PE_COUNT = 8
_VISIBLE_CHIPS_ENV = "FURIOSA_VISIBLE_CHIPS"


def visible_chip_ids() -> tuple[int, ...]:
    raw = os.environ.get(_VISIBLE_CHIPS_ENV, "").strip()
    try:
        chips = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError(
            f"{_VISIBLE_CHIPS_ENV} must be a comma-separated list of chip IDs"
        ) from exc
    if (
        len(chips) != RNGD_CHIP_COUNT
        or len(set(chips)) != RNGD_CHIP_COUNT
        or min(chips, default=-1) < 0
    ):
        raise ValueError(
            f"MiniMax-H3 requires exactly {RNGD_CHIP_COUNT} distinct nonnegative IDs "
            f"in {_VISIBLE_CHIPS_ENV}"
        )
    return chips


def _raise_open_file_limit() -> None:
    """The engine page-locks each resident weight piece as its own DMA-buf file descriptor
    (about 1.6k for MiniMax-H3), so the common 1024 soft limit fails the load with "cannot
    page-lock". Raise the soft limit to the hard one, as vLLM does at startup."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = hard if hard != resource.RLIM_INFINITY else max(soft, 1 << 20)
    if soft == resource.RLIM_INFINITY or soft >= target:
        return
    resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))


class FuriosaPlatform(Platform):
    name = "furiosa"
    display_name = "Furiosa RNGD"
    capabilities = PlatformCapabilities(
        requires_aot=False,
        single_process_multi_core=True,
        supports_torchrun_mpmd=False,
        flow="furiosa",
        parallel_modes=frozenset({"tp"}),
        device_unit="RNGD chips",
    )

    def prepare_runtime(self, parallel) -> None:
        del parallel
        chips = visible_chip_ids()
        _raise_open_file_limit()
        print(
            f"[difflet serve] Furiosa RNGD chips {chips}; using all {RNGD_PE_COUNT} PEs per chip",
            flush=True,
        )

    def default_tp_degree(self) -> int:
        return RNGD_CHIP_COUNT


def create_platform() -> FuriosaPlatform:
    return FuriosaPlatform()


__all__ = [
    "FuriosaPlatform",
    "RNGD_CHIP_COUNT",
    "RNGD_PE_COUNT",
    "create_platform",
    "visible_chip_ids",
]
