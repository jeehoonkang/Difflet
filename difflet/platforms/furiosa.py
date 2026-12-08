"""Furiosa RNGD serving platform."""

from __future__ import annotations

import os
import resource

from difflet.platforms.base import Platform, PlatformCapabilities

RNGD_CHIP_COUNT = 4
RNGD_PE_COUNT = 8
_VISIBLE_CHIPS_ENV = "FURIOSA_VISIBLE_CHIPS"


def visible_chip_ids() -> tuple[int, ...]:
    """The chips ``FURIOSA_VISIBLE_CHIPS`` lists: one group of four per resident replica."""
    raw = os.environ.get(_VISIBLE_CHIPS_ENV, "").strip()
    try:
        chips = tuple(int(part.strip()) for part in raw.split(",") if part.strip())
    except ValueError as exc:
        raise ValueError(
            f"{_VISIBLE_CHIPS_ENV} must be a comma-separated list of chip IDs"
        ) from exc
    if (
        not chips
        or len(chips) % RNGD_CHIP_COUNT
        or len(set(chips)) != len(chips)
        or min(chips) < 0
    ):
        raise ValueError(
            f"MiniMax-H3 requires distinct nonnegative IDs in {_VISIBLE_CHIPS_ENV}, "
            f"{RNGD_CHIP_COUNT} per resident replica"
        )
    return chips


def replica_positions(index: int) -> tuple[int, ...]:
    """Positions in ``FURIOSA_VISIBLE_CHIPS`` of replica ``index``'s four chips."""
    start = int(index) * RNGD_CHIP_COUNT
    return tuple(range(start, start + RNGD_CHIP_COUNT))


def bind_replica_chips(positions) -> tuple[int, ...]:
    """Narrow ``FURIOSA_VISIBLE_CHIPS`` to the chips at ``positions`` of the inherited list, so
    a replica's engine opens its own four chips as positions 0..3. Run in the worker process."""
    chips = visible_chip_ids()
    positions = tuple(int(position) for position in positions)
    if len(positions) != RNGD_CHIP_COUNT or any(
        position < 0 or position >= len(chips) for position in positions
    ):
        raise ValueError(
            f"replica chip positions {positions} do not fit {_VISIBLE_CHIPS_ENV}={chips}"
        )
    selected = tuple(chips[position] for position in positions)
    os.environ[_VISIBLE_CHIPS_ENV] = ",".join(str(chip) for chip in selected)
    return selected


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
        if len(chips) != RNGD_CHIP_COUNT:
            raise ValueError(
                f"a MiniMax-H3 worker opens {RNGD_CHIP_COUNT} chips; it sees {chips}"
            )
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
    "bind_replica_chips",
    "create_platform",
    "replica_positions",
    "visible_chip_ids",
]
