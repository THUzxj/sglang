"""Wall-clock diagnostics for a Hybrid HiCache write using Virtual L2."""

import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime
from time import perf_counter

logger = logging.getLogger(__name__)


@dataclass
class PoolFreeTiming:
    calls: int = 0
    freed_slots: int = 0
    elapsed_ms: float = 0.0
    allocator_ms: float = 0.0
    max_allocator_ms: float = 0.0
    slots_at_max: int = 0
    allocated_ranges_at_max: int = 0


@dataclass
class WriteTiming:
    submitted: bool = False
    phase_ms: dict[str, float] = field(default_factory=dict)
    allocation_failures: list[dict] = field(default_factory=list)
    frees: dict[str, PoolFreeTiming] = field(default_factory=dict)

    def record_free(self, pool, slots, allocated_ranges, elapsed_ms, allocator_ms):
        stats = self.frees.get(pool)
        if stats is None:
            stats = self.frees[pool] = PoolFreeTiming()
        stats.calls += 1
        stats.freed_slots += slots
        stats.elapsed_ms += elapsed_ms
        stats.allocator_ms += allocator_ms
        if stats.calls == 1 or allocator_ms > stats.max_allocator_ms:
            stats.max_allocator_ms = allocator_ms
            stats.slots_at_max = slots
            stats.allocated_ranges_at_max = allocated_ranges


# Include frees from nested radix eviction callbacks in the current write only.
active_write_timing: ContextVar[WriteTiming | None] = ContextVar(
    "active_virtual_l2_write_timing", default=None
)


@contextmanager
def log_slow_write(node_id: int, kv_tokens: int, threshold_ms: int):
    timing = WriteTiming()
    token = active_write_timing.set(timing)
    start = perf_counter()
    try:
        yield timing
    finally:
        elapsed_ms = (perf_counter() - start) * 1000
        active_write_timing.reset(token)
        if elapsed_ms >= threshold_ms:
            logger.info(
                "Prefill wait: event=hicache_write_breakdown elapsed_ms=%.3f "
                "node_id=%s kv_tokens=%d detail=%s, server time: %s",
                elapsed_ms,
                node_id,
                kv_tokens,
                json.dumps(asdict(timing), separators=(",", ":")),
                datetime.now().isoformat(timespec="milliseconds"),
            )


def time_write_phase(phase: str | None, operation, *args):
    if phase is None:
        return operation(*args)
    timing = active_write_timing.get()
    if timing is None:
        return operation(*args)

    start = perf_counter()
    try:
        return operation(*args)
    finally:
        elapsed_ms = (perf_counter() - start) * 1000
        timing.phase_ms[phase] = timing.phase_ms.get(phase, 0.0) + elapsed_ms
