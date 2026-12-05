"""Bounded page allocator for logical Virtual L2 slots."""

from __future__ import annotations

from bisect import bisect_left, bisect_right, insort
from collections.abc import Sequence
from dataclasses import dataclass
from operator import itemgetter


_range_start = itemgetter(0)


class SlotRange(Sequence):
    """Compact immutable sequence for a contiguous allocation.

    It deliberately does not retain one Python integer per slot.  Iteration
    remains available for legacy callers, while consumers that need a tensor
    can choose when (and where) to materialize the IDs.
    """

    __slots__ = ("start", "stop")

    def __init__(self, start: int, stop: int):
        self.start = int(start)
        self.stop = int(stop)

    def __len__(self):
        return self.stop - self.start

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step != 1:
                return tuple(self)[index]
            return SlotRange(self.start + start, self.start + stop)
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        return self.start + index

    def __iter__(self):
        return iter(range(self.start, self.stop))

    def __repr__(self):
        return f"SlotRange({self.start}, {self.stop})"

    def __eq__(self, other):
        if isinstance(other, SlotRange):
            return (self.start, self.stop) == (other.start, other.stop)
        if isinstance(other, (tuple, list)):
            return tuple(self) == tuple(other)
        return NotImplemented


@dataclass(frozen=True)
class Allocation:
    slots: SlotRange
    generation: int


class VirtualPageAllocator:
    """Range/bitmap allocator that stores metadata only, never cache payload."""

    def __init__(self, capacity: int):
        if capacity < 0:
            raise ValueError("capacity must be non-negative")
        self.capacity = capacity
        # Keep interval metadata rather than one entry per logical slot.  A
        # 1 TiB logical cache may contain billions of slots.
        self._free_ranges = [(0, capacity)]
        self._allocated_ranges: list[tuple[int, int, int]] = []  # Sorted by start.
        self._next_generation = 0
        self._allocated = 0

    @property
    def allocated(self) -> int:
        return self._allocated

    @property
    def available(self) -> int:
        return self.capacity - self._allocated

    @property
    def largest_free_range(self) -> int:
        return max((end - start for start, end in self._free_ranges), default=0)

    @property
    def allocated_range_count(self) -> int:
        return len(self._allocated_ranges)

    def alloc(self, count: int) -> Allocation | None:
        if count < 0:
            raise ValueError("count must be non-negative")
        if count == 0:
            return Allocation(SlotRange(0, 0), 0)
        if count > self.available:
            return None
        start = end = None
        for range_start, range_end in self._free_ranges:
            if range_end - range_start >= count:
                start, end = range_start, range_start + count
                break
        if start is None:
            return None
        new_free = []
        for range_start, range_end in self._free_ranges:
            if (range_start, range_end) == (start, start + count):
                continue
            if range_start <= start < range_end:
                if range_start < start:
                    new_free.append((range_start, start))
                if end < range_end:
                    new_free.append((end, range_end))
            else:
                new_free.append((range_start, range_end))
        self._free_ranges = sorted(new_free)
        self._next_generation += 1
        generation = self._next_generation
        insort(self._allocated_ranges, (start, end, generation))
        self._allocated += count
        return Allocation(SlotRange(start, end), generation)

    def free(self, slots, generation: int | None = None) -> int:
        if isinstance(slots, SlotRange):
            return self._free_range(slots.start, slots.stop, generation)
        requested = sorted(int(slot) for slot in slots)
        if len(set(requested)) != len(requested):
            raise RuntimeError("duplicate virtual slot in free request")
        if not requested:
            return 0

        ranges = []
        start = end = requested[0]
        for slot in requested:
            if not 0 <= slot < self.capacity:
                raise IndexError(f"slot {slot} is outside allocator capacity")
            if slot != end:
                ranges.append((start, end))
                start = slot
            end = slot + 1
        ranges.append((start, end))
        return self._release_ranges(ranges, len(requested), generation)

    def _free_range(self, start: int, end: int, generation: int | None) -> int:
        if start < 0 or end > self.capacity or start > end:
            raise IndexError("slot range is outside allocator capacity")
        if start == end:
            return 0
        covering = bisect_right(self._allocated_ranges, start, key=_range_start) - 1
        if covering < 0 or self._allocated_ranges[covering][1] < end:
            raise RuntimeError("virtual slot range is not fully allocated")
        return self._release_ranges([(start, end)], end - start, generation)

    def _release_ranges(
        self,
        ranges: list[tuple[int, int]],
        freed: int,
        generation: int | None,
    ) -> int:
        allocated = self._allocated_ranges
        first = max(0, bisect_right(allocated, ranges[0][0], key=_range_start) - 1)
        last = bisect_left(allocated, ranges[-1][1], lo=first, key=_range_start)
        replacements = []
        release_index = 0
        release_start, release_end = ranges[release_index]

        # Walk both sorted sets together. Keep changes local until all slots
        # have been validated, including ranges that span multiple allocations.
        for start, end, current_generation in allocated[first:last]:
            cursor = start
            while release_index < len(ranges) and release_start < end:
                if release_start < cursor:
                    raise RuntimeError(f"virtual slot {release_start} is already free")
                if generation is not None and generation != current_generation:
                    raise RuntimeError("stale Virtual L2 allocation generation")
                if cursor < release_start:
                    replacements.append((cursor, release_start, current_generation))
                cursor = min(end, release_end)
                if cursor < release_end:
                    release_start = cursor
                    break
                release_index += 1
                if release_index < len(ranges):
                    release_start, release_end = ranges[release_index]
            if cursor < end:
                replacements.append((cursor, end, current_generation))
        if release_index < len(ranges):
            raise RuntimeError(f"virtual slot {release_start} is already free")

        merged = []
        for start, end in sorted(self._free_ranges + ranges):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        allocated[first:last] = replacements
        self._free_ranges = merged
        self._allocated -= freed
        return freed

    def generation(self, slot: int) -> int:
        value = int(slot)
        position = bisect_right(self._allocated_ranges, value, key=_range_start) - 1
        if position >= 0:
            _, end, generation = self._allocated_ranges[position]
            if value < end:
                return generation
        return 0

    def clear(self) -> None:
        self._free_ranges = [(0, self.capacity)]
        self._allocated_ranges.clear()
        self._allocated = 0
