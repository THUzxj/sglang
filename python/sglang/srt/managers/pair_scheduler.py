from __future__ import annotations

import math
import time
from collections import deque
from typing import Any, Deque, Iterable, List, NamedTuple, Optional, Tuple


def is_context_engineering_request(req: Any) -> bool:
    kind = getattr(req, "context_engineering_kind", None)
    if kind is not None:
        return kind == "main" or kind == "compact"
    method = getattr(req, "is_context_engineering_request", None)
    if callable(method):
        return bool(method())
    return False


def is_context_engineering_main(req: Any) -> bool:
    kind = getattr(req, "context_engineering_kind", None)
    if kind is not None:
        return kind == "main"
    method = getattr(req, "is_context_engineering_main", None)
    if callable(method):
        return bool(method())
    return False


def is_context_engineering_compact(req: Any) -> bool:
    kind = getattr(req, "context_engineering_kind", None)
    if kind is not None:
        return kind == "compact"
    method = getattr(req, "is_context_engineering_compact", None)
    if callable(method):
        return bool(method())
    return False


def context_engineering_kind(req: Any) -> str:
    kind = getattr(req, "context_engineering_kind", None)
    if not kind:
        return ""
    return kind if type(kind) is str else str(kind)


def context_engineering_pair_key(req: Any) -> Optional[str]:
    key = getattr(req, "context_engineering_pair_key", None)
    if not key:
        return None
    return key if type(key) is str else str(key)


def allow_compact_drain(req: Any) -> bool:
    value = getattr(req, "allow_compact_drain", False)
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes"}
    return bool(value)


class CompactResumeContext(NamedTuple):
    """Running-main state shared by compact resume checks in one scheduler tick."""

    main_pair_keys: frozenset[str]
    has_running_main: bool


def build_compact_resume_context(
    running_reqs: Iterable[Any],
) -> CompactResumeContext:
    """Index running main requests once for repeated compact resume checks."""

    main_pair_keys = set()
    has_running_main = False
    for running_req in running_reqs:
        if not is_context_engineering_main(running_req):
            continue
        has_running_main = True
        pair_key = context_engineering_pair_key(running_req)
        if pair_key:
            main_pair_keys.add(pair_key)
    return CompactResumeContext(frozenset(main_pair_keys), has_running_main)


def can_resume_compact_req(
    req: Any,
    running_reqs: Iterable[Any] = (),
    *,
    resume_context: Optional[CompactResumeContext] = None,
) -> bool:
    """Return whether a compact may leave either paused/retracted state."""
    if not is_context_engineering_compact(req):
        return True

    if resume_context is None:
        resume_context = build_compact_resume_context(running_reqs)

    pair_key = context_engineering_pair_key(req)
    if pair_key and pair_key in resume_context.main_pair_keys:
        return True
    if allow_compact_drain(req):
        return not resume_context.has_running_main
    return False


# Compatibility for out-of-tree users of the prototype helper.
can_resume_retracted_decode_req = can_resume_compact_req


def should_cache_paused_compact_for_kv_pressure(
    *, enable_hierarchical_cache: bool, disaggregation_mode: str
) -> bool:
    """Whether pressure retraction can hand the compact KV to HiCache.

    Unified scheduling can re-admit the request through radix matching, which
    transparently reloads an L2-only prefix.  PD decode's retracted queue has a
    different contract: it expects ``Req.kv_cache_cpu`` and restores that copy
    directly, so it must keep using its existing private host-copy path.
    """

    return enable_hierarchical_cache and disaggregation_mode == "null"


def attention_tokens(req: Any) -> int:
    return max(
        int(getattr(req, "kv_committed_len", 0) or 0),
        int(getattr(req, "context_engineering_pause_committed_len", 0) or 0),
        int(getattr(req, "seqlen", 0) or 0),
    )


def budget_attention_tokens(
    req: Any, *, compact_attention_cost_ratio: float = 1.0
) -> int:
    tokens = attention_tokens(req)
    if not is_context_engineering_compact(req):
        return tokens
    ratio = max(float(compact_attention_cost_ratio), 0.0)
    if tokens <= 0 or ratio <= 0:
        return 0
    return max(1, int(math.ceil(tokens * ratio)))


def order_prefill_waiting_queue(
    waiting_queue: Iterable[Any],
    *,
    compact_starvation_threshold_seconds: float = 60.0,
    enable_priority_scheduling: bool = False,
    schedule_low_priority_values_first: bool = False,
    now: Optional[float] = None,
) -> List[Any]:
    """Order prefill requests, allowing sufficiently older compacts ahead of mains.

    The input is assumed to have already been sorted by the normal SGLang policy
    such as priority + FCFS. Each class keeps that order. A compact may pass a
    main only when its priority is higher and it has waited at this scheduler
    for at least the configured number of seconds. Other non-compact requests
    keep their place in the original order.
    """

    queue = list(waiting_queue)
    # Keep the normal priority/FCFS order without partitioning the queue when
    # there is no compact request to prioritize.
    if not any(is_context_engineering_compact(req) for req in queue):
        return queue

    non_compacts = [req for req in queue if not is_context_engineering_compact(req)]
    compacts = [req for req in queue if is_context_engineering_compact(req)]
    if not enable_priority_scheduling:
        return non_compacts + compacts

    if now is None:
        now = time.perf_counter()
    ordered = []
    compact_index = 0
    for req in non_compacts:
        if is_context_engineering_main(req):
            while compact_index < len(compacts):
                compact = compacts[compact_index]
                compact_time = getattr(compact.time_stats, "scheduler_recv_time", 0.0)
                if (
                    compact_time <= 0
                    or now - compact_time < compact_starvation_threshold_seconds
                    or compact.priority is None
                    or req.priority is None
                    or (
                        compact.priority >= req.priority
                        if schedule_low_priority_values_first
                        else compact.priority <= req.priority
                    )
                ):
                    break
                ordered.append(compact)
                compact_index += 1
        ordered.append(req)
    ordered.extend(compacts[compact_index:])
    return ordered


def should_try_prefill_request(
    req: Any,
    *,
    can_run_reqs: Iterable[Any],
    running_reqs: Iterable[Any],
    waiting_queue: Iterable[Any],
    attention_budget: Optional[int],
    compact_attention_cost_ratio: float = 1.0,
) -> bool:
    """Return whether the scheduler should attempt to prefill this request.

    Main/foreground requests use normal admission. Compact requests are tried
    after them in queue order and may form a compact-only prefill batch; no pair
    with an active main is required. Prefill uses ordinary request resource cost
    rather than the decode compact cost ratio.
    """

    if is_context_engineering_main(req):
        return True

    if not is_context_engineering_compact(req):
        return True

    # Main/foreground requests are admitted by the normal scheduler.  Keep
    # this check before materializing the scheduler iterables: on a no-compact
    # workload this helper is called for every queued request on every tick.
    can_run_req_list = list(can_run_reqs)
    running_req_list = list(running_reqs)

    # A compact that was genuinely retracted for KV pressure must wait for its
    # paired main (or explicit compact drain).  Fresh compact requests may still
    # perform compact-only prefill as required by the pair scheduler design.
    # if getattr(req, "is_retracted", False) and not can_resume_compact_req(
    #     req, running_req_list + can_run_req_list
    # ):
    #     return False

    active_reqs = running_req_list + can_run_req_list
    if attention_budget is not None:
        used_attention_tokens = sum(
            attention_tokens(active_req) for active_req in active_reqs
        )
        if used_attention_tokens + attention_tokens(req) > attention_budget:
            return False

    return True


def select_main_turn_decode_keep_indices(
    batch_reqs: List[Any], *, max_batch_size: Optional[int]
) -> List[int]:
    """Keep at most ``max_batch_size`` CE main turns, preserving batch order.

    Foreground and compact requests are left untouched here. Compact pairing and
    its separate budgets are applied by ``select_decode_keep_indices`` after
    excess main turns have been retracted.
    """

    if max_batch_size is None:
        return list(range(len(batch_reqs)))

    keep_indices: List[int] = []
    kept_main_turns = 0
    for idx, req in enumerate(batch_reqs):
        if is_context_engineering_main(req):
            if kept_main_turns >= max_batch_size:
                continue
            kept_main_turns += 1
        keep_indices.append(idx)
    return keep_indices


def select_prebuilt_admission_indices(
    waiting_reqs: List[Any],
    running_reqs: Iterable[Any],
    *,
    available_batch_slots: int,
    main_turn_limit: Optional[int],
    admitted_main_pair_keys: Iterable[str] = (),
) -> List[int]:
    """Select requests that may enter PD decode from its waiting queue.

    A fresh compact must enter together with its paired main, or while that
    main is already running. This prevents exposing the compact's prefill
    token only to park it immediately until the main reaches decode.
    """

    if available_batch_slots <= 0:
        return []

    selected_indices: List[int] = []
    selected_ids: set[int] = set()
    active_main_turns = 0
    runnable_pair_keys = set(admitted_main_pair_keys)

    for req in running_reqs:
        if not is_context_engineering_main(req):
            continue
        active_main_turns += 1
        pair_key = context_engineering_pair_key(req)
        if pair_key:
            runnable_pair_keys.add(pair_key)

    # Select foreground and main requests first. In particular, this lets a
    # main behind its compact in transfer-completion order establish the pair.
    for idx, req in enumerate(waiting_reqs):
        if len(selected_indices) >= available_batch_slots:
            break
        if is_context_engineering_compact(req):
            continue
        if (
            main_turn_limit is not None
            and is_context_engineering_main(req)
            and active_main_turns >= main_turn_limit
        ):
            continue
        selected_indices.append(idx)
        selected_ids.add(id(req))
        if is_context_engineering_main(req):
            active_main_turns += 1
            pair_key = context_engineering_pair_key(req)
            if pair_key:
                runnable_pair_keys.add(pair_key)

    # A compact drain controls what happens after a compact has entered
    # decode; it deliberately does not bypass this initial pair rendezvous for
    # fresh compacts, but a previously-retracted compact returning from CPU
    # offload has already entered decode and may drain when no main is active.
    for idx, req in enumerate(waiting_reqs):
        if len(selected_indices) >= available_batch_slots:
            break
        if id(req) in selected_ids or not is_context_engineering_compact(req):
            continue
        pair_key = context_engineering_pair_key(req)
        if (pair_key and pair_key in runnable_pair_keys) or (
            getattr(req, "retracted_stain", False)
            and allow_compact_drain(req)
            and active_main_turns == 0
        ):
            selected_indices.append(idx)

    return selected_indices


def select_decode_keep_indices(
    batch_reqs: List[Any],
    waiting_queue: Iterable[Any],
    *,
    max_compact_batch_size: int,
    attention_budget: Optional[int],
    compact_attention_cost_ratio: float = 1.0,
) -> List[int]:
    """Select decode requests under compact-aware budget constraints.

    All main/foreground requests are kept. Paired compact requests are admitted
    only if the compact-count and attention-token budgets can cover them. A
    decode batch containing only compact requests keeps none of them unless
    explicit compact drain is enabled.
    """

    if not batch_reqs:
        return []

    # Single-pass classification of the batch to avoid repeated scans and
    # avoid budget_attention_tokens() overhead when attention_budget is None.
    compact_by_pair_key: dict[str, Deque[Tuple[int, Any]]] = {}
    non_compact_indices: List[int] = []
    main_pair_keys_in_order: List[str] = []
    has_compact = False

    for idx, req in enumerate(batch_reqs):
        if is_context_engineering_compact(req):
            has_compact = True
            pair_key = context_engineering_pair_key(req)
            if pair_key:
                compact_by_pair_key.setdefault(pair_key, deque()).append((idx, req))
        else:
            non_compact_indices.append(idx)
            if is_context_engineering_main(req):
                pair_key = context_engineering_pair_key(req)
                if pair_key:
                    main_pair_keys_in_order.append(pair_key)

    # Pair scheduling must remain enabled for mixed batches, but a no-compact
    # batch has no pair to match or budget.
    if not has_compact:
        return list(range(len(batch_reqs)))

    if not non_compact_indices:
        keep_indices: List[int] = []
        used_attention_tokens = 0
        for idx, req in enumerate(batch_reqs):
            if not allow_compact_drain(req):
                continue
            if (
                max_compact_batch_size
                and len(keep_indices) >= max_compact_batch_size
            ):
                break
            if attention_budget is not None:
                tokens = budget_attention_tokens(
                    req,
                    compact_attention_cost_ratio=compact_attention_cost_ratio,
                )
                if used_attention_tokens + tokens > attention_budget:
                    break
                used_attention_tokens += tokens
            keep_indices.append(idx)
        return keep_indices

    keep_indices = list(non_compact_indices)
    kept_compact_reqs = 0

    if attention_budget is None:
        if compact_by_pair_key:
            for pair_key in main_pair_keys_in_order:
                if (
                    max_compact_batch_size
                    and kept_compact_reqs >= max_compact_batch_size
                ):
                    break
                paired = compact_by_pair_key.get(pair_key)
                if paired:
                    compact_idx, _ = paired.popleft()
                    keep_indices.append(compact_idx)
                    kept_compact_reqs += 1
        return sorted(keep_indices)

    used_attention_tokens = sum(
        budget_attention_tokens(
            batch_reqs[idx],
            compact_attention_cost_ratio=compact_attention_cost_ratio,
        )
        for idx in non_compact_indices
    )
    if compact_by_pair_key:
        for pair_key in main_pair_keys_in_order:
            if (
                max_compact_batch_size
                and kept_compact_reqs >= max_compact_batch_size
            ):
                break
            paired = compact_by_pair_key.get(pair_key)
            if not paired:
                continue
            compact_idx, compact_req = paired.popleft()
            tokens = budget_attention_tokens(
                compact_req,
                compact_attention_cost_ratio=compact_attention_cost_ratio,
            )
            if used_attention_tokens + tokens > attention_budget:
                continue
            keep_indices.append(compact_idx)
            kept_compact_reqs += 1
            used_attention_tokens += tokens

    return sorted(keep_indices)


def select_compact_indices_after_paired_main_finished(batch_reqs: List[Any]) -> List[int]:
    """Return compact indices whose paired main request finished in this batch."""

    finished_main_pair_keys = {
        context_engineering_pair_key(req)
        for req in batch_reqs
        if is_context_engineering_main(req)
        and context_engineering_pair_key(req)
        and _is_finished(req)
    }
    if not finished_main_pair_keys:
        return []

    return [
        idx
        for idx, req in enumerate(batch_reqs)
        if is_context_engineering_compact(req)
        and not _is_finished(req)
        and not bool(getattr(req, "is_retracted", False))
        and context_engineering_pair_key(req) in finished_main_pair_keys
    ]


def _is_finished(req: Any) -> bool:
    method = getattr(req, "finished", None)
    if callable(method):
        return bool(method())
    return bool(getattr(req, "finished_reason", None))


def batch_context_engineering_stats(reqs: Iterable[Any]) -> dict[str, int]:
    main_count = 0
    compact_count = 0
    foreground_count = 0
    main_pair_keys: set[str] = set()
    compact_pair_keys: List[str] = []
    for req in reqs:
        if is_context_engineering_main(req):
            main_count += 1
            pair_key = context_engineering_pair_key(req)
            if pair_key:
                main_pair_keys.add(pair_key)
        elif is_context_engineering_compact(req):
            compact_count += 1
            pair_key = context_engineering_pair_key(req)
            if pair_key:
                compact_pair_keys.append(pair_key)
        else:
            foreground_count += 1
    paired_compacts = (
        sum(1 for pair_key in compact_pair_keys if pair_key in main_pair_keys)
        if compact_pair_keys and main_pair_keys
        else 0
    )
    return {
        "main": main_count,
        "compact": compact_count,
        "paired_compact": paired_compacts,
        "foreground": foreground_count,
    }


def batch_context_engineering_observation(reqs: Iterable[Any]) -> dict[str, Any]:
    req_list = list(reqs)
    main_pair_keys = {
        context_engineering_pair_key(req)
        for req in req_list
        if is_context_engineering_main(req) and context_engineering_pair_key(req)
    }
    observations = []
    for req in req_list:
        pair_key = context_engineering_pair_key(req)
        kind = context_engineering_kind(req)
        observations.append(
            {
                "rid": str(getattr(req, "rid", "")),
                "kind": kind,
                "pair_key": pair_key,
                "paired": bool(
                    kind == "compact" and pair_key and pair_key in main_pair_keys
                ),
                "seqlen": int(getattr(req, "seqlen", 0) or 0),
                "kv_committed_len": int(getattr(req, "kv_committed_len", 0) or 0),
            }
        )
    return {
        **batch_context_engineering_stats(req_list),
        "requests": observations,
        "pair_keys": sorted(pair_key for pair_key in main_pair_keys if pair_key),
    }
