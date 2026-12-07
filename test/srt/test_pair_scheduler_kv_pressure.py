from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import sglang.srt.disaggregation.decode as decode_module
import sglang.srt.managers.schedule_batch as schedule_batch
import sglang.srt.managers.scheduler as scheduler_module
from sglang.srt.disaggregation.utils import DisaggregationMode


class _FakeReq:
    def __init__(self):
        self.reset_count = 0

    def finished(self):
        return False

    def reset_for_retract(self):
        self.reset_count += 1


def test_release_req_can_transfer_pressure_victim_to_radix(monkeypatch):
    req = _FakeReq()
    cache_calls = []
    evict_calls = []

    monkeypatch.setattr(
        schedule_batch,
        "release_kv_cache",
        lambda actual_req, tree_cache, is_insert: cache_calls.append(
            (actual_req, tree_cache, is_insert)
        ),
    )
    monkeypatch.setattr(
        schedule_batch,
        "evict_from_tree_cache",
        lambda tree_cache, num_tokens: evict_calls.append((tree_cache, num_tokens)),
    )
    monkeypatch.setattr(
        schedule_batch.envs.SGLANG_RETRACT_DECODE_STEPS, "get", lambda: 2
    )

    tree_cache = object()
    schedule_batch.release_req(
        req=req,
        remaing_req_count=3,
        server_args=SimpleNamespace(disaggregation_mode="null"),
        req_to_token_pool=object(),
        token_to_kv_pool_allocator=object(),
        tree_cache=tree_cache,
        hisparse_coordinator=None,
        offload_kv=False,
        insert_into_radix_cache=True,
    )

    assert cache_calls == [(req, tree_cache, True)]
    assert evict_calls == [(tree_cache, 6)]
    assert req.reset_count == 1


def test_radix_evictable_pause_detaches_pd_req_without_cpu_offload(monkeypatch):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.metrics_reporter = MagicMock()
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.tree_cache = object()

    req = MagicMock()
    req.output_ids = [11, 22]
    req.effective_kv_committed_len.return_value = 17

    release_calls = []
    monkeypatch.setattr(
        scheduler_module,
        "release_kv_cache",
        lambda actual_req, tree_cache, is_insert: release_calls.append(
            (actual_req, tree_cache, is_insert)
        ),
    )

    scheduler._park_compact_in_radix_cache(req)

    assert req.output_ids == [11]
    assert req.pd_rebootstrap_forced_output_id == 22
    assert req.pd_rebootstrap_in_progress is True
    assert release_calls == [(req, scheduler.tree_cache, True)]
    req.detach_gpu_state_for_cache_pause.assert_called_once_with(17)
    assert req.is_context_engineering_paused is True
    assert req.is_context_engineering_cache_paused is True


def test_radix_evictable_pause_pins_mamba_checkpoint_on_host(monkeypatch):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.metrics_reporter = MagicMock()
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(page_size=16)
    host_pool = SimpleNamespace(available_size=lambda: 100)
    mamba_host = SimpleNamespace(available_size=lambda: 1)
    host_lock = object()
    tree_cache = MagicMock()
    tree_cache.supports_mamba.return_value = True
    tree_cache.cache_controller.mem_pool_host = host_pool
    tree_cache.components[scheduler_module.ComponentType.MAMBA]._mamba_pool_host = (
        mamba_host
    )
    tree_cache.protect_cache_paused_node.return_value = host_lock
    scheduler.tree_cache = tree_cache

    req = MagicMock()
    req.origin_input_ids = list(range(31))
    req.output_ids = [11, 22]
    req.effective_kv_committed_len.return_value = 32
    req.last_node = 7
    monkeypatch.setattr(
        scheduler_module,
        "get_exec",
        lambda: SimpleNamespace(mamba=SimpleNamespace(enable_linear_replayssm=False)),
    )
    release_calls = []

    def release(actual_req, actual_cache, is_insert):
        release_calls.append((actual_req, actual_cache, is_insert))
        assert actual_req.is_context_engineering_cache_parking is True

    monkeypatch.setattr(scheduler_module, "release_kv_cache", release)

    assert scheduler._park_compact_in_radix_cache(req) is True
    assert release_calls == [(req, tree_cache, True)]
    tree_cache.protect_cache_paused_node.assert_called_once_with(7)
    req.detach_gpu_state_for_cache_pause.assert_called_once_with(32)
    assert req.output_ids == [11, 22]
    assert req.context_engineering_pause_node == 7
    assert req.context_engineering_pause_host_lock is host_lock
    assert req.context_engineering_pause_pending_token_id == 22
    assert req.is_context_engineering_cache_parking is False


def test_radix_evictable_pause_rejects_missing_host_backup(monkeypatch):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(page_size=16)
    tree_cache = MagicMock()
    tree_cache.supports_mamba.return_value = True
    tree_cache.cache_controller.mem_pool_host.available_size.return_value = 100
    tree_cache.components[
        scheduler_module.ComponentType.MAMBA
    ]._mamba_pool_host.available_size.return_value = 1
    tree_cache.protect_cache_paused_node.return_value = None
    scheduler.tree_cache = tree_cache

    req = MagicMock()
    req.rid = "strict-host-backup"
    req.origin_input_ids = list(range(31))
    req.output_ids = [11, 22]
    req.effective_kv_committed_len.return_value = 32
    req.last_node = 7
    monkeypatch.setattr(
        scheduler_module,
        "get_exec",
        lambda: SimpleNamespace(mamba=SimpleNamespace(enable_linear_replayssm=False)),
    )
    monkeypatch.setattr(
        scheduler_module, "release_kv_cache", lambda *args, **kwargs: None
    )

    with pytest.raises(RuntimeError, match="protected host backup"):
        scheduler._park_compact_in_radix_cache(req)

    req.detach_gpu_state_for_cache_pause.assert_not_called()
    assert req.is_context_engineering_cache_parking is False


def test_finalize_pending_compact_pause_after_result_commit(monkeypatch):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.pending_compact_pause_queue = []
    scheduler.paused_compact_queue = []
    scheduler.metrics_reporter = SimpleNamespace(num_paused_reqs=0)

    req = SimpleNamespace(
        req_pool_idx=3,
        is_context_engineering_pause_pending=True,
        finished=lambda: False,
    )
    scheduler.pending_compact_pause_queue.append(req)
    park_calls = []
    monkeypatch.setattr(
        scheduler,
        "_park_compact_in_radix_cache",
        lambda actual_req: park_calls.append(actual_req) or True,
    )

    scheduler._finalize_pending_compact_pauses(SimpleNamespace(reqs=[req]))

    assert park_calls == [req]
    assert req.is_context_engineering_pause_pending is False
    assert scheduler.pending_compact_pause_queue == []
    assert scheduler.paused_compact_queue == [req]
    assert scheduler.metrics_reporter.num_paused_reqs == 1


def test_finalize_pending_compact_pause_keeps_gpu_ownership_on_park_failure(
    monkeypatch,
):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.pending_compact_pause_queue = []
    scheduler.paused_compact_queue = []
    scheduler.metrics_reporter = SimpleNamespace(num_paused_reqs=0)

    req = SimpleNamespace(
        req_pool_idx=3,
        is_context_engineering_pause_pending=True,
        is_context_engineering_paused=False,
        finished=lambda: False,
    )
    scheduler.pending_compact_pause_queue.append(req)
    monkeypatch.setattr(
        scheduler, "_park_compact_in_radix_cache", lambda actual_req: False
    )

    scheduler._finalize_pending_compact_pauses(SimpleNamespace(reqs=[req]))

    assert req.is_context_engineering_pause_pending is False
    assert req.is_context_engineering_paused is True
    assert req.req_pool_idx == 3
    assert scheduler.paused_compact_queue == [req]
    assert scheduler.metrics_reporter.num_paused_reqs == 1


def test_finalize_pending_compact_pause_skips_finished_request(monkeypatch):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.pending_compact_pause_queue = []
    scheduler.paused_compact_queue = []
    scheduler.metrics_reporter = SimpleNamespace(num_paused_reqs=0)

    req = SimpleNamespace(
        req_pool_idx=None,
        is_context_engineering_pause_pending=True,
        finished=lambda: True,
    )
    scheduler.pending_compact_pause_queue.append(req)
    park = MagicMock()
    monkeypatch.setattr(scheduler, "_park_compact_in_radix_cache", park)

    scheduler._finalize_pending_compact_pauses(SimpleNamespace(reqs=[req]))

    park.assert_not_called()
    assert req.is_context_engineering_pause_pending is False
    assert scheduler.pending_compact_pause_queue == []
    assert scheduler.paused_compact_queue == []
    assert scheduler.metrics_reporter.num_paused_reqs == 0


def test_radix_pause_is_deferred_until_decode_result_commit(monkeypatch):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.enable_overlap = True
    scheduler.server_args = SimpleNamespace(
        enable_pair_scheduler=True,
        context_engineering_compact_pause_mode="radix_evictable",
        context_engineering_compact_decode_max_batch_size=1,
        context_engineering_decode_attention_token_budget=None,
        context_engineering_compact_attention_cost_ratio=1.0,
    )
    scheduler.waiting_queue = []
    scheduler.pending_compact_pause_queue = []
    scheduler.paused_compact_queue = []
    scheduler.metrics_reporter = SimpleNamespace(num_paused_reqs=0)

    main_req = SimpleNamespace(is_context_engineering_compact=lambda: False)
    compact_req = SimpleNamespace(
        rid="compact",
        is_context_engineering_compact=lambda: True,
        is_context_engineering_pause_pending=False,
    )
    batch = SimpleNamespace(reqs=[main_req, compact_req])
    kept_indices = []

    def filter_batch(*, keep_indices):
        kept_indices.extend(keep_indices)
        batch.reqs = [batch.reqs[i] for i in keep_indices]

    batch.filter_batch = filter_batch
    monkeypatch.setattr(
        scheduler_module,
        "select_decode_keep_indices",
        lambda *args, **kwargs: [0],
    )
    park = MagicMock()
    monkeypatch.setattr(scheduler, "_park_compact_in_radix_cache", park)

    assert scheduler._retract_compact_decode_over_budget(batch) == []

    park.assert_not_called()
    assert kept_indices == [0]
    assert batch.reqs == [main_req]
    assert compact_req.is_context_engineering_pause_pending is True
    assert scheduler.pending_compact_pause_queue == [compact_req]
    assert scheduler.paused_compact_queue == []
    assert scheduler.metrics_reporter.num_paused_reqs == 0


def test_local_compact_resume_waits_for_a_free_slot_on_every_rank(monkeypatch):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.max_running_requests = 4
    scheduler.server_args = SimpleNamespace(
        context_engineering_compact_decode_max_batch_size=4,
        context_engineering_decode_attention_token_budget=None,
        context_engineering_compact_attention_cost_ratio=1.0,
    )
    scheduler.metrics_reporter = MagicMock()
    scheduler.waiting_queue = []
    monkeypatch.setattr(scheduler, "_gpu_resident_compact_pause_enabled", lambda: False)
    monkeypatch.setattr(scheduler, "_radix_evictable_compact_pause_enabled", lambda: True)
    monkeypatch.setattr(scheduler_module, "can_resume_compact_req", lambda *a, **kw: True)
    monkeypatch.setattr(
        scheduler_module,
        "select_decode_keep_indices",
        lambda reqs, *args, **kwargs: range(len(reqs)),
    )

    compact_reqs = [
        SimpleNamespace(
            rid=f"compact-{index}",
            req_pool_idx=None,
            is_context_engineering_paused=True,
            is_context_engineering_cache_paused=True,
            context_engineering_pause_node=index,
            context_engineering_pause_committed_len=16,
        )
        for index in range(3)
    ]
    scheduler.paused_compact_queue = compact_reqs.copy()
    queue = decode_module.DecodePreallocQueue.__new__(decode_module.DecodePreallocQueue)
    queue.pending_compact_resumes = {}
    queue.req_to_token_pool = SimpleNamespace(available_size=lambda: 2)
    queue.tree_cache = MagicMock()
    queue.tree_cache._all_reduce_attn_groups.side_effect = lambda slots, op: slots.zero_()
    queue.restore_cache_paused_req = MagicMock(side_effect=[False, True])
    scheduler.disagg_decode_prealloc_queue = queue
    build_batch = MagicMock()
    monkeypatch.setattr(scheduler, "_build_gpu_resident_decode_batch", build_batch)
    batch = MagicMock()
    batch.reqs = []
    batch.is_empty.return_value = False

    assert scheduler._resume_paused_compacts(batch) is batch
    queue.restore_cache_paused_req.assert_not_called()
    assert scheduler.paused_compact_queue == compact_reqs

    queue.tree_cache._all_reduce_attn_groups.side_effect = (
        lambda slots, op: slots.fill_(1)
    )
    assert scheduler._resume_paused_compacts(batch) is batch
    attempted = [
        call.args[0] for call in queue.restore_cache_paused_req.call_args_list
    ]
    assert attempted == compact_reqs[:2]
    build_batch.assert_called_once_with([compact_reqs[1]])
    assert scheduler.paused_compact_queue == [compact_reqs[0], compact_reqs[2]]
    assert compact_reqs[1].is_context_engineering_paused is False
    assert queue.tree_cache._all_reduce_attn_groups.call_count == 2


@pytest.mark.parametrize("shortfall", [None, "local", "peer"])
def test_local_cache_resume_preserves_radix_ownership(monkeypatch, shortfall):
    node_id = 7
    host_tokens = 16 if shortfall else 0
    committed_len = 16 + host_tokens
    mamba_match = SimpleNamespace(best_match_node=node_id)
    full_match = SimpleNamespace(
        device_indices=torch.arange(16, dtype=torch.int64),
        host_hit_length=host_tokens,
        last_device_node=node_id,
    )
    monkeypatch.setattr(
        decode_module,
        "match_prefix_for_req",
        lambda *args, match_full_kv_only=False, **kwargs: (
            full_match if match_full_kv_only else mamba_match
        ),
    )

    lock = MagicMock()
    lock.swa_uuid_for_lock = None
    lock.skip_lock_node_ids = None
    host_lock = object()
    tree_core = MagicMock()
    tree_core.get_component_device_value.return_value = torch.tensor(
        [3], dtype=torch.int64
    )
    tree_core.component_has_host_value_only.return_value = False
    tree_cache = MagicMock()
    tree_cache.tree_core = tree_core
    tree_cache.inc_lock_ref.return_value = lock
    tree_cache.full_evictable_size.return_value = host_tokens
    tree_cache.mamba_evictable_size.return_value = 0

    mamba_pool = MagicMock()
    req_pool = SimpleNamespace(
        available_size=lambda: 1,
        enable_mamba_extra_buffer=False,
        mamba_allocator=SimpleNamespace(available_size=lambda: 1),
        mamba_ckpt_pool=None,
        mamba_pool=mamba_pool,
        translate_mamba_indices=lambda value: value,
    )
    req = SimpleNamespace(
        rid="local-resume",
        origin_input_ids=list(range(committed_len)),
        output_ids=[],
        context_engineering_pause_committed_len=committed_len,
        context_engineering_pause_pending_token_id=9,
        context_engineering_pause_node=node_id,
        context_engineering_pause_host_lock=host_lock,
        is_context_engineering_cache_paused=True,
        is_retracted=True,
        cache_protected_len=0,
        mamba_pool_idx=None,
        mamba_needs_clear=True,
        kv_committed_len=0,
    )

    queue = decode_module.DecodePreallocQueue.__new__(decode_module.DecodePreallocQueue)
    queue.pending_compact_resumes = {}
    queue.tp_rank = 0
    queue.scheduler = SimpleNamespace(enable_decode_hicache=True)
    tree_cache.ongoing_load_back = {}
    queue.req_to_token_pool = req_pool
    queue.tree_cache = tree_cache
    queue.transfer_queue = MagicMock()
    queue.transfer_queue._try_hicache_queue_load_back.return_value = False
    allocator = SimpleNamespace(page_size=16, available_size=MagicMock())
    allocator.available_size.return_value = 0
    queue.token_to_kv_pool_allocator = allocator

    def preallocate(*args):
        req.mamba_pool_idx = torch.tensor(4, dtype=torch.int64)
        return torch.empty(0, dtype=torch.int64)

    queue._pre_alloc = MagicMock(side_effect=preallocate)
    release = MagicMock()
    monkeypatch.setattr(decode_module, "release_kv_cache", release)
    req.detach_gpu_state_for_cache_pause = MagicMock()

    if shortfall:
        # The estimate admits the request. After preallocation a rank still
        # lacks one page, even though no new KV was allocated for the request.
        allocator.available_size.side_effect = [0, 0 if shortfall == "local" else 16]
        if shortfall == "peer":

            def reduce_capacity(flag, op):
                if tree_cache._all_reduce_attn_groups.call_count == 2:
                    flag.zero_()

            tree_cache._all_reduce_attn_groups.side_effect = reduce_capacity

        assert queue.restore_cache_paused_req(req) is False
        release.assert_called_once_with(req, tree_cache, is_insert=False)
        req.detach_gpu_state_for_cache_pause.assert_called_once_with(committed_len)
        tree_cache.dec_host_lock_refs.assert_not_called()
        queue.transfer_queue._try_hicache_queue_load_back.assert_not_called()
        assert req.context_engineering_pause_host_lock is host_lock
        assert req.is_context_engineering_cache_paused is True
        allocator.available_size.side_effect = None
        allocator.available_size.return_value = host_tokens

    if host_tokens:
        assert queue.restore_cache_paused_req(req) is False
        pending = queue.pending_compact_resumes[req.rid]
        assert pending.hicache_restore_status == decode_module.HiCacheRestoreResult.PENDING
        assert queue.restore_cache_paused_req(req) is False
        tree_cache.dec_host_lock_refs.assert_not_called()
        mamba_pool.copy_from.assert_not_called()
        pending.hicache_restore_status = decode_module.HiCacheRestoreResult.READY
        queue.advance_compact_resumes()
        assert queue.compact_resume_ready(req)

    assert queue.restore_cache_paused_req(req) is True
    assert not queue.pending_compact_resumes

    assert req.output_ids == [9]
    assert req.cache_protected_len == committed_len
    assert req.kv_committed_len == committed_len
    assert req.is_context_engineering_cache_paused is False
    tree_cache.dec_host_lock_refs.assert_called_once_with(host_lock)
    mamba_pool.copy_from.assert_called_once()


def test_resume_paused_compacts_skips_collective_when_all_mains_already_paired(
    monkeypatch,
):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.disaggregation_mode = scheduler_module.DisaggregationMode.DECODE
    scheduler.max_running_requests = 4
    scheduler.waiting_queue = []
    scheduler.metrics_reporter = MagicMock()
    scheduler.server_args = SimpleNamespace(
        enable_pair_scheduler=True,
        context_engineering_compact_pause_mode="radix_evictable",
        context_engineering_compact_decode_max_batch_size=2,
        context_engineering_decode_attention_token_budget=None,
        context_engineering_compact_attention_cost_ratio=1.0,
    )
    select_spy = MagicMock()
    monkeypatch.setattr(scheduler_module, "select_decode_keep_indices", select_spy)

    main_a = SimpleNamespace(
        rid="main-a",
        context_engineering_kind="main",
        context_engineering_pair_key="a",
    )
    compact_a_running = SimpleNamespace(
        rid="compact-a-running",
        context_engineering_kind="compact",
        context_engineering_pair_key="a",
    )
    compact_a_paused = SimpleNamespace(
        rid="compact-a-paused",
        context_engineering_kind="compact",
        context_engineering_pair_key="a",
        req_pool_idx=None,
        is_context_engineering_paused=True,
        is_context_engineering_cache_paused=True,
        context_engineering_pause_node=1,
        context_engineering_pause_committed_len=16,
    )
    scheduler.paused_compact_queue = [compact_a_paused]
    queue = decode_module.DecodePreallocQueue.__new__(decode_module.DecodePreallocQueue)
    queue.pending_compact_resumes = {}
    queue.compact_resume_free_req_slots = MagicMock(return_value=1)
    queue.restore_cache_paused_req = MagicMock()
    scheduler.disagg_decode_prealloc_queue = queue

    batch = MagicMock()
    batch.reqs = [main_a, compact_a_running]

    assert scheduler._resume_paused_compacts(batch) is batch
    queue.compact_resume_free_req_slots.assert_not_called()
    queue.restore_cache_paused_req.assert_not_called()
    select_spy.assert_not_called()


def test_resume_paused_compacts_skips_selection_when_free_slots_zero(monkeypatch):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.disaggregation_mode = scheduler_module.DisaggregationMode.DECODE
    scheduler.max_running_requests = 4
    scheduler.waiting_queue = []
    scheduler.metrics_reporter = MagicMock()
    scheduler.server_args = SimpleNamespace(
        enable_pair_scheduler=True,
        context_engineering_compact_pause_mode="radix_evictable",
        context_engineering_compact_decode_max_batch_size=2,
        context_engineering_decode_attention_token_budget=1024,
        context_engineering_compact_attention_cost_ratio=1.0,
    )
    select_spy = MagicMock()
    monkeypatch.setattr(scheduler_module, "select_decode_keep_indices", select_spy)

    main_a = SimpleNamespace(
        rid="main-a",
        context_engineering_kind="main",
        context_engineering_pair_key="a",
    )
    compact_a_paused = SimpleNamespace(
        rid="compact-a-paused",
        context_engineering_kind="compact",
        context_engineering_pair_key="a",
        req_pool_idx=None,
        is_context_engineering_paused=True,
        is_context_engineering_cache_paused=True,
        context_engineering_pause_node=1,
        context_engineering_pause_committed_len=16,
    )
    scheduler.paused_compact_queue = [compact_a_paused]
    queue = decode_module.DecodePreallocQueue.__new__(decode_module.DecodePreallocQueue)
    queue.pending_compact_resumes = {}
    queue.compact_resume_free_req_slots = MagicMock(return_value=0)
    queue.restore_cache_paused_req = MagicMock()
    scheduler.disagg_decode_prealloc_queue = queue

    batch = MagicMock()
    batch.reqs = [main_a]

    assert scheduler._resume_paused_compacts(batch) is batch
    queue.compact_resume_free_req_slots.assert_called_once()
    select_spy.assert_not_called()
    queue.restore_cache_paused_req.assert_not_called()


def test_retract_compact_decode_over_budget_caches_clean_batch_without_attention_budget(
    monkeypatch,
):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.waiting_queue = []
    scheduler.metrics_reporter = MagicMock()
    scheduler.server_args = SimpleNamespace(
        enable_pair_scheduler=True,
        context_engineering_compact_decode_max_batch_size=2,
        context_engineering_decode_attention_token_budget=None,
        context_engineering_compact_attention_cost_ratio=1.0,
    )
    monkeypatch.setattr(scheduler, "_pair_scheduler_active", lambda reqs=None: True)
    real_select = scheduler_module.select_decode_keep_indices
    select_spy = MagicMock(side_effect=real_select)
    monkeypatch.setattr(scheduler_module, "select_decode_keep_indices", select_spy)

    main_a = SimpleNamespace(
        rid="main-a",
        context_engineering_kind="main",
        context_engineering_pair_key="a",
    )
    compact_a = SimpleNamespace(
        rid="compact-a",
        context_engineering_kind="compact",
        context_engineering_pair_key="a",
    )
    batch = SimpleNamespace(reqs=[main_a, compact_a])

    assert scheduler._retract_compact_decode_over_budget(batch) == []
    assert select_spy.call_count == 1

    # Unchanged clean batch hits cache and skips select_decode_keep_indices.
    assert scheduler._retract_compact_decode_over_budget(batch) == []
    assert select_spy.call_count == 1

    # Bumping pair metadata version invalidates the cache.
    scheduler._pair_metadata_version = 1
    assert scheduler._retract_compact_decode_over_budget(batch) == []
    assert select_spy.call_count == 2


def test_pop_preallocated_reserves_req_slots_for_resumable_paused_compacts():
    queue = decode_module.DecodePreallocQueue.__new__(decode_module.DecodePreallocQueue)
    queue.pp_size = 1
    queue.pending_compact_resumes = {}
    queue.pending_reqs = []
    queue.num_reserved_decode_tokens = 0
    queue.transfer_backend = None
    queue._resolve_pending_reqs = MagicMock()
    queue._update_handshake_waiters = MagicMock()
    queue._uses_swa_tail_prealloc = MagicMock(return_value=False)
    queue._allocatable_token_budgets = MagicMock(return_value=10**9)
    queue._hicache_pending_restore_tokens = MagicMock(return_value=0)
    queue._rebootstrap_prefill_len = MagicMock(return_value=16)
    queue._pre_alloc_fill_len = MagicMock(return_value=16)
    queue._pre_alloc = MagicMock(return_value=None)  # Stops right after reaching pre_alloc

    # max_running=4, main_turn_limit=2 -> compact_slot_budget=2.
    # Currently 2 mains running, 1 paused compact matches main-0, 1 free req slot left.
    running_mains = [
        SimpleNamespace(
            rid="main-0",
            context_engineering_kind="main",
            context_engineering_pair_key="p0",
            origin_input_ids=[1] * 16,
            output_ids=[],
        ),
        SimpleNamespace(
            rid="main-1",
            context_engineering_kind="main",
            context_engineering_pair_key="p1",
            origin_input_ids=[1] * 16,
            output_ids=[],
        ),
    ]
    paused_compact = SimpleNamespace(
        rid="paused-compact-0",
        context_engineering_kind="compact",
        context_engineering_pair_key="p0",
    )
    excess_main = decode_module.DecodeRequest(
        req=SimpleNamespace(
            rid="main-excess",
            context_engineering_kind="main",
            context_engineering_pair_key="p2",
            finished_reason=None,
            sampling_params=SimpleNamespace(max_new_tokens=16),
            origin_input_ids=[1] * 16,
            output_ids=[],
            kv=None,
            kv_committed_len=0,
        ),
        kv_receiver=None,
        waiting_for_input=True,
    )
    queued_compact = decode_module.DecodeRequest(
        req=SimpleNamespace(
            rid="compact-queued",
            context_engineering_kind="compact",
            context_engineering_pair_key="p1",
            finished_reason=None,
            sampling_params=SimpleNamespace(max_new_tokens=16),
            origin_input_ids=[1] * 16,
            output_ids=[],
            kv=None,
            kv_committed_len=0,
        ),
        kv_receiver=None,
        waiting_for_input=True,
    )

    queue.queue = [excess_main, queued_compact]
    queue.transfer_queue = SimpleNamespace(queue=[])
    queue.req_to_token_pool = SimpleNamespace(
        size=4,
        available_size=lambda: 1,
        free=MagicMock(),
    )
    queue.req_to_metadata_buffer_idx_allocator = SimpleNamespace(
        available_size=lambda: 10
    )
    queue.token_to_kv_pool_allocator = SimpleNamespace(page_size=16)
    queue.scheduler = SimpleNamespace(
        _pair_scheduler_active=lambda: True,
        max_running_requests=4,
        enable_priority_scheduling=False,
        enable_hisparse=False,
        enable_decode_hicache=False,
        running_batch=SimpleNamespace(reqs=running_mains),
        waiting_queue=[],
        paused_compact_queue=[paused_compact],
        server_args=SimpleNamespace(
            disaggregation_decode_enable_radix_cache=False,
            context_engineering_main_turn_decode_max_batch_size=2,
            context_engineering_compact_decode_max_batch_size=2,
        ),
    )

    queue.pop_preallocated()

    # Excess main was skipped (continue), while queued compact reached _pre_alloc!
    assert queue._pre_alloc.call_count == 1
    assert queue._pre_alloc.call_args.args[0] is queued_compact.req


def test_compute_mrope_positions_vectorized_pure_text_decode(monkeypatch):
    import sglang.srt.model_executor.forward_batch_info as fbi_module
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    monkeypatch.setattr(
        fbi_module,
        "get_exec",
        lambda: SimpleNamespace(deterministic=SimpleNamespace(rl_on_policy_target=None)),
    )

    model_runner = SimpleNamespace(device="cpu")
    for bs in (1, 16, 64):
        seq_lens = torch.arange(10, 10 + bs, dtype=torch.int32)
        fb = ForwardBatch.__new__(ForwardBatch)
        fb.forward_mode = ForwardMode.DECODE
        fb.seq_lens = seq_lens
        fb.seq_lens_cpu = seq_lens.clone()
        fb.mrope_positions = None
        batch = SimpleNamespace(
            multimodal_inputs=[None] * bs,
            reqs=[SimpleNamespace(rl_on_policy_target=None) for _ in range(bs)],
        )
        fb._compute_mrope_positions(model_runner, batch)
        expected = (seq_lens.to(torch.int64) - 1).unsqueeze(0).expand(3, bs)
        assert fb.mrope_positions.shape == (3, bs)
        assert fb.mrope_positions.dtype == torch.int64
        assert torch.equal(fb.mrope_positions, expected)

    # Multimodal input must still take the per-request fallback path.
    fb_mm = ForwardBatch.__new__(ForwardBatch)
    fb_mm.forward_mode = ForwardMode.DECODE
    fb_mm.seq_lens = torch.tensor([12], dtype=torch.int32)
    fb_mm.seq_lens_cpu = torch.tensor([12], dtype=torch.int32)
    fb_mm.mrope_positions = None
    batch_mm = SimpleNamespace(
        multimodal_inputs=[
            SimpleNamespace(
                mrope_positions=None,
                mrope_position_delta=torch.tensor(5, dtype=torch.int64),
                mrope_position_delta_repeated_cache=None,
            )
        ],
        reqs=[SimpleNamespace(rl_on_policy_target=None)],
    )
    fb_mm._compute_mrope_positions(model_runner, batch_mm)
    expected_mm = torch.full((3, 1), 16, dtype=torch.int64)
    assert torch.equal(fb_mm.mrope_positions, expected_mm)


def test_unified_radix_cache_unfinished_req_skips_redundant_match_prefix(monkeypatch):
    from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.components import (
        BASE_COMPONENT_TYPE,
        ComponentType,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    req_to_token = torch.zeros((4, 32), dtype=torch.int64)
    req_to_token[0, :16] = torch.arange(100, 116, dtype=torch.int64)
    write_calls = []

    class FakeReqPool:
        def __init__(self):
            self.req_to_token = req_to_token

        def write(self, indices, values):
            write_calls.append((indices, values.clone()))
            self.req_to_token[indices] = values

    class FakeAllocator:
        def __init__(self):
            self.device = torch.device("cpu")
            self.freed = []

        def free(self, indices):
            self.freed.append(indices)

    req_pool = FakeReqPool()
    allocator = FakeAllocator()
    params = CacheInitParams(
        disable=False,
        req_to_token_pool=req_pool,
        token_to_kv_pool_allocator=allocator,
        page_size=4,
        tree_components=(ComponentType.FULL,),
    )
    cache = UnifiedRadixCache(params)

    # First cache_unfinished_req: full_kv_only=True should skip match_prefix.
    match_spy = MagicMock(side_effect=cache.match_prefix)
    monkeypatch.setattr(cache, "match_prefix", match_spy)

    tokens = list(range(1, 17))
    req = SimpleNamespace(
        rid="req-1",
        req_pool_idx=0,
        fill_ids=tokens,
        get_fill_ids=lambda: tokens,
        extra_key=None,
        prefix_indices=torch.empty((0,), dtype=torch.int64),
        last_node=cache.tree_core.root_node.id,
        radix_lock_node=None,
        radix_lock_prefix_len=None,
        cache_protected_len=0,
        swa_uuid_for_lock=None,
        skip_lock_node_ids=None,
        swa_prefix_lock_released=False,
        priority=0,
        session=None,
        kv_committed_len=None,
    )
    cache.cache_unfinished_req(req, full_kv_only=True)
    match_spy.assert_not_called()
    assert torch.equal(req.prefix_indices, torch.arange(100, 116, dtype=torch.int64))
    assert req.cache_protected_len == 16
    assert len(write_calls) == 1

    # Second call with same protected_len==16 skips req_to_token_pool.write too.
    write_calls.clear()
    cache.cache_unfinished_req(req, full_kv_only=True)
    match_spy.assert_not_called()
    assert len(write_calls) == 0

    # Evicting the node makes collect_full_kv_indices_to_node return None.
    leaf_node = cache.tree_core.node_by_id(req.last_node)
    leaf_node.component_data[BASE_COMPONENT_TYPE].value = None
    assert cache.tree_core.collect_full_kv_indices_to_node(req.last_node) is None

    # Restoring via fresh match_prefix check works after fallback.
    leaf_node.component_data[BASE_COMPONENT_TYPE].value = torch.arange(
        100, 116, dtype=torch.int64
    )
    ref = UnifiedRadixCache.match_prefix(
        cache,
        MatchPrefixParams(
            key=RadixKey(list(range(1, 17)), None),
            match_full_kv_only=True,
        ),
    )
    collected = cache.tree_core.collect_full_kv_indices_to_node(req.last_node)
    assert collected is not None
    assert torch.equal(collected[0], ref.device_indices)
    assert collected[1] == ref.last_device_node


def test_pop_transferred_piggybacks_free_req_slots_and_skips_resume_all_reduce(
    monkeypatch,
):
    from sglang.srt.disaggregation.base import KVPoll
    from sglang.srt.disaggregation.decode_hicache_mixin import HiCacheRestoreResult

    prealloc = decode_module.DecodePreallocQueue.__new__(
        decode_module.DecodePreallocQueue
    )
    prealloc.pp_size = 1
    prealloc.gloo_group = object()
    prealloc.req_to_token_pool = SimpleNamespace(available_size=lambda: 3)
    prealloc.tree_cache = SimpleNamespace(
        attn_cp_group=None,
        attn_tp_group=prealloc.gloo_group,
    )
    prealloc._synced_free_req_slots = None
    prealloc.pending_compact_resumes = {}
    prealloc._compact_resume_min_across_ranks = MagicMock(return_value=3)

    tqueue = decode_module.DecodeTransferQueue.__new__(
        decode_module.DecodeTransferQueue
    )
    decode_req = SimpleNamespace(
        req=SimpleNamespace(rid="r1"),
        kv_receiver=SimpleNamespace(poll=lambda: KVPoll.Transferring),
        hicache_restore_status=HiCacheRestoreResult.READY,
        hicache_load_ack=None,
    )
    tqueue.queue = [decode_req]
    tqueue.enable_staging = False
    tqueue.gloo_group = prealloc.gloo_group
    tqueue.metadata_buffers = None
    tqueue.scheduler = SimpleNamespace(
        disagg_decode_prealloc_queue=prealloc,
        enable_decode_hicache=False,
        server_args=SimpleNamespace(),
        _pair_scheduler_active=lambda: True,
    )

    seen_extra = []

    def fake_poll_and_all_reduce(
        pollers,
        gloo_group,
        decode_reqs=None,
        metadata_buffers=None,
        server_args=None,
        extra_min_values=None,
    ):
        seen_extra.append(extra_min_values)
        # Simulate peer rank having 0 free req slots: min(3, 0) == 0.
        return [KVPoll.Transferring], [min(extra_min_values[0], 0)]

    monkeypatch.setattr(decode_module, "poll_and_all_reduce", fake_poll_and_all_reduce)

    assert tqueue.pop_transferred() == []
    assert seen_extra == [(3,)]
    assert prealloc.compact_resume_free_req_slots() == 0
    prealloc._compact_resume_min_across_ranks.assert_not_called()

    # Once consumed, a subsequent call falls back to the explicit collective.
    assert prealloc.compact_resume_free_req_slots() == 3
    prealloc._compact_resume_min_across_ranks.assert_called_once_with(3)


def test_sync_hicache_ready_counts_piggybacks_free_req_slots_and_invalidates_on_retract():
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.pp_size = 1
    cache.tree_core = SimpleNamespace(enable_storage=False)
    cache.enable_storage_metrics = False
    cache.storage_metrics_collector = None
    cache.req_to_token_pool = SimpleNamespace(available_size=lambda: 5)
    cache.cache_controller = SimpleNamespace(
        ack_write_queue=[],
        ack_load_queue=[],
        ack_retract_d2h_queue=[],
        ack_retract_h2d_queue=[],
    )
    seen_tensors = []

    def fake_all_reduce(tensor, op):
        seen_tensors.append(tensor.tolist())
        # Peer rank has only 1 free req slot.
        tensor[-1] = min(int(tensor[-1].item()), 1)

    cache._all_reduce = fake_all_reduce
    cache._drain_async_work = lambda: None
    cache.writing_check = MagicMock()
    cache.loading_check = MagicMock()

    cache.check_hicache_events()
    assert seen_tensors == [[0, 0, 0, 0, 5]]
    synced_slots = cache.pop_synced_free_req_slots()
    assert synced_slots == 1
    assert cache.pop_synced_free_req_slots() is None

    # Passing synced slots to prealloc avoids collective until invalidated by retract ACK.
    prealloc = decode_module.DecodePreallocQueue.__new__(
        decode_module.DecodePreallocQueue
    )
    prealloc.req_to_token_pool = SimpleNamespace(available_size=lambda: 5)
    prealloc.tree_cache = SimpleNamespace(
        cache_controller=SimpleNamespace(
            ack_retract_d2h_queue=[],
            ack_retract_h2d_queue=[],
        )
    )
    prealloc._synced_free_req_slots = None
    prealloc._compact_resume_min_across_ranks = MagicMock(return_value=4)
    prealloc.set_synced_free_req_slots(synced_slots)

    # Retract D2H ready > 0 invalidates cached pre-retract slots.
    prealloc.advance_async_retractions(d2h_ready_count=1, h2d_ready_count=0)
    assert prealloc.compact_resume_free_req_slots() == 4
    prealloc._compact_resume_min_across_ranks.assert_called_once_with(5)


def test_deferred_radix_pause_waits_for_mamba_page_boundary(monkeypatch):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.enable_overlap = True
    scheduler.server_args = SimpleNamespace(
        enable_pair_scheduler=True,
        context_engineering_compact_pause_mode="radix_evictable",
        context_engineering_compact_decode_max_batch_size=1,
        context_engineering_decode_attention_token_budget=None,
        context_engineering_compact_attention_cost_ratio=1.0,
    )
    scheduler.waiting_queue = []
    scheduler.pending_compact_pause_queue = []
    scheduler.paused_compact_queue = []
    scheduler.metrics_reporter = MagicMock()
    scheduler.metrics_reporter.num_paused_reqs = 0
    scheduler.tree_cache = SimpleNamespace(
        supports_mamba=lambda: True,
        protect_cache_paused_node=lambda node_id: None,
    )
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(page_size=16)
    scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: True)

    main_req = SimpleNamespace(
        rid="main",
        context_engineering_kind="main",
        context_engineering_pair_key="p0",
        is_context_engineering_compact=lambda: False,
    )
    committed = [30]
    compact_req = SimpleNamespace(
        rid="compact",
        context_engineering_kind="compact",
        context_engineering_pair_key="p1",
        is_context_engineering_compact=lambda: True,
        is_context_engineering_pause_pending=False,
        effective_kv_committed_len=lambda: committed[0],
    )
    scheduler.last_batch = SimpleNamespace(reqs=[main_req, compact_req])
    batch = SimpleNamespace(reqs=[main_req, compact_req])

    def filter_batch(*, keep_indices):
        batch.reqs = [batch.reqs[i] for i in keep_indices]

    batch.filter_batch = filter_batch
    monkeypatch.setattr(
        scheduler_module,
        "select_decode_keep_indices",
        lambda *args, **kwargs: [0],
    )
    park = MagicMock()
    monkeypatch.setattr(scheduler, "_park_compact_in_radix_cache", park)

    # Unaligned (30 % 16 != 0): keep compact in running_batch until page boundary.
    assert scheduler._retract_compact_decode_over_budget(batch) == []
    assert batch.reqs == [main_req, compact_req]
    assert scheduler.pending_compact_pause_queue == []
    assert compact_req.is_context_engineering_pause_pending is False
    park.assert_not_called()

    # Aligned (32 % 16 == 0) and in last_batch: defer to pending_compact_pause_queue.
    committed[0] = 32
    assert scheduler._retract_compact_decode_over_budget(batch) == []
    assert batch.reqs == [main_req]
    assert scheduler.pending_compact_pause_queue == [compact_req]
    assert compact_req.is_context_engineering_pause_pending is True
    park.assert_not_called()


def test_deferred_radix_pause_parks_immediately_when_not_in_last_batch(monkeypatch):
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.enable_overlap = True
    scheduler.server_args = SimpleNamespace(
        enable_pair_scheduler=True,
        context_engineering_compact_pause_mode="radix_evictable",
        context_engineering_compact_decode_max_batch_size=1,
        context_engineering_decode_attention_token_budget=None,
        context_engineering_compact_attention_cost_ratio=1.0,
    )
    scheduler.waiting_queue = []
    scheduler.pending_compact_pause_queue = []
    scheduler.paused_compact_queue = []
    scheduler.metrics_reporter = MagicMock()
    scheduler.metrics_reporter.num_paused_reqs = 0
    scheduler.tree_cache = SimpleNamespace(
        supports_mamba=lambda: True,
        protect_cache_paused_node=lambda node_id: None,
    )
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(page_size=16)
    scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: True)

    main_req = SimpleNamespace(
        rid="main",
        context_engineering_kind="main",
        context_engineering_pair_key="p0",
        is_context_engineering_compact=lambda: False,
    )
    committed = [31]
    fresh_compact = SimpleNamespace(
        rid="fresh-compact",
        context_engineering_kind="compact",
        context_engineering_pair_key="p1",
        is_context_engineering_compact=lambda: True,
        is_context_engineering_pause_pending=False,
        effective_kv_committed_len=lambda: committed[0],
    )
    # Only main_req is in last_batch; fresh_compact just joined from prebuilt.
    scheduler.last_batch = SimpleNamespace(reqs=[main_req])
    batch = SimpleNamespace(reqs=[main_req, fresh_compact])

    def filter_batch(*, keep_indices):
        batch.reqs = [batch.reqs[i] for i in keep_indices]

    batch.filter_batch = filter_batch
    monkeypatch.setattr(
        scheduler_module,
        "select_decode_keep_indices",
        lambda *args, **kwargs: [0],
    )
    park = MagicMock(return_value=True)
    monkeypatch.setattr(scheduler, "_park_compact_in_radix_cache", park)

    # Unaligned (31 % 16 != 0): keep running so it reaches page boundary.
    assert scheduler._retract_compact_decode_over_budget(batch) == []
    assert batch.reqs == [main_req, fresh_compact]
    assert scheduler.pending_compact_pause_queue == []
    park.assert_not_called()

    # Aligned (32 % 16 == 0) and NOT in last_batch: park immediately instead of
    # stranding in pending_compact_pause_queue forever.
    committed[0] = 32
    assert scheduler._retract_compact_decode_over_budget(batch) == []
    park.assert_called_once_with(fresh_compact)
    assert batch.reqs == [main_req]
    assert scheduler.pending_compact_pause_queue == []
    assert scheduler.paused_compact_queue == [fresh_compact]
    assert scheduler.metrics_reporter.num_paused_reqs == 1


def test_restore_cache_paused_req_l1_fast_path_skips_match_prefix_and_uses_single_gloo(
    monkeypatch,
):
    committed_len = 32
    node_id = 77
    host_lock = [(node_id, object())]
    device_indices = torch.arange(200, 200 + committed_len, dtype=torch.int64)
    mamba_src = torch.tensor([5], dtype=torch.int64)

    tree_core = SimpleNamespace(
        collect_full_kv_indices_to_node=MagicMock(
            return_value=(device_indices, node_id)
        ),
        get_component_device_value=MagicMock(return_value=mamba_src),
        component_has_host_value_only=MagicMock(return_value=False),
    )
    tree_cache = SimpleNamespace(
        tree_core=tree_core,
        ongoing_load_back={},
        inc_lock_ref=MagicMock(
            return_value=SimpleNamespace(
                swa_uuid_for_lock=None, skip_lock_node_ids=None
            )
        ),
        _dec_req_lock=MagicMock(),
        dec_host_lock_refs=MagicMock(),
        mamba_evictable_size=lambda: 0,
        full_evictable_size=lambda: 0,
        _all_reduce_attn_groups=MagicMock(),
    )
    mamba_pool = SimpleNamespace(copy_from=MagicMock())
    req_pool = SimpleNamespace(
        enable_mamba_extra_buffer=False,
        mamba_ckpt_pool=None,
        mamba_pool=mamba_pool,
        translate_mamba_indices=lambda x: x,
        available_size=lambda: 4,
        mamba_allocator=SimpleNamespace(available_size=lambda: 4),
        free_mamba_cache=MagicMock(),
        free=MagicMock(),
    )
    req = SimpleNamespace(
        rid="fast-l1-resume",
        origin_input_ids=list(range(committed_len)),
        output_ids=[],
        context_engineering_pause_committed_len=committed_len,
        context_engineering_pause_pending_token_id=9,
        context_engineering_pause_node=node_id,
        context_engineering_pause_host_lock=host_lock,
        is_context_engineering_cache_paused=True,
        is_retracted=True,
        cache_protected_len=0,
        mamba_pool_idx=None,
        mamba_needs_clear=True,
        kv_committed_len=0,
    )

    queue = decode_module.DecodePreallocQueue.__new__(decode_module.DecodePreallocQueue)
    queue.pending_compact_resumes = {}
    queue.tp_rank = 0
    queue.scheduler = SimpleNamespace(enable_decode_hicache=True)
    queue.req_to_token_pool = req_pool
    queue.tree_cache = tree_cache
    queue.transfer_queue = MagicMock()
    queue.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=16, available_size=lambda: 128
    )

    def preallocate(*args):
        req.mamba_pool_idx = torch.tensor(3, dtype=torch.int64)
        return torch.empty(0, dtype=torch.int64)

    queue._pre_alloc = MagicMock(side_effect=preallocate)
    match_spy = MagicMock(side_effect=AssertionError("match_prefix should be skipped"))
    monkeypatch.setattr(decode_module, "match_prefix_for_req", match_spy)

    assert queue.restore_cache_paused_req(req) is True
    match_spy.assert_not_called()
    tree_core.collect_full_kv_indices_to_node.assert_called_once_with(node_id)
    # Single combined Gloo MIN collective instead of 3!
    assert tree_cache._all_reduce_attn_groups.call_count == 1
    assert req.output_ids == [9]
    assert req.is_context_engineering_cache_paused is False
    tree_cache.dec_host_lock_refs.assert_called_once_with(host_lock)
    mamba_pool.copy_from.assert_called_once()


def test_async_retraction_reuses_synced_kv_avail_and_skips_gloo():
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.enable_overlap = True
    scheduler.last_batch = None
    scheduler.server_args = SimpleNamespace(
        disaggregation_decode_enable_radix_cache=True,
    )
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=16, available_size=lambda: 10000
    )
    scheduler.tree_cache = SimpleNamespace(evictable_size=lambda: 5000)
    scheduler._async_retract_headroom_pages_per_req = lambda: 4

    prealloc = decode_module.DecodePreallocQueue.__new__(
        decode_module.DecodePreallocQueue
    )
    prealloc.pending_retract_d2h = {}
    prealloc._synced_kv_avail_tokens = None
    prealloc._compact_resume_min_across_ranks = MagicMock(return_value=15000)
    prealloc.set_synced_kv_avail_tokens(12000)
    scheduler.disagg_decode_prealloc_queue = prealloc

    batch = SimpleNamespace(
        reqs=[SimpleNamespace(rid="r1"), SimpleNamespace(rid="r2")],
        new_tokens_required_next_decode=lambda: 32,
    )
    # threshold = 32 + 2 * 4 * 16 = 160 <= 12000 -> returns False with 0 Gloo calls!
    assert scheduler._handle_async_retraction(batch, kv_full_retract_flag=False) is False
    prealloc._compact_resume_min_across_ranks.assert_not_called()

    # Once consumed, a subsequent call falls back to the explicit collective.
    assert scheduler._handle_async_retraction(batch, kv_full_retract_flag=False) is False
    prealloc._compact_resume_min_across_ranks.assert_called_once_with(15000)
