from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

import sglang.srt.disaggregation.decode as decode_module
import sglang.srt.managers.schedule_batch as schedule_batch
import sglang.srt.managers.scheduler as scheduler_module
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.mem_cache.base_prefix_cache import DecLockRefParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import RetractTransferAck
from sglang.srt.mem_cache.unified_cache.cache_action import (
    ReplaceWriteThroughOnNodeSplit,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import (
    PendingCompactPauseBackup,
    UnifiedRadixCache,
)


class _FakeEvent:
    def __init__(self, ready: bool = False):
        self.ready = ready
        self.synced = 0

    def query(self) -> bool:
        return self.ready

    def synchronize(self) -> None:
        self.synced += 1
        self.ready = True

    def elapsed_time(self, other) -> float:
        return 1.25


class _FakeComponentData:
    def __init__(self, value=None, host_value=None):
        self.value = value
        self.host_value = host_value
        self.lock_ref = 0
        self.host_lock_ref = 0


class _FakeNode:
    def __init__(self, node_id: int, parent=None, *, full_host=True, mamba_dev=True, mamba_host=False):
        self.id = node_id
        self.parent = parent
        self.children = {}
        self.write_through_pending_ids = set()
        self.component_data = {
            ComponentType.FULL: _FakeComponentData(
                value=torch.arange(16, dtype=torch.int64),
                host_value=torch.arange(16, dtype=torch.int64) if full_host else None,
            ),
            ComponentType.MAMBA: _FakeComponentData(
                value=torch.tensor([node_id], dtype=torch.int64) if mamba_dev else None,
                host_value=torch.tensor([node_id], dtype=torch.int64) if mamba_host else None,
            ),
        }

    @property
    def backuped(self) -> bool:
        return self.component_data[ComponentType.FULL].host_value is not None

    @property
    def write_through_pending_id(self):
        return next(iter(self.write_through_pending_ids), None)


class _FakeTreeCore:
    def __init__(self, nodes):
        self.nodes = {n.id: n for n in nodes}
        self.leases = []

    def node_by_id(self, node_id):
        return self.nodes[node_id]

    def mark_write_through_pending(self, node_id, ack_id=None):
        self.nodes[node_id].write_through_pending_ids.add(
            node_id if ack_id is None else ack_id
        )

    def finish_write_through(self, node_ids, ack_id):
        for nid in node_ids:
            self.nodes[nid].write_through_pending_ids.discard(ack_id)

    def register_paused_host_lock_lease(self, host_locks):
        self.leases.append(host_locks)


def _make_fake_unified_cache(nodes):
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.tree_core = _FakeTreeCore(nodes)
    cache.ongoing_write_through = {}
    cache.ongoing_load_back = {}
    cache._next_write_ack_id = 1
    cache.enable_storage = False
    cache.enable_storage_metrics = False
    cache.storage_metrics_collector = None
    cache.pp_size = 1
    cache.pp_rank = 0
    cache._last_synced_retract_ready_counts = (0, 0)

    lock_events = []

    def inc_lock(nid):
        lock_events.append(("inc_dev", nid))
        return SimpleNamespace(to_dec_params=lambda: DecLockRefParams())

    def dec_lock(nid, params):
        lock_events.append(("dec_dev", nid))

    def inc_host(nid):
        lock_events.append(("inc_host", nid))
        return SimpleNamespace(to_dec_params=lambda: DecLockRefParams())

    def dec_host(nid, params):
        lock_events.append(("dec_host", nid))

    cache.inc_lock_ref = inc_lock
    cache.dec_lock_ref = dec_lock
    cache.inc_host_lock_ref = inc_host
    cache.dec_host_lock_ref = dec_host
    cache.dec_host_lock_refs = lambda locks: [dec_host(nid, p) for nid, p in locks]
    cache.supports_mamba = lambda: True

    def build_transfers(node, phase):
        return [
            PoolTransfer(
                name=PoolName.MAMBA,
                device_indices=node.component_data[ComponentType.MAMBA].value,
            )
        ]

    def commit_mamba(node, phase, transfers, cache_actions):
        node.component_data[ComponentType.MAMBA].host_value = torch.tensor(
            [99], dtype=torch.int64
        )

    mamba_comp = SimpleNamespace(
        _mamba_pool_host=SimpleNamespace(available_size=lambda: 8),
        build_hicache_transfers=build_transfers,
        commit_hicache_transfer=commit_mamba,
    )
    cache.components = {ComponentType.MAMBA: mamba_comp}
    cache._build_backup_sidecar = lambda *args, **kwargs: []
    cache.evict_host = MagicMock(return_value=1)

    written_ack_ids = []
    cache.cache_controller = SimpleNamespace(
        write=lambda device_indices, node_id=-1, extra_pools=None: (
            written_ack_ids.append(node_id) or torch.empty((0,), dtype=torch.int64)
        ),
        mem_pool_host=SimpleNamespace(available_size=lambda: 1024),
        write_policy="write_through",
        ack_write_queue=[],
        ack_load_queue=[],
        ack_retract_d2h_queue=[],
        ack_retract_h2d_queue=[],
    )
    return cache, lock_events, written_ack_ids


def test_async_compact_pause_same_node_full_and_mamba_ack_ids_do_not_collide():
    root = _FakeNode(0, parent=None, full_host=True, mamba_dev=False, mamba_host=False)
    node = _FakeNode(7, parent=root, full_host=True, mamba_dev=True, mamba_host=False)
    split_parent = _FakeNode(8, parent=root, full_host=True, mamba_dev=False, mamba_host=False)
    cache, lock_events, written_ack_ids = _make_fake_unified_cache([root, node, split_parent])

    # Simulate an in-flight Full KV write-through on node 7.
    full_ack_id = cache._alloc_write_ack_id()
    cache._track_write_through_node(
        7,
        cache.inc_lock_ref(7).to_dec_params(),
        ack_id=full_ack_id,
        write_back=False,
    )

    # Now prepare async compact pause on node 7 while Full write-through is still pending.
    # It must submit a Mamba-only backup with a DISTINCT ack_id without overwriting full_ack_id.
    backup = cache.prepare_cache_paused_node(7)
    assert isinstance(backup, PendingCompactPauseBackup)
    assert backup.host_locks is None
    assert len(written_ack_ids) == 1
    mamba_ack_id = written_ack_ids[0]
    assert mamba_ack_id != full_ack_id
    assert backup.pending_ack_ids == {full_ack_id, mamba_ack_id}
    assert set(cache.ongoing_write_through) == {full_ack_id, mamba_ack_id}
    assert node.write_through_pending_ids == {full_ack_id, mamba_ack_id}
    # Mamba host value is NOT published before its ACK arrives.
    assert node.component_data[ComponentType.MAMBA].host_value is None

    # Split node 7 while both writes are in flight: both entries track the split!
    cache._apply_cache_action(
        ReplaceWriteThroughOnNodeSplit(
            ack_id=full_ack_id,
            old_node_id=7,
            new_node_id=8,
            new_child_node_id=7,
            ack_ids=(full_ack_id, mamba_ack_id),
        )
    )
    assert cache.ongoing_write_through[full_ack_id].publish_node_ids == [8, 7]
    assert cache.ongoing_write_through[mamba_ack_id].publish_node_ids == [8, 7]

    # Finish only Full write-through -> pause still pending (waiting on Mamba ACK).
    cache._finish_write_through_ack(full_ack_id)
    assert cache.try_complete_cache_paused_node(backup) is False
    assert backup.pending_ack_ids == {mamba_ack_id}
    assert node.component_data[ComponentType.MAMBA].host_value is None

    # Finish Mamba-only write -> publishes Mamba host_value and lets pause complete!
    cache._finish_write_through_ack(mamba_ack_id)
    assert node.component_data[ComponentType.MAMBA].host_value is not None
    assert cache.try_complete_cache_paused_node(backup) is True
    assert backup.host_locks is not None
    assert backup.temp_device_lock is None
    # Verify permanent host lock was acquired BEFORE temp device lock was released.
    last_inc_host = max(i for i, e in enumerate(lock_events) if e == ("inc_host", 7))
    last_dec_dev = max(i for i, e in enumerate(lock_events) if e == ("dec_dev", 7))
    assert last_inc_host < last_dec_dev
    # Every device lock acquired was released (3 inc_dev: full_wt, pause_temp, mamba_only).
    assert lock_events.count(("inc_dev", 7)) == lock_events.count(("dec_dev", 7))


def test_async_compact_pause_ignores_descendant_mamba_and_does_not_drain_queue():
    root = _FakeNode(0, parent=None, full_host=True, mamba_dev=False, mamba_host=False)
    parent = _FakeNode(5, parent=root, full_host=True, mamba_dev=True, mamba_host=False)
    child = _FakeNode(6, parent=parent, full_host=True, mamba_dev=True, mamba_host=True)
    parent.children[123] = child

    cache, _, written_ack_ids = _make_fake_unified_cache([root, parent, child])
    cache.writing_check = MagicMock(side_effect=AssertionError("must not sync drain!"))

    backup = cache.prepare_cache_paused_node(5)
    assert backup is not None
    # Even though descendant child=6 has mamba_host=True, parent=5 must NOT
    # prematurely establish host_locks; it submits async Mamba-only backup on 5.
    assert backup.host_locks is None
    assert len(written_ack_ids) == 1
    assert backup.pending_ack_ids == {written_ack_ids[0]}
    cache.writing_check.assert_not_called()


def test_scheduler_async_compact_pause_lifecycle_and_cancel(monkeypatch):
    root = _FakeNode(0, parent=None, full_host=True, mamba_dev=False, mamba_host=False)
    node = _FakeNode(9, parent=root, full_host=True, mamba_dev=True, mamba_host=False)
    cache, lock_events, written_ack_ids = _make_fake_unified_cache([root, node])

    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.disaggregation_mode = DisaggregationMode.DECODE
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(page_size=16)
    scheduler.tree_cache = cache
    scheduler.metrics_reporter = MagicMock(num_paused_reqs=0)
    scheduler.pending_compact_pause_queue = []
    scheduler.pending_compact_pause_backups = {}
    scheduler.paused_compact_queue = []
    scheduler.waiting_queue = []
    scheduler.running_batch = SimpleNamespace(reqs=[])
    scheduler.last_batch = None
    scheduler.chunked_req = None
    scheduler.dllm_config = None
    scheduler.enable_hicache_storage = False
    scheduler.grammar_manager = SimpleNamespace(
        grammar_queue=[], abort_requests=MagicMock()
    )
    scheduler.ps = SimpleNamespace(pp_size=1)
    scheduler.ipc_channels = SimpleNamespace(send_to_tokenizer=MagicMock())
    scheduler.disagg_decode_prealloc_queue = SimpleNamespace(
        queue=[], retracted_queue=[], held_rebootstrap_reqs=[], pending_compact_resumes={}
    )
    scheduler.disagg_decode_transfer_queue = SimpleNamespace(queue=[])
    scheduler.server_args = SimpleNamespace(enable_pair_scheduler=True)

    monkeypatch.setattr(
        scheduler_module,
        "get_exec",
        lambda: SimpleNamespace(mamba=SimpleNamespace(enable_linear_replayssm=False)),
    )

    def fake_release(actual_req, actual_cache, is_insert):
        # Mimic atomic lock acquisition inside UnifiedRadixCache.cache_finished_req.
        actual_req._cache_pause_temp_device_lock = (
            actual_req.last_node,
            actual_cache.inc_lock_ref(actual_req.last_node).to_dec_params(),
        )

    monkeypatch.setattr(scheduler_module, "release_kv_cache", fake_release)

    req = MagicMock()
    req.rid = "compact-async-1"
    req.origin_input_ids = list(range(31))
    req.output_ids = [10, 20]
    req.effective_kv_committed_len.return_value = 32
    req.last_node = 9
    req.req_pool_idx = 2
    req.allow_compact_drain = False
    req.finished.return_value = False

    scheduler.pending_compact_pause_queue.append(req)
    scheduler._finalize_pending_compact_pauses(SimpleNamespace(reqs=[req]))

    # Not in paused_compact_queue yet; tracked in pending_compact_pause_backups.
    assert scheduler.paused_compact_queue == []
    assert "compact-async-1" in scheduler.pending_compact_pause_backups
    assert scheduler.metrics_reporter.num_paused_reqs == 0

    # Advancing before ACK leaves it pending.
    scheduler._advance_pending_compact_pause_backups()
    assert scheduler.paused_compact_queue == []

    # ACK arrives -> promoted to paused_compact_queue with host_lock held.
    cache._finish_write_through_ack(written_ack_ids[0])
    scheduler._advance_pending_compact_pause_backups()
    assert scheduler.pending_compact_pause_backups == {}
    assert scheduler.paused_compact_queue == [req]
    assert req.is_context_engineering_paused is True
    assert req.context_engineering_pause_host_lock is not None
    assert scheduler.metrics_reporter.num_paused_reqs == 1

    # Test cancellation while DMA is in flight: lock must NOT release until ACK.
    node2 = _FakeNode(11, parent=root, full_host=True, mamba_dev=True, mamba_host=False)
    cache.tree_core.nodes[11] = node2
    req2 = MagicMock()
    req2.rid = "compact-cancel-2"
    req2.origin_input_ids = list(range(31))
    req2.output_ids = [10, 20]
    req2.effective_kv_committed_len.return_value = 32
    req2.last_node = 11
    req2.req_pool_idx = 3
    req2.allow_compact_drain = False
    req2.finished.return_value = False

    scheduler.pending_compact_pause_queue.append(req2)
    scheduler._finalize_pending_compact_pauses(SimpleNamespace(reqs=[req2]))
    assert "compact-cancel-2" in scheduler.pending_compact_pause_backups
    scheduler.abort_request(SimpleNamespace(abort_all=False, rid="compact-cancel-2"))
    assert scheduler.pending_compact_pause_backups["compact-cancel-2"].cancelled is True
    scheduler._advance_pending_compact_pause_backups()
    assert "compact-cancel-2" in scheduler.pending_compact_pause_backups
    assert ("dec_dev", 11) not in lock_events

    # Once ACK arrives, cancelled backup cleans up without entering paused_compact_queue.
    cache._finish_write_through_ack(written_ack_ids[1])
    scheduler._advance_pending_compact_pause_backups()
    assert "compact-cancel-2" not in scheduler.pending_compact_pause_backups
    assert req2 not in scheduler.paused_compact_queue
    assert lock_events.count(("inc_dev", 11)) == lock_events.count(("dec_dev", 11))


def test_async_retract_page_aligned_indices_and_d2h_h2d_lifecycle(monkeypatch):
    # Build a req_to_token table where tokens [0..15] live in page 2 (slots 32..47)
    # and partial tail tokens [16..18] live in page 5 (slots 80..82), while slots
    # [19..31] in req_to_token are still 0!
    req_to_token = torch.zeros((4, 64), dtype=torch.int32)
    req_to_token[1, :16] = torch.arange(32, 48, dtype=torch.int32)
    req_to_token[1, 16:19] = torch.arange(80, 83, dtype=torch.int32)
    # Target row 2 after H2D prealloc: page 3 (48..63) + partial page 7 (112..114)
    req_to_token[2, :16] = torch.arange(48, 64, dtype=torch.int32)
    req_to_token[2, 16:19] = torch.arange(112, 115, dtype=torch.int32)

    avail = {"tokens": 64}
    freed_host = []
    d2h_event = _FakeEvent(ready=False)
    h2d_event = _FakeEvent(ready=False)

    cc = SimpleNamespace(
        ack_retract_d2h_queue=[],
        ack_retract_h2d_queue=[],
        free_retract_host_copy=lambda kv, mamba=None: freed_host.append((kv, mamba)),
    )

    def submit_d2h(device_indices, *, valid_tokens, mamba_device_index=None, evict_host_kv=None):
        ack = RetractTransferAck(
            ack_id=1,
            direction="d2h",
            start_event=d2h_event,
            finish_event=d2h_event,
            host_kv_indices=torch.arange(len(device_indices), dtype=torch.int64),
            host_mamba_indices=torch.tensor([5], dtype=torch.int64),
            valid_tokens=valid_tokens,
            aligned_tokens=len(device_indices),
            submitted_at=0.0,
            timing_enabled=True,
        )
        cc.ack_retract_d2h_queue.append(ack)
        return ack

    def submit_h2d(host_kv_indices, device_indices, *, valid_tokens, host_mamba_indices=None, mamba_device_index=None):
        ack = RetractTransferAck(
            ack_id=2,
            direction="h2d",
            start_event=h2d_event,
            finish_event=h2d_event,
            host_kv_indices=host_kv_indices,
            host_mamba_indices=host_mamba_indices,
            valid_tokens=valid_tokens,
            aligned_tokens=len(device_indices),
            submitted_at=0.0,
            timing_enabled=True,
        )
        cc.ack_retract_h2d_queue.append(ack)
        return ack

    cc.submit_retract_d2h = submit_d2h
    cc.submit_retract_h2d = submit_h2d

    queue = decode_module.DecodePreallocQueue.__new__(decode_module.DecodePreallocQueue)
    queue.req_to_token_pool = SimpleNamespace(
        req_to_token=req_to_token,
        available_size=lambda: 2,
        free=MagicMock(),
    )
    queue.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=16,
        available_size=lambda: avail["tokens"],
    )
    queue.tree_cache = SimpleNamespace(
        cache_controller=cc,
        evict_host=MagicMock(return_value=0),
        pop_synced_retract_ready_counts=lambda: (0, 0),
    )
    queue.retracted_queue = []
    queue.pending_retract_d2h = {}
    queue.pending_retract_h2d = {}
    queue.pending_compact_resumes = {}
    queue.transfer_queue = SimpleNamespace(queue=[])
    queue.num_reserved_decode_tokens = 16
    queue._uses_swa_tail_prealloc = lambda: False
    queue._allocatable_token_budgets = lambda count_retracted=False: 1024
    queue._prealloc_required_tokens = lambda req: (32, 0)

    req = SimpleNamespace(
        rid="retract-1",
        req_pool_idx=1,
        seqlen=20,  # seqlen - 1 = 19 valid tokens (unaligned tail of 3!)
        kv_committed_len=19,
        mamba_pool_idx=torch.tensor(3, dtype=torch.int64),
        is_retracted=False,
        reprocess_reason=None,
        effective_kv_committed_len=lambda: 19,
        finished=lambda: False,
        is_context_engineering_compact=lambda: False,
    )

    def reset_for_retract():
        req.is_retracted = True
        req.req_pool_idx = None
        req.mamba_pool_idx = None
        req.kv_committed_len = 0

    req.reset_for_retract = reset_for_retract

    # Verify page-aligned index builder pads partial page 5 with slots 80..95 (NOT 0!).
    aligned = queue._build_page_aligned_retract_indices(req, 19)
    expected = torch.cat([torch.arange(32, 48), torch.arange(80, 96)]).to(torch.int64)
    assert torch.equal(aligned, expected)

    release_calls = []

    def fake_release_kv(actual_req, tree_cache, is_insert=False):
        release_calls.append((actual_req.rid, is_insert))
        avail["tokens"] += 32

    monkeypatch.setattr(decode_module, "release_kv_cache", fake_release_kv)

    # 1. Stage under overlap -> D2H not submitted until completed_batch commits.
    assert queue.stage_async_retract_d2h([req], wait_for_result=True) == []
    assert queue.pending_retract_d2h["retract-1"].waiting_for_result is True
    assert len(cc.ack_retract_d2h_queue) == 0

    # 2. Overlap result commits -> submits D2H without releasing GPU pages yet.
    queue.submit_staged_retract_d2h(SimpleNamespace(reqs=[req]))
    assert len(cc.ack_retract_d2h_queue) == 1
    assert release_calls == []
    assert queue.retracted_queue == []

    # 3. Before D2H ACK -> GPU pages still held, not in retracted_queue.
    assert queue.advance_async_retractions(d2h_ready_count=0, h2d_ready_count=0) == []
    assert release_calls == []

    # 4. D2H ACK arrives -> GPU pages released, req enters retracted_queue with pinned copy.
    d2h_event.ready = True
    assert queue.advance_async_retractions(d2h_ready_count=1, h2d_ready_count=0) == []
    assert release_calls == [("retract-1", False)]
    assert avail["tokens"] == 96
    assert queue.pending_retract_d2h == {}
    assert queue.retracted_queue == [req]
    assert isinstance(req.kv_cache_cpu, decode_module._AsyncRetractHostCopy)
    assert req.kv_cache_cpu.valid_tokens == 19
    assert req.kv_cache_cpu.aligned_tokens == 32

    # 5. Resume submits async H2D without blocking; req is NOT in resumed_reqs yet.
    def fake_pre_alloc(actual_req):
        actual_req.req_pool_idx = 2
        actual_req.kv_committed_len = 19
        actual_req.mamba_pool_idx = torch.tensor(6, dtype=torch.int64)
        return torch.empty((0,), dtype=torch.int64)

    queue._pre_alloc = fake_pre_alloc
    assert queue.resume_retracted_reqs() == []
    assert queue.retracted_queue == []
    assert "retract-1" in queue.pending_retract_h2d
    assert len(cc.ack_retract_h2d_queue) == 1
    assert freed_host == []

    # 6. H2D ACK arrives -> pinned host copy freed, prefix_indices truncated to 19, req returned!
    h2d_event.ready = True
    resumed = queue.advance_async_retractions(d2h_ready_count=0, h2d_ready_count=1)
    assert resumed == [req]
    assert queue.pending_retract_h2d == {}
    assert req.is_retracted is False
    assert len(req.prefix_indices) == 19
    assert torch.equal(
        req.prefix_indices, req_to_token[2, :19]
    )
    assert len(freed_host) == 1


def test_async_retract_anti_backflow_and_emergency_oom_pause(monkeypatch):
    # Verify process_decode_queue blocks pop_preallocated while pending_retract_d2h is non-empty.
    scheduler = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
    scheduler.enable_decode_hicache = False
    scheduler.enable_hisparse = False
    scheduler.waiting_queue = []
    scheduler.running_batch = SimpleNamespace(is_empty=lambda: True, reqs=[])
    scheduler._advance_pending_compact_pause_backups = MagicMock()
    scheduler._pair_scheduler_active = lambda: False
    monkeypatch.setattr(
        decode_module,
        "get_disagg",
        lambda: SimpleNamespace(
            disaggregation_decode_enable_offload_kvcache=False,
            disaggregation_decode_polling_interval=1,
        ),
    )

    prealloc = decode_module.DecodePreallocQueue.__new__(decode_module.DecodePreallocQueue)
    prealloc.retracted_queue = []
    prealloc.pending_retract_d2h = {"v1": SimpleNamespace()}
    prealloc.pending_retract_h2d = {}
    prealloc.pending_compact_resumes = {}
    prealloc.advance_async_retractions = MagicMock(return_value=[])
    prealloc.resume_retracted_reqs = MagicMock(return_value=[])
    prealloc.pop_preallocated = MagicMock(return_value=([], []))
    scheduler.disagg_decode_prealloc_queue = prealloc
    scheduler.disagg_decode_transfer_queue = SimpleNamespace(
        extend=MagicMock(),
        pop_transferred=MagicMock(return_value=[]),
    )

    decode_module.SchedulerDisaggregationDecodeMixin.process_decode_queue(scheduler)
    # Both new PD preallocation AND new H2D restores are blocked while D2H is in flight!
    prealloc.pop_preallocated.assert_not_called()
    prealloc.resume_retracted_reqs.assert_not_called()

    # If D2H finishes and only a Pair-blocked compact remains in retracted_queue,
    # pop_preallocated MUST be allowed so incoming main turns can unblock it!
    prealloc.pending_retract_d2h = {}
    blocked_compact = SimpleNamespace(rid="c-blocked")
    prealloc.retracted_queue = [blocked_compact]
    scheduler._pair_scheduler_active = lambda: True
    scheduler._can_resume_context_engineering_retracted_req = lambda req: False
    decode_module.SchedulerDisaggregationDecodeMixin.process_decode_queue(scheduler)
    prealloc.pop_preallocated.assert_called_once()

    # Now verify _handle_async_retraction pauses decode without over-retracting
    # when in-flight D2H will reclaim enough GPU pages.
    scheduler.enable_overlap = True
    scheduler.last_batch = None
    scheduler.server_args = SimpleNamespace(
        disaggregation_decode_enable_radix_cache=False,
        enable_pair_scheduler=False,
        retraction_policy="length",
    )
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=16, available_size=lambda: 0
    )
    scheduler.tree_cache = SimpleNamespace(evictable_size=lambda: 0)
    scheduler.metrics_reporter = SimpleNamespace(
        num_retracted_reqs=0, enable_metrics=False
    )
    scheduler.new_token_ratio_tracker = SimpleNamespace(current=1.0)
    prealloc.pending_retract_d2h = {
        "v1": SimpleNamespace(req=SimpleNamespace(effective_kv_committed_len=lambda: 64))
    }
    batch = MagicMock()
    batch.reqs = [SimpleNamespace(rid="r1")]
    batch.new_tokens_required_next_decode.return_value = 16
    scheduler._decode_paused_for_async_retract = False

    assert scheduler._handle_async_retraction(batch, kv_full_retract_flag=True) is True
    assert scheduler._decode_paused_for_async_retract is True
    batch.select_retract_decode_victims.assert_not_called()


def test_sync_hicache_ready_counts_packs_retract_d2h_and_h2d():
    cache, _, _ = _make_fake_unified_cache([])
    cache.cache_controller.ack_write_queue = [
        SimpleNamespace(finish_event=_FakeEvent(ready=True)),
        SimpleNamespace(finish_event=_FakeEvent(ready=False)),
    ]
    cache.cache_controller.ack_load_queue = [
        SimpleNamespace(finish_event=_FakeEvent(ready=True)),
    ]
    cache.cache_controller.ack_retract_d2h_queue = [
        SimpleNamespace(finish_event=_FakeEvent(ready=True)),
        SimpleNamespace(finish_event=_FakeEvent(ready=True)),
    ]
    cache.cache_controller.ack_retract_h2d_queue = [
        SimpleNamespace(finish_event=_FakeEvent(ready=True)),
    ]
    all_reduce_tensors = []

    def fake_all_reduce(tensor, op):
        all_reduce_tensors.append(tensor.tolist())
        # Simulate slower peer with only 1 D2H ready.
        tensor[2] = min(int(tensor[2].item()), 1)

    cache._all_reduce = fake_all_reduce
    cache._drain_async_work = lambda: None
    cache.writing_check = MagicMock()
    cache.loading_check = MagicMock()

    cache.check_hicache_events()
    assert all_reduce_tensors == [[1, 1, 2, 1]]
    assert cache.pop_synced_retract_ready_counts() == (1, 1)
    assert cache.pop_synced_retract_ready_counts() == (0, 0)
