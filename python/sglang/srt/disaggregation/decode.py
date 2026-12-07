"""
Life cycle of a request in the decode server

1. PreallocQueue:
    a. Initialize a receiver for each request
    b. The request handshakes first, and pre-allocate kv once there is available kv.
    c. Move the request to TransferQueue.

2. TransferQueue:
    a. Poll the receiver to check the transfer state
    b. If the transfer has finished, move the request to waiting queue

3. WaitingQueue:
    a. Use the requests in the queue to construct a PrebuiltExtendBatch
    b. Skip the prefill forward but only populate metadata

4. RunningBatch:
    a. Merge the resolved PrebuiltExtendBatch into running batch to run decoding
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.distributed import ProcessGroup

from sglang.srt.configs.mamba_utils import Mamba2CacheParams
from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVReceiver
from sglang.srt.disaggregation.decode_hicache_mixin import (
    DecodeHiCachePreallocMixin,
    DecodeHiCacheTransferMixin,
    DecodePrefixMatch,
    HiCacheRestoreGatedKVReceiver,
    HiCacheRestoreResult,
)
from sglang.srt.disaggregation.utils import (
    DisaggregationMode,
    KVClassType,
    MetadataBuffers,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    _is_fake_transfer,
    get_dsv4_c128_state_indices,
    get_kv_class,
    is_dsv4_c128_online_enabled,
    is_mla_backend,
    poll_and_all_reduce,
    poll_and_all_reduce_pp,
    poll_and_all_reduce_with_staging,
    prepare_abort,
    setup_state_kv_args,
)
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import (
    FINISH_ABORT,
    NextBatchPlan,
    ReqKvInfo,
    ScheduleBatch,
    release_req,
)
from sglang.srt.managers.schedule_policy import match_prefix_for_req
from sglang.srt.managers.pair_scheduler import (
    allow_compact_drain,
    context_engineering_pair_key,
    is_context_engineering_compact,
    is_context_engineering_main,
    select_prebuilt_admission_indices,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    DecLockRefParams,
    EvictParams,
)
from sglang.srt.mem_cache.common import (
    kv_to_page_indices,
    page_align_floor,
    release_kv_cache,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.memory_pool import (
    HybridReqToTokenPool,
    KVCache,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.observability.req_time_stats import (
    set_schedule_time_batch,
    set_time_batch,
)
from sglang.srt.runtime_context import get_disagg, get_parallel
from sglang.srt.utils import get_num_new_pages, is_npu
from sglang.srt.utils.network import NetworkAddress
from sglang.srt.utils.nvtx_utils import scheduler_nvtx_method
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)

_is_npu = is_npu()

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.scheduler import Scheduler

CLIP_MAX_NEW_TOKEN = envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get()


@dataclass
class _AsyncRetractHostCopy:
    """Pinned host KV/Mamba copy owned by an asynchronously retracted request."""

    host_kv_indices: torch.Tensor
    host_mamba_indices: Optional[torch.Tensor]
    valid_tokens: int
    aligned_tokens: int


@dataclass
class _PendingRetractD2H:
    """In-flight or overlap-staged D->H offload for a KV-pressure victim."""

    req: Req
    staged_at: float
    waiting_for_result: bool
    reason: str = "kv_pressure"
    ack: Optional[Any] = None
    cancelled: bool = False
    submitted_at: float = 0.0


@dataclass
class _PendingRetractH2D:
    """In-flight H->D restore for an asynchronously retracted request."""

    req: Req
    host_copy: _AsyncRetractHostCopy
    ack: Any
    submitted_at: float
    cancelled: bool = False


def _bootstrap_addr(req: Req) -> str:
    # FIXME: make a property of a req
    return NetworkAddress(req.bootstrap_host, req.bootstrap_port).to_host_port_str()


class DecodeReqToTokenPool:
    """
    The difference of DecodeReqToTokenPool and ReqToTokenPool is that
    DecodeReqToTokenPool subscribes memory for pre-allocated requests.

    In ReqToTokenPool, if `--max-running-requests` is 8,
    #pre-allocated + #transfer + #running <= 8, but there are in fact more memory can carry pre-allocated requests.

    In DecodeReqToTokenPool, if `--max-running-requests` is 8,
    #running <= 8, #pre-allocated + #transfer <= pre_alloc_size, so we can use the free memory to pre-allocate requests to unblock prefill.
    """

    def __init__(
        self,
        size: int,
        max_context_len: int,
        device: str,
        enable_memory_saver: bool,
        pre_alloc_size: int,
    ):
        memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
        )

        self.size = size
        # +1 padding row at index 0; see ReqToTokenPool for rationale.
        self._alloc_size = size + pre_alloc_size + 1
        self.max_context_len = max_context_len
        self.device = device
        self.pre_alloc_size = pre_alloc_size
        with memory_saver_adapter.region(tag=GPU_MEMORY_TYPE_KV_CACHE):
            self.req_to_token = torch.zeros(
                (self._alloc_size, max_context_len),
                dtype=torch.int32,
                device=device,
            )

        self.free_slots = list(range(1, self._alloc_size))
        # Slot-reuse generation counter; mirrors ReqToTokenPool. Required even
        # here: HybridMambaDecodeReqToTokenPool borrows this __init__ while
        # inheriting ReqToTokenPool.alloc, which bumps it.
        self.req_generation = torch.zeros(self._alloc_size, dtype=torch.int64)

    def write(self, indices, values):
        self.req_to_token[indices] = values

    def available_size(self):
        return len(self.free_slots)

    def alloc(self, reqs: List[Req]) -> Optional[List[int]]:
        # Indices of reqs that already have a req_pool_idx and will reuse
        # their existing slot (e.g. chunked prefill continuing across chunks).
        reusing = [i for i, r in enumerate(reqs) if r.req_pool_idx is not None]
        assert (
            len(reusing) <= 1
        ), "only one chunked request may reuse req_pool_idx in a batch"
        assert all(
            reqs[i].inflight_middle_chunks > 0 or reqs[i].kv_committed_len > 0
            for i in reusing
        ), "reusing request must be chunked or have committed KV"

        need_size = len(reqs) - len(reusing)
        if need_size > len(self.free_slots):
            return None
        select_index = self.free_slots[:need_size]
        self.free_slots = self.free_slots[need_size:]
        offset = 0
        for r in reqs:
            if r.req_pool_idx is None:
                r.req_pool_idx = select_index[offset]
                self.req_generation[r.req_pool_idx] += 1
                offset += 1
        return [r.req_pool_idx for r in reqs]

    def free(self, req: Req):
        assert req.req_pool_idx is not None, "request must have req_pool_idx"
        self.free_slots.append(req.req_pool_idx)
        req.req_pool_idx = None

    def clear(self):
        self.free_slots = list(range(1, self._alloc_size))
        self.req_generation.zero_()


class HybridMambaDecodeReqToTokenPool(HybridReqToTokenPool):
    def __init__(
        self,
        size: int,
        max_context_len: int,
        device: str,
        enable_memory_saver: bool,
        cache_params: Mamba2CacheParams,
        mamba_layer_ids: List[int],
        speculative_num_draft_tokens: int,
        enable_mamba_extra_buffer: bool,
        pre_alloc_size: int,
        enable_overlap_schedule: bool,
        mamba_size: int = None,
        start_layer: int = None,
        speculative_eagle_topk: Optional[int] = None,
        linear_replayssm_cache_len: int = 16,
        mamba_envelope_layout: bool = False,
        enable_linear_replayssm_spec: bool = False,
    ):
        DecodeReqToTokenPool.__init__(
            self,
            size=size,
            max_context_len=max_context_len,
            device=device,
            enable_memory_saver=enable_memory_saver,
            pre_alloc_size=pre_alloc_size,
        )

        self.mamba_ping_pong_track_buffer_size = 2 if enable_overlap_schedule else 1
        self.enable_mamba_extra_buffer = enable_mamba_extra_buffer
        self.enable_memory_saver = enable_memory_saver
        # Each request needs 1 main mamba slot + ping-pong slots when extra_buffer is enabled.
        # Cap the pool at max concurrent requests * slots_per_req to avoid allocating failed.
        slots_per_req = 1 + (
            self.mamba_ping_pong_track_buffer_size if enable_mamba_extra_buffer else 0
        )
        max_slots_needed = (size + pre_alloc_size) * slots_per_req
        if mamba_size is not None:
            effective_mamba_size = max(mamba_size, max_slots_needed)
            if mamba_size < max_slots_needed:
                logger.warning(
                    "mamba_size (%d) is less than decode side's max_slots_needed (%d = %d reqs * %d slots/req), "
                    "raising effective_mamba_size to %d",
                    mamba_size,
                    max_slots_needed,
                    size + pre_alloc_size,
                    slots_per_req,
                    effective_mamba_size,
                )
        else:
            effective_mamba_size = max_slots_needed
        self.start_layer = start_layer if start_layer is not None else 0
        self.layer_transfer_counter = None
        self._init_mamba_pool(
            mamba_size=effective_mamba_size,
            mamba_spec_state_size=size + pre_alloc_size,
            cache_params=cache_params,
            mamba_layer_ids=mamba_layer_ids,
            device=device,
            enable_mamba_extra_buffer=self.enable_mamba_extra_buffer,
            speculative_num_draft_tokens=speculative_num_draft_tokens,
            speculative_eagle_topk=speculative_eagle_topk,
            linear_replayssm_cache_len=linear_replayssm_cache_len,
            mamba_envelope_layout=mamba_envelope_layout,
            enable_linear_replayssm_spec=enable_linear_replayssm_spec,
        )

    def clear(self):
        self.free_slots = list(range(1, self._alloc_size))
        self.mamba_allocator.clear()


@dataclass
class DecodeRequest:
    req: Req
    kv_receiver: Optional[CommonKVReceiver]
    waiting_for_input: bool = False
    metadata_buffer_index: int = -1
    is_rebootstrap: bool = False
    # A cache-resume is a rebootstrap only for the missing suffix/boundary
    # handshake.  Unlike true retraction it may reuse decode-side radix L1/L2.
    is_cache_resume: bool = False

    # HiCache Status
    prefix_match: Optional[DecodePrefixMatch] = None
    hicache_restored_kv_indices: Optional[torch.Tensor] = None
    hicache_restored_node: Any = None
    hicache_restored_lock_params: Optional[DecLockRefParams] = None
    hicache_load_consumer_index: int = -1
    hicache_restore_status: HiCacheRestoreResult = HiCacheRestoreResult.PENDING
    hicache_load_ack: Any = None
    compact_resume_started_at: float = 0.0
    compact_resume_cancelled: bool = False
    compact_resume_committed: bool = False

    @property
    def seqlen(self) -> int:
        return self.req.seqlen

    @property
    def priority(self) -> Optional[int]:
        return self.req.priority


class DecodePreallocQueue(DecodeHiCachePreallocMixin):
    """
    Store the requests that are preallocating.
    """

    def __init__(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: BaseTokenToKVPoolAllocator,
        draft_token_to_kv_pool: Optional[KVCache],
        req_to_metadata_buffer_idx_allocator: ReqToMetadataIdxAllocator,
        metadata_buffers: MetadataBuffers,
        scheduler: Scheduler,
        transfer_queue: DecodeTransferQueue,
        tree_cache: BasePrefixCache,
        gloo_group: ProcessGroup,
        tp_rank: int,
        tp_size: int,
        dp_size: int,
        gpu_id: int,
        bootstrap_port: int,
        max_total_num_tokens: int,
        pp_rank: int,
        num_reserved_decode_tokens: int,
        transfer_backend: TransferBackend,
    ):
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.token_to_kv_pool = token_to_kv_pool_allocator.get_kvcache()
        self.draft_token_to_kv_pool = draft_token_to_kv_pool
        self.is_mla_backend = is_mla_backend(self.token_to_kv_pool)
        self.metadata_buffers = metadata_buffers
        self.req_to_metadata_buffer_idx_allocator = req_to_metadata_buffer_idx_allocator
        self.scheduler = scheduler
        self.transfer_queue = transfer_queue
        self.tree_cache = tree_cache
        self.gloo_group = gloo_group
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.dp_size = dp_size
        self.gpu_id = gpu_id
        self.bootstrap_port = bootstrap_port
        self.max_total_num_tokens = max_total_num_tokens
        self.pp_rank = pp_rank
        self.pp_size = scheduler.ps.pp_size
        self.num_reserved_decode_tokens = num_reserved_decode_tokens
        self.transfer_backend = transfer_backend
        # Queue for requests pending pre-allocation
        self.queue: List[DecodeRequest] = []
        self.retracted_queue: List[Req] = []
        self.pending_retract_d2h: Dict[str, _PendingRetractD2H] = {}
        self.pending_retract_h2d: Dict[str, _PendingRetractH2D] = {}
        self.pending_compact_resumes: Dict[str, DecodeRequest] = {}
        self._synced_free_req_slots: Optional[int] = None
        self._synced_kv_avail_tokens: Optional[int] = None
        self.pending_reqs: List[DecodeRequest] = []
        self._ensure_retry_count: Dict[str, int] = {}
        self._max_ensure_retries: int = 15  # scheduling cycles
        self._ensure_last_attempt_time: Dict[str, float] = {}
        self._ensure_retry_interval: float = 1.0  # seconds
        # Retracted requests staged for rebootstrap while generation is paused.
        # Enqueued into ``self.queue`` only on ``continue_generation`` so the
        # prefix KV is recomputed under the post-retract (updated) weights.
        # NOTE: requests held here are not reachable by ``/abort_request``; to
        # support aborting them we would need an additional fix in the
        # scheduler. In practice this shouldn't arise in the RL scenario.
        self.held_rebootstrap_reqs: List[Req] = []
        self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()
        if self.enable_staging and self.is_mla_backend:
            raise RuntimeError(
                "SGLANG_DISAGG_STAGING_BUFFER is designed for non-MLA models "
                "(e.g. GQA, MHA). MLA models should not set this flag."
            )
        self.kv_manager = self._init_kv_manager()
        if self.enable_staging:
            self.transfer_queue._init_staging_handler(self.kv_manager)

        if (
            self.scheduler.tp_worker.is_hybrid_swa
            and not self._uses_swa_tail_prealloc()
        ):
            # Fallback for SWA allocators that still allocate the SWA pool at
            # full prompt length.
            self.max_total_num_tokens = min(
                self.max_total_num_tokens,
                self.scheduler.tp_worker.model_runner.swa_max_total_num_tokens,
            )

    def _uses_swa_tail_prealloc(self) -> bool:
        return (
            isinstance(self.token_to_kv_pool, (SWAKVPool, DeepSeekV4TokenToKVPool))
            and self.token_to_kv_pool_allocator.page_size > 1
            and hasattr(self.token_to_kv_pool_allocator, "alloc_extend_swa_tail")
        )

    def _swa_tail_len(self, seq_len: int) -> int:
        if not self._uses_swa_tail_prealloc() or seq_len <= 0:
            return max(seq_len, 0)

        window_size = self.scheduler.sliding_window_size
        if window_size is None or window_size <= 0:
            return seq_len

        page_size = self.token_to_kv_pool_allocator.page_size
        window_start = max(0, seq_len - window_size)
        window_start = (window_start // page_size) * page_size
        return seq_len - window_start

    def _swa_retractable_len(self, req: Req) -> int:
        if not self._uses_swa_tail_prealloc():
            return len(req.origin_input_ids) + len(req.output_ids)
        return self._swa_tail_len(len(req.origin_input_ids)) + len(req.output_ids)

    def _prealloc_kv_lens(self, req: Req) -> Tuple[int, int]:
        allocated_kv_len = self._pre_alloc_fill_len(req)
        if self._uses_swa_tail_prealloc():
            return allocated_kv_len, self._swa_tail_len(allocated_kv_len)
        return allocated_kv_len, allocated_kv_len

    def _prealloc_required_tokens(self, req: Req) -> Tuple[int, int]:
        full_len, swa_len = self._prealloc_kv_lens(req)
        swa_reserved = self.num_reserved_decode_tokens
        if self.scheduler.server_args.disable_radix_cache:
            swa_reserved = 0
        return (
            full_len + self.num_reserved_decode_tokens,
            swa_len + swa_reserved,
        )

    def _init_kv_manager(self) -> CommonKVManager:
        kv_args_class = get_kv_class(self.transfer_backend, KVClassType.KVARGS)
        kv_args = kv_args_class()

        attn_tp_size = get_parallel().attn_tp_size
        kv_args.engine_rank = self.tp_rank % (attn_tp_size)

        kv_args.pp_rank = self.pp_rank
        kv_args.system_dp_rank = self.scheduler.ps.dp_rank
        kv_args.kv_cache_dtype_str = (
            self.scheduler.tp_worker.model_runner.kv_cache_dtype_str
        )
        transfer_kv_pool = (
            self.scheduler.hisparse_coordinator.mem_pool_host
            if self.scheduler.enable_hisparse
            else self.token_to_kv_pool
        )
        kv_data_ptrs, kv_data_lens, kv_item_lens = (
            transfer_kv_pool.get_contiguous_buf_infos()
        )
        kv_data_mem_kinds = (
            ["DRAM"] * len(kv_data_ptrs)
            if self.scheduler.enable_hisparse
            else ["VRAM"] * len(kv_data_ptrs)
        )
        if self.scheduler.enable_hisparse and isinstance(
            self.token_to_kv_pool, DeepSeekV4TokenToKVPool
        ):
            device_kv_data_ptrs, device_kv_data_lens, device_kv_item_lens = (
                self.token_to_kv_pool.get_contiguous_buf_infos()
            )
            c4_layer_num = self.scheduler.hisparse_coordinator.mem_pool_host.layer_num
            kv_data_ptrs += device_kv_data_ptrs[c4_layer_num:]
            kv_data_lens += device_kv_data_lens[c4_layer_num:]
            kv_item_lens += device_kv_item_lens[c4_layer_num:]
            kv_data_mem_kinds += ["VRAM"] * len(device_kv_data_ptrs[c4_layer_num:])
        if self.draft_token_to_kv_pool is not None:
            # We should also transfer draft model kv cache. The indices are
            # always shared with a target model.
            draft_kv_data_ptrs, draft_kv_data_lens, draft_kv_item_lens = (
                self.draft_token_to_kv_pool.get_contiguous_buf_infos()
            )
            kv_data_ptrs += draft_kv_data_ptrs
            kv_data_lens += draft_kv_data_lens
            kv_item_lens += draft_kv_item_lens
            kv_data_mem_kinds += ["VRAM"] * len(draft_kv_data_ptrs)

        kv_args.kv_data_ptrs = kv_data_ptrs
        kv_args.kv_data_lens = kv_data_lens
        kv_args.kv_item_lens = kv_item_lens
        kv_args.kv_layer_ids = (
            self.token_to_kv_pool.get_kv_layer_ids()
            if self.draft_token_to_kv_pool is None
            and hasattr(self.token_to_kv_pool, "get_kv_layer_ids")
            else []
        )
        if self.transfer_backend == TransferBackend.NIXL:
            kv_args.kv_data_mem_kinds = kv_data_mem_kinds
        kv_args.page_size = self.token_to_kv_pool.page_size

        kv_args.aux_data_ptrs, kv_args.aux_data_lens, kv_args.aux_item_lens = (
            self.metadata_buffers.get_buf_infos()
        )

        setup_state_kv_args(
            kv_args,
            self.token_to_kv_pool,
            self.draft_token_to_kv_pool,
            total_kv_layers=self.scheduler.model_config.num_hidden_layers,
            req_to_token_pool=getattr(self, "req_to_token_pool", None),
        )

        kv_args.ib_device = self.scheduler.server_args.disaggregation_ib_device
        kv_args.gpu_id = self.scheduler.ps.gpu_id
        kv_manager_class = get_kv_class(self.transfer_backend, KVClassType.MANAGER)
        kv_manager = kv_manager_class(
            kv_args,
            DisaggregationMode.DECODE,
            self.scheduler.server_args,
            self.is_mla_backend,
        )
        if hasattr(kv_manager, "set_metadata_buffers"):
            kv_manager.set_metadata_buffers(self.metadata_buffers)
        # Staging buffer setup (only when heterogeneous TP staging is enabled)
        if self.enable_staging and not self.is_mla_backend:
            kv_pool_for_heads = self.token_to_kv_pool
            if hasattr(kv_pool_for_heads, "full_kv_pool"):
                kv_pool_for_heads = kv_pool_for_heads.full_kv_pool
            per_rank_kv_heads = getattr(kv_pool_for_heads, "head_num", 0)
            if per_rank_kv_heads > 0:
                kv_args.kv_head_num = per_rank_kv_heads
                kv_args.total_kv_head_num = per_rank_kv_heads * attn_tp_size
            if hasattr(kv_manager, "set_kv_buffer_tensors"):
                kv_pool = kv_pool_for_heads
                if hasattr(kv_pool, "k_buffer") and hasattr(kv_pool, "v_buffer"):
                    kv_manager.set_kv_buffer_tensors(
                        kv_pool.k_buffer, kv_pool.v_buffer, kv_pool.page_size
                    )
        return kv_manager

    def add(
        self,
        req: Req,
        is_retracted: bool = False,
        is_rebootstrap: bool = False,
        is_cache_resume: bool = False,
    ) -> None:
        """Add a request to the pending queue.

        ``is_rebootstrap`` marks a PD true-retraction request whose prefix KV
        must be recomputed by the original prefill worker under the current
        weights (rather than resumed from stale CPU KV). It otherwise follows the
        same bootstrap-handshake path as a fresh request; the ``/generate``
        dispatch happens later, after preallocation and ``send_metadata`` (see
        ``pop_preallocated``).
        """
        if self._check_if_req_exceed_kv_capacity(req):
            return

        if is_retracted:
            req.retraction_mb_id = None
            self.retracted_queue.append(req)
        else:
            decode_req = self._create_receiver_and_enqueue(
                req,
                is_rebootstrap=is_rebootstrap,
                is_cache_resume=is_cache_resume,
            )

            # NOTE: fake transfer does not need to resolve prefill dp rank in the pending queue
            if _is_fake_transfer(req, self.scheduler.server_args):
                decode_req.kv_receiver.init(0)
                return

            # Fast path: cache-only lookup, no network calls
            prefill_dp_rank = self._resolve_prefill_dp_rank(req)
            if prefill_dp_rank is not None:
                decode_req.kv_receiver.init(prefill_dp_rank)
                return

            self.pending_reqs.append(decode_req)

    def _match_prefix_and_lock(
        self, req: Req, token_ids: Optional[Sequence[int]] = None
    ) -> DecodePrefixMatch:
        """
        Match a request against the decode-side radix cache, lock the matched
        node to prevent eviction, and return the matched prefix information.
        """
        if token_ids is None:
            token_ids = req.origin_input_ids
        # A PD decode worker receives the post-prefill Mamba state for this
        # request through the state transfer.  It therefore only needs radix
        # matching to reuse Full-Attention KV.  Do not apply this optimization
        # to Full+SWA+Mamba caches: their request-local SWA state has separate
        # reuse constraints that are not covered by the Mamba handoff.
        match_full_kv_only = (
            self.tree_cache.supports_mamba()
            and not self.tree_cache.supports_swa()
            and StateType.MAMBA in self.kv_manager.kv_args.state_types
        )
        result = match_prefix_for_req(
            self.tree_cache,
            req,
            token_ids,
            cow_mamba=self.tree_cache.supports_mamba() and not match_full_kv_only,
            include_req=True,
            match_full_kv_only=match_full_kv_only,
        )
        # Always lock to match aggregated scheduling behavior
        lock_result = self.tree_cache.inc_lock_ref(result.last_device_node)
        req.radix_lock_node = result.last_device_node
        req.radix_lock_prefix_len = len(result.device_indices)
        req.swa_uuid_for_lock = lock_result.swa_uuid_for_lock
        req.skip_lock_node_ids = lock_result.skip_lock_node_ids
        prefix_match = self._build_decode_prefix_match(
            req,
            result,
            token_ids,
            match_full_kv_only=match_full_kv_only,
        )
        # Make prefix misses actionable without inferring eviction causality from
        # a single match.  The status describes the longest observable KV path
        # and whether a host/storage fallback contributed to the match.
        expected_kv_len = len(token_ids)
        missing_kv_len = max(0, expected_kv_len - result.full_kv_hit_length)
        has_l2 = prefix_match.l2_host_hit_length > 0
        has_l3 = prefix_match.l3_storage_hit_length > 0
        has_fallback = has_l2 or has_l3
        if missing_kv_len == 0:
            kv_match_status = "full"
        elif prefix_match.l1_prefix_len > 0 and has_fallback:
            kv_match_status = "partial_device_with_fallback"
        elif prefix_match.l1_prefix_len > 0:
            kv_match_status = "partial_device_only"
        elif has_l2:
            kv_match_status = "partial_host_only"
        elif has_l3:
            kv_match_status = "partial_storage_only"
        else:
            kv_match_status = "no_prefix"
        kv_fallback = "l2+l3" if has_l2 and has_l3 else "l2" if has_l2 else "l3" if has_l3 else "none"
        if self.scheduler.metrics_reporter.is_stats_logging_rank:
            logger.info(
                "Decode prefix match: rid=%s kind=%s pair_key=%s mode=%s "
                "input_len=%d l1_hit=%d l2_hit=%d l3_hit=%d "
                "decode_prefix_len=%d full_kv_hit=%d "
                "mamba_host_hit=%d mamba_branching_seqlen=%s "
                "cache_protected_len=%s kv_match_status=%s "
                "kv_missing_tokens=%d kv_fallback=%s",
                req.rid,
                "compact" if req.is_context_engineering_compact() else "main",
                req.context_engineering_pair_key,
                "full_kv_only" if match_full_kv_only else "all_components",
                len(token_ids),
                prefix_match.l1_prefix_len,
                prefix_match.l2_host_hit_length,
                prefix_match.l3_storage_hit_length,
                prefix_match.decode_prefix_len,
                result.full_kv_hit_length,
                result.mamba_host_hit_length,
                result.mamba_branching_seqlen,
                result.cache_protected_len,
                kv_match_status,
                missing_kv_len,
                kv_fallback,
            )
        return prefix_match

    def _release_prefix_lock(self, req: Req) -> None:
        """Release the decode-side prefix lock with its component skip mask."""
        lock_node = getattr(req, "radix_lock_node", None)
        if lock_node is None:
            lock_node = req.last_node
        self.tree_cache.dec_lock_ref(
            lock_node,
            DecLockRefParams(
                swa_uuid_for_lock=req.swa_uuid_for_lock,
                skip_lock_node_ids=req.skip_lock_node_ids,
            ),
        )
        req.radix_lock_node = None
        req.radix_lock_prefix_len = None

    def _resolve_prefill_dp_rank(self, req: Req) -> Optional[int]:
        prefill_info = self.kv_manager.prefill_info_table.get(_bootstrap_addr(req))
        # If None, it will go to the slow path and resolve prefill_info by _ensure_prefill_info then cache it
        if prefill_info is None:
            return None

        if req.disagg_prefill_dp_rank is not None:
            return req.disagg_prefill_dp_rank

        if prefill_info.dp_size == 1:
            return 0

        if (
            prefill_info.follow_bootstrap_room
            and not envs.SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK.get()
        ):
            return req.bootstrap_room % prefill_info.dp_size

        return None

    def _create_receiver_and_enqueue(
        self,
        req: Req,
        is_rebootstrap: bool = False,
        is_cache_resume: bool = False,
    ) -> DecodeRequest:
        backend = (
            TransferBackend.FAKE
            if _is_fake_transfer(req, self.scheduler.server_args)
            else self.transfer_backend
        )
        kv_receiver_class = get_kv_class(backend, KVClassType.RECEIVER)

        kv_receiver = kv_receiver_class(
            mgr=self.kv_manager,
            bootstrap_addr=_bootstrap_addr(req),
            bootstrap_room=req.bootstrap_room,
        )

        decode_req = DecodeRequest(
            req=req,
            kv_receiver=kv_receiver,
            is_rebootstrap=is_rebootstrap,
            is_cache_resume=is_cache_resume,
        )
        self.queue.append(decode_req)
        return decode_req

    def hold_rebootstrap(self, req: Req) -> None:
        """Stage a retracted request for rebootstrap without enqueuing it yet.

        Retraction is always paired with a weight update
        (``pause_generation(mode="retract")`` -> ``update_weights`` ->
        ``continue_generation``). Enqueuing the rebootstrap into ``self.queue``
        here would leave the preallocation queue non-empty, which makes the
        scheduler non-idle so ``update_weights``' post-update cache flush
        asserts and crashes the decode worker. Instead we hold the request and
        enqueue it from ``enqueue_held_rebootstrap`` on resume, so its prefix KV
        is recomputed by the prefill worker under the updated weights.
        """
        self.held_rebootstrap_reqs.append(req)

    def enqueue_held_rebootstrap(self) -> None:
        """Enqueue all staged rebootstrap requests when generation resumes."""
        held = self.held_rebootstrap_reqs
        self.held_rebootstrap_reqs = []
        for req in held:
            self.add(req, is_rebootstrap=True)

    def add_cache_resume(self, req: Req) -> None:
        """Re-admit a compact whose committed KV is owned by decode radix."""

        self.add(req, is_rebootstrap=True, is_cache_resume=True)

    def _compact_resume_min_across_ranks(self, local_value: int) -> int:
        # HiCache load-back completion is collective across attention ranks.
        value = torch.tensor(local_value, dtype=torch.int, device="cpu")
        self.tree_cache._all_reduce_attn_groups(value, torch.distributed.ReduceOp.MIN)
        return int(value.item())

    def can_piggyback_free_req_slots(self) -> bool:
        """True when reducing across self.gloo_group covers all attention ranks."""
        if (
            getattr(self, "pp_size", 1) != 1
            or getattr(self, "gloo_group", None) is None
        ):
            return False
        req_pool = getattr(self, "req_to_token_pool", None)
        if req_pool is None or not callable(getattr(req_pool, "available_size", None)):
            return False
        tree_cache = getattr(self, "tree_cache", None)
        attn_cp_group = getattr(tree_cache, "attn_cp_group", None)
        if (
            attn_cp_group is not None
            and torch.distributed.get_world_size(group=attn_cp_group) > 1
        ):
            return False
        attn_tp_group = getattr(tree_cache, "attn_tp_group", None)
        if (
            attn_tp_group is not None
            and attn_tp_group is not self.gloo_group
            and torch.distributed.get_world_size(group=attn_tp_group) > 1
        ):
            return False
        return True

    def set_synced_free_req_slots(self, slots: int) -> None:
        self._synced_free_req_slots = int(slots)

    def clear_synced_free_req_slots(self) -> None:
        self._synced_free_req_slots = None

    def consume_synced_free_req_slots(self) -> Optional[int]:
        slots = getattr(self, "_synced_free_req_slots", None)
        self._synced_free_req_slots = None
        return slots

    def _local_kv_avail_for_async_retract(self) -> Optional[int]:
        kv_alloc = getattr(self, "token_to_kv_pool_allocator", None)
        if kv_alloc is None or not callable(getattr(kv_alloc, "available_size", None)):
            return None
        local_avail = int(kv_alloc.available_size())
        server_args = getattr(getattr(self, "scheduler", None), "server_args", None)
        if getattr(server_args, "disaggregation_decode_enable_radix_cache", False):
            evict_fn = getattr(getattr(self, "tree_cache", None), "evictable_size", None)
            if callable(evict_fn):
                local_avail += int(evict_fn())
        return local_avail

    def set_synced_kv_avail_tokens(self, tokens: int) -> None:
        self._synced_kv_avail_tokens = int(tokens)

    def clear_synced_kv_avail_tokens(self) -> None:
        self._synced_kv_avail_tokens = None

    def consume_synced_kv_avail_tokens(self) -> Optional[int]:
        tokens = getattr(self, "_synced_kv_avail_tokens", None)
        self._synced_kv_avail_tokens = None
        return tokens

    def compact_resume_free_req_slots(self) -> int:
        synced = self.consume_synced_free_req_slots()
        if synced is not None:
            return synced
        return self._compact_resume_min_across_ranks(
            self.req_to_token_pool.available_size()
        )

    def _compact_resume_has_capacity(self, local_capacity: bool) -> bool:
        return bool(self._compact_resume_min_across_ranks(int(local_capacity)))

    def _compact_resume_min_flags(self, flags: Sequence[int]) -> list[int]:
        value = torch.tensor(list(flags), dtype=torch.int, device="cpu")
        self.tree_cache._all_reduce_attn_groups(value, torch.distributed.ReduceOp.MIN)
        return [int(v) for v in value.tolist()]

    def restore_cache_paused_req(self, req: Req) -> bool:
        """Prepare a local resume or admit it after asynchronous restore."""
        if req.rid in self.pending_compact_resumes:
            pending = self.pending_compact_resumes[req.rid]
            if not self.compact_resume_ready(req):
                return False
            self._finish_cache_paused_resume(pending)
            del self.pending_compact_resumes[req.rid]
            return True

        length = req.context_engineering_pause_committed_len
        node_id = req.context_engineering_pause_node
        if length <= 0 or node_id is None:
            return False

        # O(1) boundary check without copying (origin_input_ids + output_ids).
        input_len = len(req.origin_input_ids)
        total_len = input_len + len(req.output_ids)
        pending_token_id = req.context_engineering_pause_pending_token_id
        if total_len == length:
            if pending_token_id is None or length < input_len:
                raise RuntimeError(
                    f"Compact local cache resume lost its pending token: rid={req.rid} "
                    f"committed_len={length} visible_tokens={total_len}"
                )
            req.output_ids.append(pending_token_id)
            total_len += 1
        boundary_token_id = (
            req.output_ids[length - input_len]
            if total_len == length + 1 and length >= input_len
            else (
                req.origin_input_ids[length]
                if total_len == length + 1
                else None
            )
        )
        if (
            total_len != length + 1
            or pending_token_id is None
            or boundary_token_id != pending_token_id
        ):
            raise RuntimeError(
                f"Compact local cache resume boundary mismatch: rid={req.rid} "
                f"committed_len={length} visible_tokens={total_len}"
            )

        tree_core = self.tree_cache.tree_core
        # O(depth) L1 fast path using the exact paused node_id, skipping two
        # full-length match_prefix_for_req() tree walks when KV & Mamba are
        # still GPU-resident.
        fast_l1_hit = False
        mamba_dev = None
        collect_fn = getattr(tree_core, "collect_full_kv_indices_to_node", None)
        if callable(collect_fn):
            mamba_dev = tree_core.get_component_device_value(
                node_id, ComponentType.MAMBA
            )
            if mamba_dev is not None:
                fast_full = collect_fn(node_id)
                if fast_full is not None and len(fast_full[0]) == length:
                    device_indices, last_device_node = fast_full
                    host_hit_length = 0
                    has_mamba_checkpoint = True
                    fast_l1_hit = True

        if not fast_l1_hit:
            token_ids = (req.origin_input_ids + req.output_ids)[:length]
            mamba_match = match_prefix_for_req(
                self.tree_cache, req, token_ids, include_req=True
            )
            mamba_dev = tree_core.get_component_device_value(
                node_id, ComponentType.MAMBA
            )
            has_mamba_checkpoint = mamba_match.best_match_node == node_id and (
                mamba_dev is not None
                or tree_core.component_has_host_value_only(
                    node_id, ComponentType.MAMBA
                )
            )
            full_match = match_prefix_for_req(
                self.tree_cache,
                req,
                token_ids,
                include_req=True,
                match_full_kv_only=True,
            )
            device_indices = full_match.device_indices
            last_device_node = full_match.last_device_node
            host_hit_length = full_match.host_hit_length

        prefix_len = len(device_indices)
        total_prefix_len = prefix_len + host_hit_length
        fill_len = self._pre_alloc_fill_len(req)
        pool = self.req_to_token_pool
        required_mamba_slots = 1
        if pool.enable_mamba_extra_buffer:
            required_mamba_slots += (
                1
                if pool.enable_mamba_extra_buffer_lazy
                else pool.mamba_ping_pong_track_buffer_size
            )
        pm = DecodePrefixMatch(
            prefix_indices=device_indices,
            l2_host_hit_length=host_hit_length,
            l3_storage_hit_length=0,
            last_device_node=last_device_node,
            match_full_kv_only=False,
        )
        lock = self.tree_cache.inc_lock_ref(last_device_node)
        req.radix_lock_node = last_device_node
        req.radix_lock_prefix_len = prefix_len
        req.swa_uuid_for_lock = lock.swa_uuid_for_lock
        req.skip_lock_node_ids = lock.skip_lock_node_ids
        allocated = False
        retained = False
        try:
            needed = self._required_alloc_tokens(
                fill_len=length, prefix_len=prefix_len
            )
            available = self.token_to_kv_pool_allocator.available_size()
            mamba_free = pool.mamba_allocator.available_size()
            mamba_available = mamba_free + self.tree_cache.mamba_evictable_size()
            reserved_tokens = self._hicache_pending_restore_tokens()
            local_has_capacity = (
                has_mamba_checkpoint
                and total_prefix_len == fill_len == length
                and pool.available_size() >= 1
                and mamba_available >= required_mamba_slots
                and available + self.tree_cache.full_evictable_size()
                >= needed + reserved_tokens
            )
            # When every rank has a full L1 hit with enough free KV & Mamba slots
            # without eviction and no ongoing load_back, combine capacity + direct
            # L1 admission checks into a single Gloo MIN collective.
            local_fast_l1_direct = (
                local_has_capacity
                and host_hit_length == 0
                and mamba_dev is not None
                and needed == 0
                and available >= reserved_tokens
                and mamba_free >= required_mamba_slots
                and not self.tree_cache.ongoing_load_back
            )
            cap_ok, fast_l1_direct_ok = self._compact_resume_min_flags(
                (int(local_has_capacity), int(local_fast_l1_direct))
            )
            if not cap_ok:
                return False
            allocated = (
                self._pre_alloc(req, device_indices, prefix_len, length)
                is not None
            )
            if allocated:
                # The complete prefix belongs to the radix cache. Rollback
                # must not treat the unrestored portion as request-owned KV.
                req.cache_protected_len = length
                req.radix_lock_prefix_len = length
            else:
                pool.free_mamba_cache(req)
                pool.free(req)
                req.kv = None
                req.kv_committed_len = 0

            if fast_l1_direct_ok and allocated:
                pm.mamba_host_hit_length = 0
                pending = DecodeRequest(
                    req=req,
                    kv_receiver=None,
                    prefix_match=pm,
                    compact_resume_started_at=time.monotonic(),
                )
                pending.hicache_restore_status = HiCacheRestoreResult.READY
                self._finish_cache_paused_resume(pending)
                retained = True
                return True

            # Preallocation only allocates the request state here. Check the
            # actual KV capacity after eviction before attempting load-back.
            if not self._compact_resume_has_capacity(
                allocated
                and self.token_to_kv_pool_allocator.available_size()
                >= needed + reserved_tokens
            ):
                return False

            # _pre_alloc may evict the checkpoint to make room for the active
            # state. Re-evaluate Mamba residency after that eviction.
            mamba_on_host = tree_core.component_has_host_value_only(
                node_id, ComponentType.MAMBA
            )
            pm.mamba_host_hit_length = int(mamba_on_host)

            pending = DecodeRequest(
                req=req,
                kv_receiver=None,
                prefix_match=pm,
                compact_resume_started_at=time.monotonic(),
            )
            # L1 hits can proceed directly unless another load batch may still
            # be materializing the matched prefix.
            if self._compact_resume_has_capacity(
                not pm.needs_local_restore and not self.tree_cache.ongoing_load_back
            ):
                pending.hicache_restore_status = HiCacheRestoreResult.READY
                self._finish_cache_paused_resume(pending)
                retained = True
                return True

            self.pending_compact_resumes[req.rid] = pending
            retained = True
            if self.tp_rank == 0:
                logger.info(
                    "Compact cache resume queued rid=%s kv_host_tokens=%d "
                    "mamba_host=%d",
                    req.rid, pm.restore_token_count, pm.mamba_host_hit_length,
                )
            return False
        finally:
            if not allocated:
                self.tree_cache._dec_req_lock(req)
            elif not retained:
                release_kv_cache(req, self.tree_cache, is_insert=False)
                req.detach_gpu_state_for_cache_pause(length)

    def compact_resume_ready(self, req: Req) -> bool:
        pending = self.pending_compact_resumes.get(req.rid)
        return (
            pending is not None
            and not pending.compact_resume_cancelled
            and pending.hicache_restore_status == HiCacheRestoreResult.READY
            and pending.compact_resume_committed
        )

    def _commit_compact_restore(self, pending: DecodeRequest) -> None:
        if not pending.compact_resume_committed:
            if pending.prefix_match.needs_local_restore:
                self.transfer_queue._commit_hicache_local_restore_to_req(pending)
            pending.compact_resume_committed = True

    def _finish_cache_paused_resume(self, pending: DecodeRequest) -> None:
        req = pending.req
        pm = pending.prefix_match
        length = req.context_engineering_pause_committed_len
        node_id = req.context_engineering_pause_node
        pool = self.req_to_token_pool
        tree_core = self.tree_cache.tree_core
        self._commit_compact_restore(pending)
        # The checkpoint belongs to radix; decoding must use its own slot.
        source = tree_core.get_component_device_value(node_id, ComponentType.MAMBA)
        if source is None:
            raise RuntimeError(f"Mamba checkpoint missing after restore for {req.rid}")
        if pool.mamba_ckpt_pool is not None:
            pool.mamba_ckpt_pool.load_to_active(
                pool.mamba_pool, source, req.mamba_pool_idx.view(-1)
            )
        else:
            translate = pool.translate_mamba_indices
            pool.mamba_pool.copy_from(
                translate(source), translate(req.mamba_pool_idx.view(-1))
            )
        req.mamba_needs_clear = False
        req.kv_committed_len = length
        req.is_retracted = False
        req.is_context_engineering_cache_paused = False
        req.context_engineering_pause_committed_len = 0
        req.context_engineering_pause_pending_token_id = None
        self.tree_cache.dec_host_lock_refs(req.context_engineering_pause_host_lock)
        req.context_engineering_pause_host_lock = None
        req.context_engineering_pause_node = None
        logger.info(
            "Compact local cache resume rid=%s committed_len=%d "
            "kv_host_tokens=%d mamba_host=%d prefill_recompute=0",
            req.rid,
            length,
            pm.l2_host_hit_length,
            pm.mamba_host_hit_length,
        )

    def release_compact_resume(self, pending: DecodeRequest) -> None:
        """Release request-local allocations, preserving the paused checkpoint."""
        req = pending.req
        length = req.context_engineering_pause_committed_len
        self.transfer_queue._clean_hicache_prefetch_resources(pending)
        release_kv_cache(req, self.tree_cache, is_insert=False)
        req.detach_gpu_state_for_cache_pause(length)
        del self.pending_compact_resumes[req.rid]

    def advance_compact_resumes(self) -> None:
        """Finalize ready requests; clean up cancelled restores after their ACK."""
        for pending in list(self.pending_compact_resumes.values()):
            req = pending.req
            status = pending.hicache_restore_status
            if pending.hicache_load_ack is not None:
                continue
            if status == HiCacheRestoreResult.PENDING:
                # Queued restores may legitimately wait for a producer slot.
                continue
            if pending.compact_resume_cancelled:
                self.release_compact_resume(pending)
                self.clear_synced_free_req_slots()
                self.clear_synced_kv_avail_tokens()
                self.tree_cache.dec_host_lock_refs(req.context_engineering_pause_host_lock)
                req.context_engineering_pause_host_lock = None
                req.context_engineering_pause_node = None
                req.context_engineering_pause_pending_token_id = None
                req.context_engineering_pause_committed_len = 0
                req.is_context_engineering_cache_paused = False
                continue
            if status == HiCacheRestoreResult.FAILED:
                self.release_compact_resume(pending)
                self.clear_synced_free_req_slots()
                self.clear_synced_kv_avail_tokens()
                raise RuntimeError(f"Local cache restore failed for {req.rid}")
            if not pending.compact_resume_committed:
                self._commit_compact_restore(pending)
                if self.tp_rank == 0:
                    logger.info(
                        "Compact cache resume ready rid=%s elapsed_ms=%.3f, server time: %s",
                        req.rid,
                        (time.monotonic() - pending.compact_resume_started_at) * 1000,
                        datetime.now().isoformat(timespec="milliseconds"),
                    )

    def drain_compact_resumes(self) -> None:
        """Reclaim local resume allocations after the load stream is drained."""
        for pending in list(self.pending_compact_resumes.values()):
            if pending.compact_resume_cancelled:
                pending.hicache_load_ack = None
                pending.hicache_restore_status = HiCacheRestoreResult.READY
            else:
                self.release_compact_resume(pending)
        self.advance_compact_resumes()

    @staticmethod
    def _rebootstrap_prefill_len(req: Req) -> int:
        if getattr(req, "pd_rebootstrap_in_progress", False):
            return len(req.origin_input_ids) + len(req.output_ids)
        return len(req.origin_input_ids)

    @staticmethod
    def _pre_alloc_fill_len(req: Req) -> int:
        if getattr(req, "pd_rebootstrap_in_progress", False):
            # pause_generation(retract) already popped the boundary token out of
            # output_ids (it is replayed via the decode-side override at commit
            # time), so output_ids here is prompt + emitted-tokens-minus-boundary,
            # i.e. the original seqlen - 1. The prefill recomputes KV for *all* of
            # these tokens, leaving no just-sampled "pending" token in the list, so
            # we allocate exactly len(origin)+len(output_ids) with no -1 (unlike
            # normal decode, where the last token's KV has not been written yet).
            # This is the same token count as offloading-based retraction, where
            # offload_kv_cache saves seqlen-1 tokens; the boundary token's KV is
            # (re)computed on the decode side once generation resumes.
            return len(req.origin_input_ids) + len(req.output_ids)
        return len(req.origin_input_ids) + max(len(req.output_ids) - 1, 0)

    def _check_if_req_exceed_kv_capacity(self, req: Req) -> bool:
        input_len = self._rebootstrap_prefill_len(req)
        if input_len > self.max_total_num_tokens:
            message = f"Request {req.rid} exceeds the maximum number of tokens: {input_len} > {self.max_total_num_tokens}"
            logger.error(message)
            prepare_abort(req, message, status_code=HTTPStatus.BAD_REQUEST)
            self.scheduler.output_streamer.stream_output([req], req.return_logprob)
            return True
        if self._uses_swa_tail_prealloc():
            _, swa_required = self._prealloc_required_tokens(req)
            swa_capacity = self.token_to_kv_pool_allocator.size_swa
            if swa_required > swa_capacity:
                message = (
                    f"Request {req.rid} requires too many SWA KV tokens for "
                    f"decode preallocation: {swa_required} > {swa_capacity}"
                )
                logger.error(message)
                prepare_abort(req, message, status_code=HTTPStatus.BAD_REQUEST)
                self.scheduler.output_streamer.stream_output([req], req.return_logprob)
                return True
        return False

    def extend(self, reqs: List[Req], is_retracted: bool = False) -> None:
        """Add a request to the pending queue."""
        for req in reqs:
            self.add(req, is_retracted=is_retracted)

    def release_memory_occupation(self):
        self.queue.clear()
        for req in self.retracted_queue:
            host_copy = getattr(req, "kv_cache_cpu", None)
            if isinstance(host_copy, _AsyncRetractHostCopy):
                self.free_async_retract_host_copy(host_copy)
                del req.kv_cache_cpu
        self.retracted_queue.clear()
        if hasattr(self.kv_manager, "deregister_buffer_to_engine"):
            self.kv_manager.deregister_buffer_to_engine()

    def resume_memory_occupation(self):
        if hasattr(self.kv_manager, "register_buffer_to_engine"):
            self.kv_manager.register_buffer_to_engine()

    def has_pending_async_retractions(self) -> bool:
        return bool(
            getattr(self, "pending_retract_d2h", None)
            or getattr(self, "pending_retract_h2d", None)
        )

    def free_async_retract_host_copy(self, host_copy: Any) -> None:
        if not isinstance(host_copy, _AsyncRetractHostCopy):
            return
        cc = getattr(self.tree_cache, "cache_controller", None)
        if cc is not None and hasattr(cc, "free_retract_host_copy"):
            cc.free_retract_host_copy(
                host_copy.host_kv_indices, host_copy.host_mamba_indices
            )

    def _build_page_aligned_retract_indices(
        self, req: Req, valid_tokens: int
    ) -> torch.Tensor:
        req_to_token = self.req_to_token_pool.req_to_token
        if valid_tokens <= 0:
            return torch.empty((0,), dtype=torch.int64, device=req_to_token.device)
        raw_indices = req_to_token[req.req_pool_idx, :valid_tokens]
        page_size = self.token_to_kv_pool_allocator.page_size
        rem = valid_tokens % page_size
        if rem == 0 or page_size <= 1:
            return raw_indices.to(dtype=torch.int64, copy=True)
        full_prefix_len = valid_tokens - rem
        tail_start = (raw_indices[full_prefix_len] // page_size) * page_size
        tail_page = tail_start + torch.arange(
            page_size, dtype=torch.int64, device=raw_indices.device
        )
        return torch.cat([raw_indices[:full_prefix_len].to(dtype=torch.int64), tail_page])

    def _submit_single_retract_d2h(self, rec: _PendingRetractD2H) -> bool:
        req = rec.req
        valid_tokens = max(0, req.seqlen - 1)
        committed = req.effective_kv_committed_len()
        if committed > 0:
            valid_tokens = min(valid_tokens, committed)
        aligned_device_indices = self._build_page_aligned_retract_indices(
            req, valid_tokens
        )
        cc = self.tree_cache.cache_controller
        mamba_idx = getattr(req, "mamba_pool_idx", None)
        ack = cc.submit_retract_d2h(
            aligned_device_indices,
            valid_tokens=valid_tokens,
            mamba_device_index=mamba_idx,
            evict_host_kv=self.tree_cache.evict_host,
        )
        if ack is None:
            return False
        rec.ack = ack
        rec.submitted_at = time.perf_counter()
        wait_ms = (rec.submitted_at - rec.staged_at) * 1000
        logger.info(
            "Async retract D2H submitted rid=%s reason=%s valid_tokens=%d "
            "aligned_tokens=%d mamba=%s wait_ms=%.3f",
            req.rid,
            rec.reason,
            valid_tokens,
            len(aligned_device_indices),
            mamba_idx is not None,
            wait_ms,
        )
        return True

    def stage_async_retract_d2h(
        self,
        reqs: List[Req],
        *,
        wait_for_result: bool,
        reason: str = "kv_pressure",
    ) -> List[Req]:
        """Stage victims for async D2H offload; returns any reqs whose host alloc failed."""
        if not hasattr(self, "pending_retract_d2h"):
            self.pending_retract_d2h = {}
        failed: List[Req] = []
        now = time.perf_counter()
        for req in reqs:
            if req.rid in self.pending_retract_d2h:
                continue
            rec = _PendingRetractD2H(
                req=req,
                staged_at=now,
                waiting_for_result=wait_for_result,
                reason=reason,
            )
            self.pending_retract_d2h[req.rid] = rec
            if not wait_for_result:
                if not self._submit_single_retract_d2h(rec):
                    self.pending_retract_d2h.pop(req.rid, None)
                    failed.append(req)
        return failed

    def submit_staged_retract_d2h(
        self, completed_batch: Optional[ScheduleBatch] = None
    ) -> None:
        """Submit D2H for victims whose final overlap forward result just committed."""
        pending_d2h = getattr(self, "pending_retract_d2h", None)
        if not pending_d2h:
            return
        completed_ids = (
            {id(r) for r in completed_batch.reqs}
            if completed_batch is not None
            else None
        )
        for rid, rec in list(pending_d2h.items()):
            if not rec.waiting_for_result:
                continue
            if completed_ids is not None and id(rec.req) not in completed_ids:
                continue
            rec.waiting_for_result = False
            req = rec.req
            if req.finished() or req.req_pool_idx is None:
                pending_d2h.pop(rid, None)
                continue
            if rec.cancelled:
                release_kv_cache(req, self.tree_cache, is_insert=False)
                pending_d2h.pop(rid, None)
                continue
            if not self._submit_single_retract_d2h(rec):
                # Fallback to synchronous release if pinned host pool is full.
                pending_d2h.pop(rid, None)
                logger.warning(
                    "Async retract D2H host allocation failed; falling back to "
                    "sync offload rid=%s",
                    rid,
                )
                req.reprocess_reason = rec.reason
                release_req(
                    req=req,
                    remaing_req_count=len(self.scheduler.running_batch.reqs),
                    server_args=self.scheduler.server_args,
                    req_to_token_pool=self.req_to_token_pool,
                    token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                    tree_cache=self.tree_cache,
                    hisparse_coordinator=getattr(
                        self.scheduler, "hisparse_coordinator", None
                    ),
                )
                self.retracted_queue.append(req)

    def advance_async_retractions(
        self,
        *,
        d2h_ready_count: Optional[int] = None,
        h2d_ready_count: Optional[int] = None,
    ) -> List[Req]:
        """Advance completed async retraction D2H and H2D operations."""
        pending_d2h = getattr(self, "pending_retract_d2h", None)
        pending_h2d = getattr(self, "pending_retract_h2d", None)
        if d2h_ready_count is None or h2d_ready_count is None:
            pop_fn = getattr(self.tree_cache, "pop_synced_retract_ready_counts", None)
            if pop_fn is not None:
                synced_d2h, synced_h2d = pop_fn()
                if d2h_ready_count is None:
                    d2h_ready_count = synced_d2h
                if h2d_ready_count is None:
                    h2d_ready_count = synced_h2d
            else:
                d2h_ready_count = 0 if d2h_ready_count is None else d2h_ready_count
                h2d_ready_count = 0 if h2d_ready_count is None else h2d_ready_count

        cc = getattr(self.tree_cache, "cache_controller", None)
        if cc is None:
            return []

        if d2h_ready_count > 0 or h2d_ready_count > 0:
            self.clear_synced_free_req_slots()
            self.clear_synced_kv_avail_tokens()

        if d2h_ready_count > 0:
            d2h_by_ack = {
                rec.ack.ack_id: (rid, rec)
                for rid, rec in (pending_d2h or {}).items()
                if rec.ack is not None
            }
            for _ in range(d2h_ready_count):
                if not cc.ack_retract_d2h_queue:
                    break
                ack = cc.ack_retract_d2h_queue.pop(0)
                ack.finish_event.synchronize()
                matched = d2h_by_ack.pop(ack.ack_id, None)
                if matched is None:
                    cc.free_retract_host_copy(
                        ack.host_kv_indices, ack.host_mamba_indices
                    )
                    continue
                rid, rec = matched
                pending_d2h.pop(rid, None)
                req = rec.req
                if rec.cancelled:
                    cc.free_retract_host_copy(
                        ack.host_kv_indices, ack.host_mamba_indices
                    )
                    if req.req_pool_idx is not None:
                        release_kv_cache(req, self.tree_cache, is_insert=False)
                    continue
                avail_before = self.token_to_kv_pool_allocator.available_size()
                req.kv_cache_cpu = _AsyncRetractHostCopy(
                    host_kv_indices=ack.host_kv_indices,
                    host_mamba_indices=ack.host_mamba_indices,
                    valid_tokens=ack.valid_tokens,
                    aligned_tokens=ack.aligned_tokens,
                )
                release_kv_cache(req, self.tree_cache, is_insert=False)
                req.reset_for_retract()
                req.reprocess_reason = rec.reason
                self.retracted_queue.append(req)
                freed_tokens = (
                    self.token_to_kv_pool_allocator.available_size() - avail_before
                )
                wall_ms = (time.perf_counter() - rec.submitted_at) * 1000
                dma_ms = (
                    ack.start_event.elapsed_time(ack.finish_event)
                    if ack.timing_enabled
                    else -1.0
                )
                logger.info(
                    "Async retract D2H completed rid=%s valid_tokens=%d "
                    "aligned_tokens=%d gpu_freed_tokens=%d dma_ms=%.3f wall_ms=%.3f",
                    req.rid,
                    ack.valid_tokens,
                    ack.aligned_tokens,
                    freed_tokens,
                    dma_ms,
                    wall_ms,
                )

        resumed_reqs: List[Req] = []
        if h2d_ready_count > 0:
            h2d_by_ack = {
                rec.ack.ack_id: (rid, rec)
                for rid, rec in (pending_h2d or {}).items()
                if rec.ack is not None
            }
            for _ in range(h2d_ready_count):
                if not cc.ack_retract_h2d_queue:
                    break
                ack = cc.ack_retract_h2d_queue.pop(0)
                ack.finish_event.synchronize()
                matched = h2d_by_ack.pop(ack.ack_id, None)
                if matched is None:
                    cc.free_retract_host_copy(
                        ack.host_kv_indices, ack.host_mamba_indices
                    )
                    continue
                rid, rec = matched
                pending_h2d.pop(rid, None)
                cc.free_retract_host_copy(
                    rec.host_copy.host_kv_indices, rec.host_copy.host_mamba_indices
                )
                req = rec.req
                if rec.cancelled:
                    if req.req_pool_idx is not None:
                        release_kv_cache(req, self.tree_cache, is_insert=False)
                    continue
                req.is_retracted = False
                req.prefix_indices = self.req_to_token_pool.req_to_token[
                    req.req_pool_idx, : req.kv_committed_len
                ]
                req.cache_protected_len = 0
                req.last_node = None
                req.radix_lock_node = None
                req.radix_lock_prefix_len = None
                resumed_reqs.append(req)
                wall_ms = (time.perf_counter() - rec.submitted_at) * 1000
                dma_ms = (
                    ack.start_event.elapsed_time(ack.finish_event)
                    if ack.timing_enabled
                    else -1.0
                )
                logger.info(
                    "Async retract H2D completed rid=%s valid_tokens=%d "
                    "aligned_tokens=%d dma_ms=%.3f wall_ms=%.3f",
                    req.rid,
                    ack.valid_tokens,
                    ack.aligned_tokens,
                    dma_ms,
                    wall_ms,
                )

        return resumed_reqs

    def drain_async_retractions(self) -> List[Req]:
        """Synchronously drain all pending async retraction transfers (management ops)."""
        cc = getattr(self.tree_cache, "cache_controller", None)
        if cc is not None:
            if getattr(cc, "ack_retract_d2h_queue", None):
                cc.write_stream.synchronize()
            if getattr(cc, "ack_retract_h2d_queue", None):
                cc.load_stream.synchronize()
            d2h_n = len(getattr(cc, "ack_retract_d2h_queue", ()))
            h2d_n = len(getattr(cc, "ack_retract_h2d_queue", ()))
            resumed = self.advance_async_retractions(
                d2h_ready_count=d2h_n, h2d_ready_count=h2d_n
            )
        else:
            resumed = []
        # Any staged D2H still waiting on overlap result has no DMA in flight.
        for rid, rec in list(getattr(self, "pending_retract_d2h", {}).items()):
            self.pending_retract_d2h.pop(rid, None)
            if not rec.cancelled and rec.req.req_pool_idx is not None:
                resumed.append(rec.req)
        return resumed

    def resume_retracted_reqs(
        self,
        rids_to_check: Optional[List[str]] = None,
        can_resume: Optional[Callable[[Req], bool]] = None,
    ) -> List[Req]:
        # TODO refactor the scheduling part, reuse with the unified engine logic as much as possible

        # allocate memory
        resumed_reqs = []
        indices_to_remove = set()
        uses_swa_tail_prealloc = self._uses_swa_tail_prealloc()
        if uses_swa_tail_prealloc:
            full_allocatable_tokens, swa_allocatable_tokens = (
                self._swa_aware_allocatable_token_budgets(count_retracted=False)
            )
        else:
            full_allocatable_tokens = self._allocatable_token_budgets(
                count_retracted=False
            )

        ordered_retracted = [
            (i, req)
            for i, req in enumerate(self.retracted_queue)
            if not req.is_context_engineering_compact()
        ] + [
            (i, req)
            for i, req in enumerate(self.retracted_queue)
            if req.is_context_engineering_compact()
        ]
        for i, req in ordered_retracted:
            if rids_to_check is not None and req.rid not in rids_to_check:
                continue
            if can_resume is not None and not can_resume(req):
                continue

            if self.req_to_token_pool.available_size() <= 0:
                break

            full_required, swa_required = self._prealloc_required_tokens(req)
            if full_required > full_allocatable_tokens:
                break
            if uses_swa_tail_prealloc and swa_required > swa_allocatable_tokens:
                break

            if self._pre_alloc(req) is None:
                # Keep the request in the retracted queue for a later retry.
                # _pre_alloc has already reserved a request-pool slot, so
                # release it before abandoning this attempt.
                self.req_to_token_pool.free(req)
                req.kv = None
                req.kv_committed_len = 0
                break

            indices_to_remove.add(i)
            full_allocatable_tokens -= full_required
            if uses_swa_tail_prealloc:
                swa_allocatable_tokens -= swa_required

            host_copy = getattr(req, "kv_cache_cpu", None)
            if isinstance(host_copy, _AsyncRetractHostCopy):
                del req.kv_cache_cpu
                aligned_dst = self._build_page_aligned_retract_indices(
                    req, req.kv_committed_len
                )
                ack = self.tree_cache.cache_controller.submit_retract_h2d(
                    host_copy.host_kv_indices,
                    aligned_dst,
                    valid_tokens=req.kv_committed_len,
                    host_mamba_indices=host_copy.host_mamba_indices,
                    mamba_device_index=getattr(req, "mamba_pool_idx", None),
                )
                if not hasattr(self, "pending_retract_h2d"):
                    self.pending_retract_h2d = {}
                self.pending_retract_h2d[req.rid] = _PendingRetractH2D(
                    req=req,
                    host_copy=host_copy,
                    ack=ack,
                    submitted_at=time.perf_counter(),
                )
                logger.info(
                    "Async retract H2D submitted rid=%s valid_tokens=%d aligned_tokens=%d",
                    req.rid,
                    req.kv_committed_len,
                    len(aligned_dst),
                )
                continue

            resumed_reqs.append(req)
            req.is_retracted = False
            # load from cpu, release the cpu copy
            req.load_kv_cache(self.req_to_token_pool, self.token_to_kv_pool_allocator)
            req.prefix_indices = self.req_to_token_pool.req_to_token[
                req.req_pool_idx, : req.kv_committed_len
            ]
            req.cache_protected_len = 0
            req.last_node = None
            req.radix_lock_node = None
            req.radix_lock_prefix_len = None

        self.retracted_queue = [
            entry
            for i, entry in enumerate(self.retracted_queue)
            if i not in indices_to_remove
        ]

        return resumed_reqs

    def _update_handshake_waiters(
        self,
        rids_to_check: Optional[List[str]] = None,
        pp_good_rids: Optional[List[str]] = None,
        pp_bad_rids: Optional[List[str]] = None,
    ) -> None:
        if not self.queue:
            return

        # Still poll if any receiver was aborted, otherwise it stays stuck.
        if (
            self.pp_size <= 1
            and all(decode_req.waiting_for_input for decode_req in self.queue)
            and not any(
                decode_req.kv_receiver.conclude_state == KVPoll.Failed
                for decode_req in self.queue
            )
        ):
            return

        if self.pp_size > 1:
            polls = poll_and_all_reduce_pp(
                (decode_req.req.rid for decode_req in self.queue),
                KVPoll.WaitingForInput,
                pp_good_rids,
                pp_bad_rids,
            )
        else:
            polls = poll_and_all_reduce(
                [decode_req.kv_receiver for decode_req in self.queue], self.gloo_group
            )

        for decode_req, poll in zip(self.queue, polls):
            if poll is None:
                continue
            if rids_to_check is not None and decode_req.req.rid not in rids_to_check:
                continue

            if poll == KVPoll.Bootstrapping:
                pass
            elif poll == KVPoll.WaitingForInput:
                decode_req.waiting_for_input = True
                decode_req.req.time_stats.set_bootstrap_done_time()
            elif poll == KVPoll.Failed:
                error_message = f"Decode handshake failed for request rank={self.tp_rank} {decode_req.req.rid=} {decode_req.req.bootstrap_room=}"
                is_propagated = False
                try:
                    decode_req.kv_receiver.failure_exception()
                except Exception as e:
                    error_message += f" with exception {e}"
                    is_propagated = getattr(e, "is_from_another_rank", False)
                # Mute error message for propagated exceptions to avoid duplicate logging
                if is_propagated:
                    logger.debug(error_message)
                else:
                    logger.error(error_message)
                prepare_abort(
                    decode_req.req,
                    error_message,
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                if self.scheduler.metrics_reporter.enable_metrics:
                    self.scheduler.metrics_collector.increment_bootstrap_failed_reqs()
            else:
                raise ValueError(f"Unexpected poll case: {poll}")

    def _ensure_prefill_info(
        self, addr_to_reqs: Dict[str, List[DecodeRequest]]
    ) -> Tuple[Dict[str, List[DecodeRequest]], List[DecodeRequest]]:
        """Non-blocking ensure parallel info for each addr.
        Returns (ready_addrs, remaining_reqs)."""
        ready: Dict[str, List[DecodeRequest]] = {}
        remaining: List[DecodeRequest] = []

        now = time.monotonic()
        for bootstrap_addr, reqs in addr_to_reqs.items():
            last_attempt = self._ensure_last_attempt_time.get(bootstrap_addr)
            if last_attempt is not None and (
                now - last_attempt < self._ensure_retry_interval
            ):
                remaining.extend(reqs)
                continue

            self._ensure_last_attempt_time[bootstrap_addr] = now

            if self.kv_manager.try_ensure_parallel_info(bootstrap_addr):
                if bootstrap_addr in self._ensure_retry_count:
                    del self._ensure_retry_count[bootstrap_addr]
                if bootstrap_addr in self._ensure_last_attempt_time:
                    del self._ensure_last_attempt_time[bootstrap_addr]
                ready[bootstrap_addr] = reqs
                continue

            count = self._ensure_retry_count.get(bootstrap_addr, 0) + 1
            self._ensure_retry_count[bootstrap_addr] = count

            if count >= self._max_ensure_retries:
                error_msg = f"Could not fetch prefill parallel info from {bootstrap_addr} after {count} attempts"
                logger.error(error_msg)
                for decode_req in reqs:
                    # kv_receiver may be None from a prior self.queue cleanup
                    if decode_req.kv_receiver is not None:
                        decode_req.kv_receiver.abort()
                del self._ensure_retry_count[bootstrap_addr]
                del self._ensure_last_attempt_time[bootstrap_addr]
            else:
                remaining.extend(reqs)

        return ready, remaining

    def _resolve_pending_reqs(self) -> None:
        """Batch-resolve prefill_dp_ranks for pending requests and initialize receivers."""
        if not self.pending_reqs:
            return

        # Group pending requests by bootstrap_addr
        addr_to_reqs: Dict[str, List[DecodeRequest]] = {}
        for decode_req in self.pending_reqs:
            addr = _bootstrap_addr(decode_req.req)
            addr_to_reqs.setdefault(addr, []).append(decode_req)

        # Pass 1: ensure parallel info for each addr
        ready_addrs, remaining = self._ensure_prefill_info(addr_to_reqs)

        resolved: List[Tuple[DecodeRequest, int]] = []
        for bootstrap_addr, decode_reqs in ready_addrs.items():
            need_query: List[DecodeRequest] = []
            for decode_req in decode_reqs:
                prefill_dp_rank = self._resolve_prefill_dp_rank(decode_req.req)
                if prefill_dp_rank is not None:
                    resolved.append((decode_req, prefill_dp_rank))
                else:
                    need_query.append(decode_req)

            # Pass 2: resolve dp rank for addrs whose info is available
            if need_query:
                rooms = [decode_req.req.bootstrap_room for decode_req in need_query]
                room_to_rank = CommonKVReceiver.query_prefill_dp_ranks(
                    bootstrap_addr, rooms
                )
                for decode_req in need_query:
                    prefill_dp_rank = room_to_rank.get(
                        str(decode_req.req.bootstrap_room)
                    )
                    if prefill_dp_rank is not None:
                        resolved.append((decode_req, int(prefill_dp_rank)))
                    else:
                        remaining.append(decode_req)

        self.pending_reqs = remaining

        for decode_req, prefill_dp_rank in resolved:
            decode_req.kv_receiver.init(prefill_dp_rank)

    def pop_preallocated(
        self,
        rids_to_check: Optional[List[str]] = None,
        pp_good_rids: Optional[List[str]] = None,
        pp_bad_rids: Optional[List[str]] = None,
    ) -> Tuple[List[DecodeRequest], List[DecodeRequest]]:
        """Pop the preallocated requests from the pending queue (FIFO)."""
        is_pp_mode = self.pp_size > 1
        if is_pp_mode and (pp_good_rids is None or pp_bad_rids is None):
            raise ValueError("PP consensus is required when pp_size > 1")
        if is_pp_mode and rids_to_check is not None:
            raise ValueError("rids_to_check cannot be used in PP mode")

        self._resolve_pending_reqs()
        self._update_handshake_waiters(rids_to_check, pp_good_rids, pp_bad_rids)
        if is_pp_mode:
            rids_to_check = set(pp_good_rids) | set(pp_bad_rids)

        failed_reqs = []
        preallocated_reqs = []
        indices_to_remove = set()

        # We need to make sure that the sum of inflight tokens and allocatable tokens is greater than maximum input+output length of each inflight request
        # Otherwise it is possible for one request running decode out of memory, while all other requests are in the transfer queue that cannot be retracted.
        retractable_tokens = sum(
            len(r.origin_input_ids) + len(r.output_ids)
            for r in self.scheduler.running_batch.reqs
        )

        uses_swa_tail_prealloc = self._uses_swa_tail_prealloc()
        swa_allocatable_tokens = 0
        if uses_swa_tail_prealloc:
            retractable_swa_tokens = sum(
                self._swa_retractable_len(r) for r in self.scheduler.running_batch.reqs
            )
            full_allocatable_tokens, swa_allocatable_tokens = (
                self._swa_aware_allocatable_token_budgets(
                    retractable_tokens=retractable_tokens,
                    retractable_swa_tokens=retractable_swa_tokens,
                    count_retracted=True,
                )
            )
        else:
            retractable_swa_tokens = 0
            full_allocatable_tokens = self._allocatable_token_budgets(
                retractable_tokens=retractable_tokens, count_retracted=True
            )
        reserved_restore_tokens = self._hicache_pending_restore_tokens()
        full_allocatable_tokens -= reserved_restore_tokens
        # Sort by priority before any index-based bookkeeping so that both the
        # abort-scan loop and the preallocation loop operate on the same order.
        if self.scheduler.enable_priority_scheduling:
            priority_sign = (
                1 if self.scheduler.schedule_low_priority_values_first else -1
            )
            self.queue.sort(key=lambda r: r.req.priority * priority_sign)

        # First, remove all failed requests from the queue
        for i, decode_req in enumerate(self.queue):
            if rids_to_check is not None and decode_req.req.rid not in rids_to_check:
                continue
            if isinstance(decode_req.req.finished_reason, FINISH_ABORT):
                if not getattr(decode_req.req, "finished_output", False):
                    self.scheduler.output_streamer.stream_output(
                        [decode_req.req],
                        decode_req.req.return_logprob,
                    )
                decode_req.kv_receiver.clear()
                decode_req.kv_receiver = None
                failed_reqs.append(decode_req)
                indices_to_remove.add(i)

        # DecodeRequest is shared between self.queue and self.pending_reqs;
        # drop failed reqs from both
        if failed_reqs:
            failed_ids = {id(r) for r in failed_reqs}
            self.pending_reqs = [
                r for r in self.pending_reqs if id(r) not in failed_ids
            ]

        # HiSparse physical constraint: max requests by device buffer capacity.
        # Each admitted req needs padded_buffer_size from hisparse device pool.
        # waiting_queue reqs already have device buffers (allocated in admit_request_direct),
        # only transfer_queue reqs are pending device buffer allocation.
        hisparse_req_budget = float("inf")
        if self.scheduler.enable_hisparse:
            hisparse_avail = (
                self.token_to_kv_pool_allocator.hisparse_attn_allocator.available_size()
            )
            hisparse_req_budget = max(
                0,
                hisparse_avail // self.scheduler.hisparse_coordinator.padded_buffer_size
                - len(self.transfer_queue.queue),
            )

        # Under pair scheduling, prevent excess main-turn preallocations beyond
        # main_turn_decode_max_batch_size from exhausting req_to_token_pool slots
        # needed by paused or queued compact requests.
        pair_main_prealloc_gating = False
        main_turn_limit = 0
        main_prealloc_cap = 0
        inflight_main = 0
        inflight_compact = 0
        compact_slot_budget = 0
        waiting_compacts = 0
        has_paused_compacts = False
        pair_active_fn = getattr(self.scheduler, "_pair_scheduler_active", None)
        if callable(pair_active_fn) and pair_active_fn() is True:
            configured_main_limit = getattr(
                self.scheduler.server_args,
                "context_engineering_main_turn_decode_max_batch_size",
                None,
            )
            max_running = int(getattr(self.scheduler, "max_running_requests", 0) or 0)
            if configured_main_limit and max_running > configured_main_limit:
                compact_slot_budget = max_running - configured_main_limit
                max_compact_bs = getattr(
                    self.scheduler.server_args,
                    "context_engineering_compact_decode_max_batch_size",
                    None,
                )
                if max_compact_bs:
                    compact_slot_budget = min(compact_slot_budget, max_compact_bs)
                if compact_slot_budget > 0:
                    pair_main_prealloc_gating = True
                    main_turn_limit = int(configured_main_limit)
                    extra_slots = max(
                        0, self.req_to_token_pool.size - max_running
                    )
                    main_prealloc_cap = main_turn_limit + max(4, extra_slots)
                    running_main_pair_keys = set()
                    running_compact_pair_keys = set()
                    has_running_main = False
                    for req in self.scheduler.running_batch.reqs:
                        if is_context_engineering_main(req):
                            inflight_main += 1
                            has_running_main = True
                            pair_key = context_engineering_pair_key(req)
                            if pair_key:
                                running_main_pair_keys.add(pair_key)
                        elif is_context_engineering_compact(req):
                            inflight_compact += 1
                            pair_key = context_engineering_pair_key(req)
                            if pair_key:
                                running_compact_pair_keys.add(pair_key)
                    for dreq in self.transfer_queue.queue:
                        if is_context_engineering_main(dreq.req):
                            inflight_main += 1
                        elif is_context_engineering_compact(dreq.req):
                            inflight_compact += 1
                    for req in self.scheduler.waiting_queue:
                        if is_context_engineering_main(req):
                            inflight_main += 1
                        elif is_context_engineering_compact(req):
                            inflight_compact += 1
                    inflight_compact += len(self.pending_compact_resumes)
                    paused_queue = getattr(self.scheduler, "paused_compact_queue", ())
                    pending_rids = self.pending_compact_resumes
                    unpaired_main_keys = (
                        running_main_pair_keys - running_compact_pair_keys
                    )
                    resumable_pair_keys = set()
                    resumable_paused = 0
                    for req in paused_queue:
                        if getattr(req, "rid", None) in pending_rids:
                            continue
                        has_paused_compacts = True
                        pair_key = context_engineering_pair_key(req)
                        if (
                            pair_key
                            and pair_key in unpaired_main_keys
                            and pair_key not in resumable_pair_keys
                        ):
                            resumable_pair_keys.add(pair_key)
                            resumable_paused += 1
                        elif not has_running_main and allow_compact_drain(req):
                            resumable_paused += 1
                    queued_compacts = sum(
                        1
                        for idx, dreq in enumerate(self.queue)
                        if idx not in indices_to_remove
                        and dreq.waiting_for_input
                        and is_context_engineering_compact(dreq.req)
                    )
                    waiting_compacts = resumable_paused + queued_compacts

        # Then, preallocate the remaining requests if possible
        for i, decode_req in enumerate(self.queue):
            if rids_to_check is not None and decode_req.req.rid not in rids_to_check:
                continue

            if i in indices_to_remove:
                continue

            if not decode_req.waiting_for_input:
                continue

            if self.req_to_token_pool.available_size() <= 0:
                break

            if self.req_to_metadata_buffer_idx_allocator.available_size() <= 0:
                break

            if hisparse_req_budget <= 0:
                break

            if pair_main_prealloc_gating and is_context_engineering_main(
                decode_req.req
            ):
                if inflight_main >= main_turn_limit:
                    compact_headroom = max(0, compact_slot_budget - inflight_compact)
                    reserved_compact_slots = min(compact_headroom, waiting_compacts)
                    if (
                        self.req_to_token_pool.available_size()
                        <= reserved_compact_slots
                    ) or (
                        has_paused_compacts and inflight_main >= main_prealloc_cap
                    ):
                        continue

            # Memory estimation: don't add if the projected memory cannot be met
            # TODO: add new_token ratio
            origin_input_len = self._rebootstrap_prefill_len(decode_req.req)
            prefix_match: Optional[DecodePrefixMatch] = None
            is_cache_resume = getattr(decode_req, "is_cache_resume", False) is True
            use_decode_radix_cache = (
                self.scheduler.server_args.disaggregation_decode_enable_radix_cache
                and (not decode_req.is_rebootstrap or is_cache_resume)
            )
            if use_decode_radix_cache:
                # Match prefix against decode's radix cache.
                match_token_ids = (
                    decode_req.req.origin_input_ids + decode_req.req.output_ids
                    if is_cache_resume
                    else decode_req.req.origin_input_ids
                )
                prefix_match = self._match_prefix_and_lock(
                    decode_req.req, match_token_ids
                )
                prefix_indices = prefix_match.prefix_indices
                # prefix_len: tokens already on device (L1 hit).
                # total_prefix_len: full prefix promised to prefill
                # (L1 + L2 host hit + L3 storage hit), sent as PD
                # protocol's `decode_prefix_len`. The [prefix_len, total)
                # gap is filled by HiCache loadback later.
                prefix_len = prefix_match.l1_prefix_len
                total_prefix_len = prefix_match.decode_prefix_len

                fill_len = self._pre_alloc_fill_len(decode_req.req)
                required_alloc_tokens = self._required_alloc_tokens(
                    fill_len=fill_len, prefix_len=prefix_len
                )
                # Matching may lock previously-evictable radix pages, so refresh
                # the admission budget against the post-lock pool state before we
                # decide whether this request still fits.
                full_allocatable_tokens = self._allocatable_token_budgets(
                    retractable_tokens=retractable_tokens,
                    count_retracted=True,
                    extra_reserved_reqs=len(preallocated_reqs),
                    hicache_reserved_tokens=reserved_restore_tokens,
                )
            else:
                prefix_indices = None
                prefix_len = 0
                total_prefix_len = 0
                required_alloc_tokens = self._pre_alloc_fill_len(decode_req.req)

            required_tokens_for_request = (
                required_alloc_tokens + self.num_reserved_decode_tokens
            )

            if (
                max(
                    required_tokens_for_request,
                    origin_input_len
                    - prefix_len
                    + min(
                        decode_req.req.sampling_params.max_new_tokens,
                        CLIP_MAX_NEW_TOKEN,
                    )
                    - retractable_tokens,
                )
                > full_allocatable_tokens
            ):
                if prefix_len > 0:
                    self._release_prefix_lock(decode_req.req)
                break
            if required_tokens_for_request > full_allocatable_tokens:
                if prefix_len > 0:
                    self._release_prefix_lock(decode_req.req)
                break

            if uses_swa_tail_prealloc:
                _, swa_required = self._prealloc_required_tokens(decode_req.req)
                _, swa_len = self._prealloc_kv_lens(decode_req.req)
                max_new_tokens = min(
                    decode_req.req.sampling_params.max_new_tokens,
                    CLIP_MAX_NEW_TOKEN,
                )
                if (
                    max(
                        swa_required,
                        swa_len + max_new_tokens - retractable_swa_tokens,
                    )
                    > swa_allocatable_tokens
                ):
                    if prefix_len > 0:
                        self._release_prefix_lock(decode_req.req)
                    break

            if total_prefix_len != 0 and hasattr(
                self.token_to_kv_pool_allocator, "c4_attn_allocator"
            ):
                if prefix_len > 0:
                    self._release_prefix_lock(decode_req.req)
                raise RuntimeError(
                    "DSV4 NPU PD disaggregation does not support decode-side "
                    "prefix cache yet; disable disaggregation decode radix/HiCache "
                    "for PD + chunked prefill."
                )

            # Resolve storage prefetch before allocation. A rejected prefetch
            # can remove the L3 portion of the prefix, which must be reflected
            # in allocation and PD metadata below.
            if self.scheduler.enable_decode_hicache:
                self._start_hicache_prefetch(decode_req.req, prefix_match)
                if prefix_match is not None:
                    total_prefix_len = prefix_match.decode_prefix_len

            dst_kv_indices = self._pre_alloc(
                decode_req.req,
                prefix_indices,
                prefix_len,
                total_prefix_len,
            )
            if dst_kv_indices is None:
                # Admission estimates can become stale after prefix locking or
                # concurrent allocator activity.  Keep the request queued and
                # roll back the request slot/lock so a later pass can retry.
                self.req_to_token_pool.free(decode_req.req)
                decode_req.req.kv = None
                decode_req.req.kv_committed_len = 0
                if prefix_match is not None and prefix_match.prefetch_registered:
                    self.tree_cache.release_aborted_request(decode_req.req.rid)
                    prefix_match.prefetch_registered = False
                if prefix_len > 0:
                    self._release_prefix_lock(decode_req.req)
                break
            decode_req.prefix_match = prefix_match
            hisparse_req_budget -= 1
            # Recompute from actual pool state for the next queue entry.
            # This accounts for page rounding and newly locked evictable cache.
            if prefix_match is not None:
                reserved_restore_tokens += prefix_match.restore_token_count
            full_allocatable_tokens = self._allocatable_token_budgets(
                retractable_tokens=retractable_tokens,
                count_retracted=True,
                extra_reserved_reqs=len(preallocated_reqs) + 1,
                hicache_reserved_tokens=reserved_restore_tokens,
            )
            if uses_swa_tail_prealloc:
                # SWA budget uses simple decrement (no radix cache eviction in
                # the SWA pool, so page-rounding drift is negligible).
                swa_allocatable_tokens -= swa_required
            decode_req.req.cache_protected_len = total_prefix_len

            page_size = self.token_to_kv_pool_allocator.page_size
            kv_transfer_page_size = page_size
            if self.scheduler.enable_hisparse:
                # Direct-to-host sends host/C4 rows; keep allocator.page_size
                # logical and use the compressed page size only for these indices.
                kv_transfer_page_size = getattr(
                    self.token_to_kv_pool_allocator,
                    "hisparse_page_size",
                    page_size,
                )
                kv_indices = dst_kv_indices[: origin_input_len - prefix_len]
            else:
                # Only send delta indices (beyond prefix) to prefill.
                kv_indices = self.req_to_token_pool.req_to_token[
                    decode_req.req.req_pool_idx
                ][total_prefix_len:origin_input_len]

            seq_len = origin_input_len

            def _mamba_payload():
                return [
                    self.req_to_token_pool.req_index_to_mamba_index_mapping[
                        decode_req.req.req_pool_idx
                    ]
                    .cpu()
                    .numpy()
                ]

            def _swa_payload():
                window_size = self.scheduler.sliding_window_size
                window_start = max(0, seq_len - window_size)
                window_start = page_align_floor(window_start, page_size)
                window_kv_indices_full = self.req_to_token_pool.req_to_token[
                    decode_req.req.req_pool_idx, window_start:seq_len
                ]
                window_kv_indices_swa = (
                    self.token_to_kv_pool_allocator.translate_loc_from_full_to_swa(
                        window_kv_indices_full
                    )
                )
                return kv_to_page_indices(window_kv_indices_swa, page_size)

            def _dsa_payload():
                kv_indices_full = self.req_to_token_pool.req_to_token[
                    decode_req.req.req_pool_idx, :seq_len
                ]
                # Indexer lives on device pool; always use device page_size
                device_page_size = self.token_to_kv_pool.page_size
                return kv_to_page_indices(kv_indices_full, device_page_size)

            def _swa_ring_payload():
                # Mirror of prefill _swa_ring_payload using this side's req_pool_idx.
                # Same window positions and order -> positional match with prefill.
                ring_stride = self.token_to_kv_pool.unified_swa_ring_size
                window_size = self.token_to_kv_pool.unified_swa_window
                window_start = max(0, seq_len - window_size)
                positions = np.arange(window_start, seq_len, dtype=np.int64)
                state_slot = int(decode_req.req.req_pool_idx)
                ring_rows = state_slot * ring_stride + (positions % ring_stride)
                return ring_rows.astype(np.int32)

            def _c128_state_payload():
                online = is_dsv4_c128_online_enabled()
                ring_size = 1 if online else self.token_to_kv_pool.get_ring_size(128)
                return get_dsv4_c128_state_indices(
                    int(decode_req.req.req_pool_idx),
                    seq_len,
                    online=online,
                    ring_size=ring_size,
                )

            state_types = self.kv_manager.kv_args.state_types
            if StateType.C128_STATE in state_types:
                clear_c128_state = getattr(
                    self.token_to_kv_pool, "clear_c128_req_state", None
                )
                if clear_c128_state is not None:
                    clear_c128_state(int(decode_req.req.req_pool_idx))
            # MINIMAX_INDEX_K reuses _dsa_payload: index rows live at the same loc
            # as main KV on the same page_size.
            payloads = {
                StateType.MAMBA: _mamba_payload,
                StateType.SWA: _swa_payload,
                StateType.DSA: _dsa_payload,
                StateType.MINIMAX_INDEX_K: _dsa_payload,
                StateType.SWA_RING: _swa_ring_payload,
                StateType.C128_STATE: _c128_state_payload,
            }
            if hasattr(self.req_to_token_pool, "req_to_token_c4"):
                # DSV4 on NPU: per-pool dst page indices, produced by the same
                # shared builder prefill uses so src/dst line up positionally.
                if total_prefix_len != 0:
                    raise RuntimeError(
                        "DSV4 NPU PD disaggregation does not support decode-side "
                        "prefix cache yet; disable disaggregation decode radix/HiCache "
                        "for PD + chunked prefill."
                    )
            if _is_npu and isinstance(self.token_to_kv_pool, DeepSeekV4TokenToKVPool):
                from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
                    dsv4_state_payloads,
                )

                payloads.update(
                    dsv4_state_payloads(
                        self.req_to_token_pool,
                        decode_req.req.req_pool_idx,
                        seq_len,
                        self.token_to_kv_pool_allocator.page_size,
                        self.scheduler.sliding_window_size,
                        prefix_len=total_prefix_len,
                    )
                )
            state_indices: Optional[List] = [
                payloads[st]() if st in payloads else None for st in state_types
            ]

            decode_req.metadata_buffer_index = (
                self.req_to_metadata_buffer_idx_allocator.alloc()
            )
            assert decode_req.metadata_buffer_index is not None
            # int32 for ZMQ serialization -- from_zmq reads np.int32.
            page_indices = kv_to_page_indices(kv_indices, kv_transfer_page_size).astype(
                np.int32
            )
            device_page_indices = None
            if (
                self.scheduler.enable_hisparse
                and isinstance(self.token_to_kv_pool, DeepSeekV4TokenToKVPool)
                and not _is_fake_transfer(decode_req.req, self.scheduler.server_args)
            ):
                # alloc_logical_only() already allocated the shared logical pages
                # used by C4 indexer and C128 KV. These device buffers do not use
                # the C4 sparse physical-slot mapping; carry their logical page IDs
                # alongside the independently allocated C4 host page IDs.
                full_kv_indices = self.req_to_token_pool.req_to_token[
                    decode_req.req.req_pool_idx,
                    prefix_len:origin_input_len,
                ]
                device_page_indices = kv_to_page_indices(
                    full_kv_indices,
                    page_size,
                ).astype(np.int32)
                if self.transfer_backend != TransferBackend.MOONCAKE:
                    raise NotImplementedError(
                        "DSV4 HiSparse direct PD transfer currently requires "
                        "the Mooncake backend"
                    )
            metadata_kwargs = {"decode_prefix_len": total_prefix_len}
            if device_page_indices is not None:
                metadata_kwargs["device_kv_indices"] = device_page_indices
            if (
                self.transfer_queue.enable_staging
                and hasattr(decode_req.kv_receiver, "require_staging")
                and decode_req.kv_receiver.require_staging
            ):
                # Register before send_metadata, which triggers the STAGING_REQ
                # prefetch (dropped for an unregistered room); tiny race, correct order.
                self.transfer_queue.staging_handler.register_decode_req(
                    decode_req.req.bootstrap_room, decode_req
                )
            decode_req.kv_receiver.send_metadata(
                page_indices,
                decode_req.metadata_buffer_index,
                state_indices,
                **metadata_kwargs,
            )
            if decode_req.is_rebootstrap:
                if decode_req.is_cache_resume:
                    logger.warning(
                        "Compact cache resume submitted prefill recompute "
                        "rid=%s committed_len=%d",
                        decode_req.req.rid,
                        decode_req.req.context_engineering_pause_committed_len,
                    )
                self.kv_manager.submit_prefill_recompute(
                    decode_req.kv_receiver,
                    decode_req.req.build_rebootstrap_payload(),
                )
            preallocated_reqs.append(decode_req)
            indices_to_remove.add(i)
            decode_req.req.time_stats.set_decode_transfer_queue_entry_time()
            if pair_main_prealloc_gating:
                if is_context_engineering_main(decode_req.req):
                    inflight_main += 1
                elif is_context_engineering_compact(decode_req.req):
                    inflight_compact += 1
                    if waiting_compacts > 0:
                        waiting_compacts -= 1

        self.queue = [
            entry for i, entry in enumerate(self.queue) if i not in indices_to_remove
        ]

        return preallocated_reqs, failed_reqs

    @property
    def num_tokens_pre_allocated(self):
        return sum(
            decode_req.req.extend_range.end for decode_req in self.transfer_queue.queue
        )

    def _need_space_for_single_req(
        self, retractable_tokens: Optional[int] = None
    ) -> int:
        need_space_for_single_req = (
            max(
                [
                    min(x.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKEN)
                    + len(x.origin_input_ids)
                    - retractable_tokens
                    for x in self.scheduler.running_batch.reqs
                ]
            )
            if retractable_tokens is not None
            and len(self.scheduler.running_batch.reqs) > 0
            else 0
        )
        return need_space_for_single_req

    def _active_req_count(self, extra_reserved_reqs: int = 0) -> int:
        return (
            len(self.scheduler.running_batch.reqs)
            + len(self.transfer_queue.queue)
            + len(self.pending_compact_resumes)
            + len(getattr(self, "pending_retract_d2h", ()))
            + len(getattr(self, "pending_retract_h2d", ()))
            + len(self.scheduler.waiting_queue)
            + extra_reserved_reqs
        )

    def _active_reserved_tokens(
        self, n_active: Optional[int] = None, extra_reserved_reqs: int = 0
    ) -> int:
        if n_active is None:
            n_active = self._active_req_count(extra_reserved_reqs)
        return self.num_reserved_decode_tokens * n_active

    def _swa_aware_allocatable_token_budgets(
        self,
        retractable_tokens: Optional[int] = None,
        retractable_swa_tokens: Optional[int] = None,
        count_retracted: bool = True,
    ) -> Tuple[int, int]:
        n_active = self._active_req_count()
        reserved_tokens = self._active_reserved_tokens(n_active)

        full_allocatable_tokens = self._allocatable_token_budgets(
            retractable_tokens=retractable_tokens,
            count_retracted=count_retracted,
            reserved_tokens=reserved_tokens,
        )

        return full_allocatable_tokens, self._swa_tail_allocatable_token_budget(
            retractable_tokens=retractable_tokens,
            retractable_swa_tokens=retractable_swa_tokens,
            count_retracted=count_retracted,
            n_active=n_active,
            reserved_tokens=reserved_tokens,
        )

    def _allocatable_token_budgets(
        self,
        retractable_tokens: Optional[int] = None,
        count_retracted: bool = True,
        extra_reserved_reqs: int = 0,
        reserved_tokens: Optional[int] = None,
        hicache_reserved_tokens: int = 0,
    ) -> int:
        need_space_for_single_req = self._need_space_for_single_req(retractable_tokens)
        if reserved_tokens is None:
            reserved_tokens = self._active_reserved_tokens(
                extra_reserved_reqs=extra_reserved_reqs
            )

        if self.scheduler.enable_hisparse:
            logical_allocator = self.token_to_kv_pool_allocator.logical_attn_allocator
            if self._uses_swa_tail_prealloc() and hasattr(
                logical_allocator, "full_available_size"
            ):
                available_size = logical_allocator.full_available_size()
            else:
                # HiSparse pre-alloc only allocates logical indices, so the
                # logical pool is the binding constraint for admission control.
                available_size = logical_allocator.available_size()
        elif self._uses_swa_tail_prealloc():
            available_size = self.token_to_kv_pool_allocator.full_available_size()
            if self.scheduler.server_args.disaggregation_decode_enable_radix_cache:
                available_size += self.tree_cache.evictable_size()
        else:
            available_size = self.token_to_kv_pool_allocator.available_size()
            # Include evictable decode-radix cache entries in the budget -- they
            # can be freed on demand before allocation.
            if self.scheduler.server_args.disaggregation_decode_enable_radix_cache:
                available_size += self.tree_cache.evictable_size()
        allocatable_tokens = available_size - max(
            reserved_tokens, need_space_for_single_req
        )

        # Note: if the last prebuilt extend just finishes, and we enter `pop_preallocated` immediately in the next iteration
        #       the extend batch is not in any queue, so we need to explicitly add the tokens slots here
        if (
            self.scheduler.last_batch
            and self.scheduler.last_batch.forward_mode.is_prebuilt()
        ):
            allocatable_tokens -= self.num_reserved_decode_tokens * len(
                self.scheduler.last_batch.reqs
            )

        if count_retracted:
            pair_can_resume = (
                self.scheduler._can_resume_context_engineering_retracted_req
                if getattr(self.scheduler, "_pair_scheduler_active", lambda: False)()
                else None
            )
            for req in self.retracted_queue:
                if pair_can_resume is not None and not pair_can_resume(req):
                    continue
                full_required, _ = self._prealloc_required_tokens(req)
                allocatable_tokens -= full_required

        allocatable_tokens -= hicache_reserved_tokens
        return allocatable_tokens

    def _swa_tail_allocatable_token_budget(
        self,
        retractable_tokens: Optional[int] = None,
        retractable_swa_tokens: Optional[int] = None,
        count_retracted: bool = True,
        n_active: Optional[int] = None,
        reserved_tokens: Optional[int] = None,
    ) -> int:
        need_swa_space_for_single_req = self._need_space_for_single_req(
            retractable_tokens
        )
        if (
            retractable_swa_tokens is not None
            and len(self.scheduler.running_batch.reqs) > 0
        ):
            need_swa_space_for_single_req = max(
                self._swa_tail_len(len(x.origin_input_ids))
                + min(x.sampling_params.max_new_tokens, CLIP_MAX_NEW_TOKEN)
                - retractable_swa_tokens
                for x in self.scheduler.running_batch.reqs
            )

        if n_active is None:
            n_active = self._active_req_count()
        if reserved_tokens is None:
            reserved_tokens = self._active_reserved_tokens(n_active)

        # SWA growth is bounded by the sliding window: once a req's SWA
        # footprint reaches `sliding_window_size`, further decode tokens
        # evict old ones and net growth is zero. The linear reservation
        # `num_reserved_decode_tokens * n_active` (correct for the full
        # pool) over-reserves SWA in steady state. Cap by the actual
        # remaining headroom up to per-req window cap.
        window_size = self.scheduler.sliding_window_size or 0
        swa_total = self.token_to_kv_pool_allocator.size_swa
        swa_used = swa_total - self.token_to_kv_pool_allocator.swa_available_size()
        swa_growth_potential = max(0, n_active * window_size - swa_used)
        swa_reserved_tokens = min(reserved_tokens, swa_growth_potential)
        swa_allocatable_tokens = (
            self.token_to_kv_pool_allocator.swa_available_size()
            - max(swa_reserved_tokens, need_swa_space_for_single_req)
        )

        # Note: if the last prebuilt extend just finishes, and we enter `pop_preallocated` immediately in the next iteration
        #       the extend batch is not in any queue, so we need to explicitly add the tokens slots here
        if (
            self.scheduler.last_batch
            and self.scheduler.last_batch.forward_mode.is_prebuilt()
        ):
            prebuilt_reserved_tokens = self.num_reserved_decode_tokens * len(
                self.scheduler.last_batch.reqs
            )
            prebuilt_n = len(self.scheduler.last_batch.reqs)
            prebuilt_swa_growth = max(0, prebuilt_n * window_size - swa_used)
            swa_allocatable_tokens -= min(prebuilt_reserved_tokens, prebuilt_swa_growth)

        if count_retracted:
            for req in self.retracted_queue:
                _, swa_required = self._prealloc_required_tokens(req)
                swa_allocatable_tokens -= swa_required

        return swa_allocatable_tokens

    def _required_alloc_tokens(self, *, fill_len: int, prefix_len: int) -> int:
        page_size = self.token_to_kv_pool_allocator.page_size
        if page_size == 1:
            return fill_len - prefix_len

        num_new_pages = get_num_new_pages(
            seq_lens=torch.tensor([fill_len], dtype=torch.int64),
            prefix_lens=torch.tensor([prefix_len], dtype=torch.int64),
            page_size=page_size,
        )
        return num_new_pages * page_size

    def _evict_for_mamba_request(self: Scheduler, req: Req) -> None:
        """Evict radix-cached Mamba states before allocating a decode request.

        ``HybridReqToTokenPool.alloc`` allocates the main state and the
        extra-buffer slots together.  Decode preallocation must therefore
        reclaim the complete request footprint before entering that method.
        """
        if not isinstance(self.req_to_token_pool, HybridReqToTokenPool):
            return

        mamba_allocator = self.req_to_token_pool.mamba_allocator
        required_slots = 1  # running request main state
        if self.req_to_token_pool.enable_mamba_extra_buffer:
            required_slots += (
                1
                if self.req_to_token_pool.enable_mamba_extra_buffer_lazy
                else self.req_to_token_pool.mamba_ping_pong_track_buffer_size
            )

        available_slots = mamba_allocator.available_size()
        shortfall = required_slots - available_slots
        if shortfall <= 0:
            return

        if self.tree_cache is None or not self.tree_cache.supports_mamba():
            logger.warning(
                "Decode Mamba preallocation is short by %d slot(s), but "
                "the tree cache cannot evict Mamba states: req=%s "
                "required=%d available=%d",
                shortfall,
                getattr(req, "rid", None),
                required_slots,
                available_slots,
            )
            return

        evict_result = self.tree_cache.evict(
            EvictParams(num_tokens=0, mamba_num=shortfall)
        )
        available_after = mamba_allocator.available_size()
        if available_after < required_slots:
            logger.warning(
                "Decode Mamba eviction was insufficient: req=%s "
                "required=%d available_before=%d requested_evict=%d "
                "evicted=%d available_after=%d mamba_evictable=%d",
                getattr(req, "rid", None),
                required_slots,
                available_slots,
                shortfall,
                evict_result.mamba_num_evicted,
                available_after,
                self.tree_cache.mamba_evictable_size(),
            )

    def _pre_alloc(
        self,
        req: Req,
        prefix_indices: Optional[torch.Tensor] = None,
        prefix_len: Optional[int] = None,
        total_prefix_len: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Pre-allocate the memory for req_to_token and token_kv_pool.

        ``prefix_len`` is the L1 device-resident prefix length (already
        backed by ``prefix_indices``). ``total_prefix_len`` is the full
        prefix committed to prefill as ``decode_prefix_len`` (L1 + L2 + L3);
        the ``[prefix_len, total_prefix_len)`` gap is filled later by HiCache
        loadback.
        """
        if prefix_len is None:
            prefix_len = 0
        if total_prefix_len is None:
            total_prefix_len = prefix_len

        self._evict_for_mamba_request(req)
        req_pool_indices = self.req_to_token_pool.alloc([req])

        assert (
            req_pool_indices is not None
        ), "req_pool_indices is full! There is a bug in memory estimation."

        fill_len = self._pre_alloc_fill_len(req)
        req.kv_committed_len = fill_len

        if prefix_len > 0:
            self.req_to_token_pool.write(
                (req.req_pool_idx, slice(0, prefix_len)), prefix_indices
            )

        # TODO(retraction): when retraction is implemented with radix cache
        # awareness, a retracted request should re-match the tree here
        # instead of re-allocating from scratch. See resume_retracted_reqs.
        delta_len = fill_len - total_prefix_len
        required_alloc_tokens = self._required_alloc_tokens(
            fill_len=fill_len, prefix_len=prefix_len
        )

        # Evict cached entries if the pool doesn't have enough free pages.
        if (
            self.scheduler.server_args.disaggregation_decode_enable_radix_cache
            and self.token_to_kv_pool_allocator.available_size() < required_alloc_tokens
        ):
            num_to_evict = (
                required_alloc_tokens - self.token_to_kv_pool_allocator.available_size()
            )
            result = self.tree_cache.evict(EvictParams(num_tokens=num_to_evict))
            if self.token_to_kv_pool_allocator.available_size() < required_alloc_tokens:
                logger.warning(
                    f"Eviction insufficient: needed {required_alloc_tokens} tokens, "
                    f"available {self.token_to_kv_pool_allocator.available_size()} "
                    f"after evicting {result.num_tokens_evicted}/{num_to_evict} tokens. "
                    f"evictable_size={self.tree_cache.evictable_size()}, "
                    f"protected_size={self.tree_cache.protected_size()}, "
                    f"fill_len={fill_len}, prefix_len={prefix_len}, "
                    f"total_prefix_len={total_prefix_len}, delta_len={delta_len}, "
                    f"page_size={self.token_to_kv_pool_allocator.page_size}, "
                    f"req={req.rid}"
                )

        allocator = self.token_to_kv_pool_allocator
        if self.scheduler.enable_hisparse:
            # HiSparse is incompatible with decode-side L1 radix cache. Keep
            # this path on the upstream full-allocation semantics.
            assert prefix_len == 0

            # Direct-to-host path: only allocate logical indices (no hisparse
            # device indices) and allocate host indices for RDMA destination.
            coordinator = self.scheduler.hisparse_coordinator
            kv_loc = alloc_for_decode_prealloc_hisparse(
                allocator,
                req=req,
                fill_len=fill_len,
                uses_swa_tail=self._uses_swa_tail_prealloc(),
                swa_tail_len=self._swa_tail_len(fill_len),
            )
            # Allocate host indices for the RDMA transfer target.
            host_indices = coordinator.mem_pool_host.alloc_paged_token_slots(
                coordinator.req_to_host_pool,
                coordinator.req_to_host_pool_allocated_len,
                req.req_pool_idx,
                0,
                coordinator.host_token_len(fill_len),
            )
        else:
            uses_swa_tail = self._uses_swa_tail_prealloc() and prefix_len == 0
            swa_tail_len = self._swa_tail_len(fill_len)
            kv_loc = alloc_for_decode_prealloc(
                allocator,
                req=req,
                fill_len=fill_len,
                delta_len=delta_len,
                prefix_len=prefix_len,
                total_prefix_len=total_prefix_len,
                prefix_indices=prefix_indices,
                uses_swa_tail=uses_swa_tail,
                swa_tail_len=swa_tail_len,
                req_to_token_pool=self.req_to_token_pool,
            )
        if kv_loc is None:
            logger.warning(
                "Decode KV allocation deferred: "
                "available=%s evictable=%s protected=%s required_alloc=%s "
                "delta=%s fill=%s prefix=%s total_prefix=%s page_size=%s req=%s",
                self.token_to_kv_pool_allocator.available_size(),
                self.tree_cache.evictable_size(),
                self.tree_cache.protected_size(),
                required_alloc_tokens,
                delta_len,
                fill_len,
                prefix_len,
                total_prefix_len,
                self.token_to_kv_pool_allocator.page_size,
                req.rid,
            )
            return None

        self.req_to_token_pool.write(
            (
                req.req_pool_idx,
                slice(total_prefix_len, total_prefix_len + len(kv_loc)),
            ),
            kv_loc,
        )

        # Truncate fill_len to kv_committed_len so cache_unfinished_req only
        # inserts committed KV into the radix tree. The last output token
        # hasn't had KV committed yet (output_ids is 1 ahead).
        req.full_untruncated_fill_ids = req.origin_input_ids + req.output_ids
        # Set prefix_indices so downstream consumers (init_next_round_input,
        # prepare_for_extend) see the correct prefix length. In the agg path
        # this is done inside init_next_round_input, but decode-disagg needs
        # allocation info before batch assembly so we set it here.
        req.prefix_indices = (
            prefix_indices if prefix_len > 0 else torch.empty((0,), dtype=torch.int64)
        )
        req.set_extend_range(total_prefix_len, req.kv_committed_len)

        # Return the transfer destination indices:
        if self.scheduler.enable_hisparse:
            return host_indices
        return kv_loc


def alloc_for_decode_prealloc_hisparse(
    allocator: BaseTokenToKVPoolAllocator,
    *,
    req: Req,
    fill_len: int,
    uses_swa_tail: bool,
    swa_tail_len: int,
) -> torch.Tensor:
    if req.kv is None:
        req.kv = ReqKvInfo(kv_allocated_len=fill_len, swa_evicted_seqlen=0)
    else:
        req.kv.kv_allocated_len = fill_len
    device = allocator.device
    prefix_lens = torch.tensor([0], dtype=torch.int64, device=device)
    prefix_lens_cpu = torch.tensor([0], dtype=torch.int64)
    seq_lens = torch.tensor([fill_len], dtype=torch.int64, device=device)
    seq_lens_cpu = torch.tensor([fill_len], dtype=torch.int64)
    last_loc = torch.tensor([-1], dtype=torch.int64, device=device)
    if uses_swa_tail:
        kv_loc = allocator.alloc_extend_swa_tail(
            prefix_lens=prefix_lens,
            prefix_lens_cpu=prefix_lens_cpu,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            last_loc=last_loc,
            extend_num_tokens=fill_len,
            swa_tail_len=swa_tail_len,
        )
        req.kv.swa_evicted_seqlen = fill_len - swa_tail_len
    else:
        kv_loc = allocator.alloc_logical_only(
            prefix_lens=prefix_lens,
            prefix_lens_cpu=prefix_lens_cpu,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            last_loc=last_loc,
            extend_num_tokens=fill_len,
        )
    return kv_loc


def alloc_for_decode_prealloc(
    allocator: BaseTokenToKVPoolAllocator,
    *,
    req: Req,
    fill_len: int,
    delta_len: int,
    prefix_len: int,
    total_prefix_len: int,
    prefix_indices: Optional[torch.Tensor],
    uses_swa_tail: bool,
    swa_tail_len: int,
    req_to_token_pool: Optional[ReqToTokenPool] = None,
) -> torch.Tensor:
    if req.kv is None:
        req.kv = ReqKvInfo(kv_allocated_len=fill_len, swa_evicted_seqlen=0)
    else:
        req.kv.kv_allocated_len = fill_len
    if allocator.page_size == 1:
        kv_loc = allocator.alloc(delta_len)
    else:
        device = allocator.device
        last_loc = (
            prefix_indices[-1:].to(dtype=torch.int64, device=device)
            if prefix_len > 0
            else torch.tensor([-1], dtype=torch.int64, device=device)
        )
        extra_kwargs = {}
        dsv4_unwrap_prealloc = None
        if hasattr(allocator, "c4_attn_allocator"):
            assert req_to_token_pool is not None
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
                dsv4_prealloc_kwargs,
                dsv4_unwrap_prealloc,
            )

            extra_kwargs = dsv4_prealloc_kwargs(
                allocator,
                req,
                fill_len,
                req_to_token_pool,
                device=device,
            )
        if uses_swa_tail:
            # Tail-only SWA allocation: only valid when prefix_len == 0.
            # When prefix_len > 0 (radix cache hit), we fall back to
            # alloc_extend which allocates SWA at full page count; the
            # SWA budget in that case may slightly under-estimate.
            kv_loc = allocator.alloc_extend_swa_tail(
                prefix_lens=torch.tensor([0], dtype=torch.int64, device=device),
                prefix_lens_cpu=torch.tensor([0], dtype=torch.int64),
                seq_lens=torch.tensor([fill_len], dtype=torch.int64, device=device),
                seq_lens_cpu=torch.tensor([fill_len], dtype=torch.int64),
                last_loc=last_loc,
                extend_num_tokens=fill_len,
                swa_tail_len=swa_tail_len,
                **extra_kwargs,
            )
            req.kv.swa_evicted_seqlen = fill_len - swa_tail_len
        else:
            kv_loc = allocator.alloc_extend(
                prefix_lens=torch.tensor(
                    [total_prefix_len], dtype=torch.int64, device=device
                ),
                prefix_lens_cpu=torch.tensor([total_prefix_len], dtype=torch.int64),
                seq_lens=torch.tensor([fill_len], dtype=torch.int64, device=device),
                seq_lens_cpu=torch.tensor([fill_len], dtype=torch.int64),
                last_loc=last_loc,
                extend_num_tokens=delta_len,
                **extra_kwargs,
            )
        if dsv4_unwrap_prealloc is not None:
            kv_loc = dsv4_unwrap_prealloc(
                kv_loc, req_to_token_pool, req, total_prefix_len, fill_len
            )
    return kv_loc


class DecodeTransferQueue(DecodeHiCacheTransferMixin):
    """
    Store the requests that is polling kv
    """

    def __init__(
        self,
        gloo_group: ProcessGroup,
        req_to_metadata_buffer_idx_allocator: ReqToMetadataIdxAllocator,
        tp_rank: int,
        metadata_buffers: MetadataBuffers,
        scheduler: Scheduler,
        tree_cache: BasePrefixCache,
    ):
        self.queue: List[DecodeRequest] = []
        self.gloo_group = gloo_group
        self.req_to_metadata_buffer_idx_allocator = req_to_metadata_buffer_idx_allocator
        self.tp_rank = tp_rank
        self.metadata_buffers = metadata_buffers
        self.scheduler = scheduler
        self.tree_cache = tree_cache
        self.spec_algorithm = scheduler.spec_algorithm
        self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()
        self.staging_handler = None

    def add(self, decode_req: DecodeRequest) -> None:
        self.queue.append(decode_req)

    def extend(self, decode_reqs: List[DecodeRequest]) -> None:
        self.queue.extend(decode_reqs)

    def _commit_transfer_to_req(self, decode_req: DecodeRequest):
        idx = decode_req.metadata_buffer_index
        (
            output_id,
            cached_tokens,
            output_token_logprobs_val,
            output_token_logprobs_idx,
            output_top_logprobs_val,
            output_top_logprobs_idx,
            output_token_sampling_mask_len,
            output_token_sampling_mask_idx,
            output_token_sampling_logprobs,
            output_topk_p,
            output_topk_index,
            output_hidden_states,
            output_dsa_topk_indices,
            output_bootstrap_room,
        ) = self.metadata_buffers.get_buf(idx)

        # Validate bootstrap_room to detect context corruption
        actual_room = output_bootstrap_room[0].item()
        expected_room = (
            decode_req.req.bootstrap_room
            if decode_req.req.bootstrap_room is not None
            else 0
        )

        if _is_fake_transfer(decode_req.req, self.scheduler.server_args):
            pass
        elif actual_room == 0:
            # Should never happen: _poll_with_metadata_gate already confirmed
            # readiness on all TP ranks. Abort deterministically to avoid
            # cross-rank queue divergence.
            logger.error(
                f"Metadata unexpectedly not ready after readiness gate: "
                f"request {decode_req.req.rid}, bootstrap_room={expected_room}, "
                f"metadata_buffer_index={idx}"
            )
            prepare_abort(
                decode_req.req,
                "Metadata unexpectedly not ready after readiness gate "
                "(bootstrap_room=0)",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            decode_req.kv_receiver.clear()
            decode_req.kv_receiver = None
            return
        elif actual_room != expected_room:
            # Real corruption detected (mismatch)
            # Abort the request and remove from the queue
            error_msg = (
                f"Context corruption detected: Request {decode_req.req.rid} "
                f"(bootstrap_room={expected_room}) received metadata from "
                f"bootstrap_room={actual_room}. "
                f"Metadata buffer index: {idx}. "
                f"This indicates metadata buffer index collision."
            )
            logger.error(error_msg)
            prepare_abort(
                decode_req.req,
                "Metadata corruption detected - bootstrap_room mismatch",
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            )
            decode_req.kv_receiver.clear()
            decode_req.kv_receiver = None
            return

        self._commit_hicache_local_restore_to_req(decode_req)

        # Case 3: Success - commit the transfer
        # PD true-retraction rebootstrap: the prefill recomputed the prefix KV
        # under the current weights and sampled a fresh handoff token, but when
        # there is a remembered boundary token we are *replaying* an
        # already-emitted token. Override the handoff with it, and skip
        # re-committing a logprob for it -- it keeps its original behavior
        # logprob from before the retract (we never re-score generated tokens
        # under the new policy). A rebootstrap with no boundary token (retracted
        # before emitting any output) falls through to the normal path so its
        # first token and logprob are committed as usual.
        replayed_boundary = (
            decode_req.is_rebootstrap
            and decode_req.req.pd_rebootstrap_forced_output_id is not None
        )
        if replayed_boundary:
            committed_output_id = decode_req.req.pd_rebootstrap_forced_output_id
            decode_req.req.pd_rebootstrap_forced_output_id = None
        else:
            committed_output_id = output_id[0].item()
        decode_req.req.output_ids.append(committed_output_id)
        decode_req.req.cached_tokens = cached_tokens[0].item()
        # The prefill node already reported its prefix-cache hit in
        # cached_tokens[0]. Seed already_computed with it so that
        # prepare_for_prebuilt's `cached_tokens += pre_len - already_computed`
        # only adds decode-side reuse *beyond* what prefill counted, instead of
        # double-counting the shared prompt prefix (which would make
        # cached_tokens exceed prompt_tokens when decode radix cache is on).
        decode_req.req.already_computed = decode_req.req.cached_tokens
        decode_req.req.cached_tokens_device = cached_tokens[1].item()
        decode_req.req.cached_tokens_host = cached_tokens[2].item()
        decode_req.req.cached_tokens_storage = cached_tokens[3].item()
        # Multimodal prompt token counts packed into cached_tokens slots 4-6
        # by the prefill node (see MetadataBuffers.set_buf).
        decode_req.req.mm_image_tokens = cached_tokens[4].item()
        decode_req.req.mm_audio_tokens = cached_tokens[5].item()
        decode_req.req.mm_video_tokens = cached_tokens[6].item()
        if not self.spec_algorithm.is_none():
            decode_req.req.output_topk_p = output_topk_p
            decode_req.req.output_topk_index = output_topk_index
            decode_req.req.hidden_states_tensor = output_hidden_states
            if (
                output_dsa_topk_indices is not None
                and torch.all(output_dsa_topk_indices < 0).item()
            ):
                output_dsa_topk_indices = None
            decode_req.req.output_dsa_topk_indices = output_dsa_topk_indices

        if decode_req.req.return_logprob and not replayed_boundary:
            decode_req.req.logprob.output_token_logprobs_val.append(
                output_token_logprobs_val[0].item()
            )
            decode_req.req.logprob.output_token_logprobs_idx.append(
                output_token_logprobs_idx[0].item()
            )
            decode_req.req.logprob.output_top_logprobs_val.append(
                output_top_logprobs_val[
                    : decode_req.req.logprob.top_logprobs_num
                ].tolist()
            )
            decode_req.req.logprob.output_top_logprobs_idx.append(
                output_top_logprobs_idx[
                    : decode_req.req.logprob.top_logprobs_num
                ].tolist()
            )
        if decode_req.req.return_sampling_mask:
            assert (
                output_token_sampling_mask_idx is not None
            ), "sampling mask buffer disabled on decode side"
            sampling_mask_len = int(output_token_sampling_mask_len[0].item())
            if sampling_mask_len < 0:
                decode_req.req.output_token_sampling_mask.append(None)
                decode_req.req.output_token_sampling_logprobs.append(None)
            else:
                decode_req.req.output_token_sampling_mask.append(
                    output_token_sampling_mask_idx[:sampling_mask_len].cpu().tolist()
                )
                decode_req.req.output_token_sampling_logprobs.append(
                    float(output_token_sampling_logprobs[0].item())
                )

        decode_req.kv_receiver.clear()
        decode_req.kv_receiver = None
        decode_req.req.time_stats.set_wait_queue_entry_time()
        return

    def _poll_with_metadata_gate(
        self, extra_min_values: Optional[Sequence[int]] = None
    ):
        pollers = (
            [HiCacheRestoreGatedKVReceiver(dr) for dr in self.queue]
            if self.scheduler.enable_decode_hicache
            else [dr.kv_receiver for dr in self.queue]
        )
        kwargs = dict(
            decode_reqs=self.queue,
            metadata_buffers=self.metadata_buffers,
            server_args=self.scheduler.server_args,
        )
        if extra_min_values is not None:
            kwargs["extra_min_values"] = extra_min_values
        return poll_and_all_reduce(
            pollers,
            self.gloo_group,
            **kwargs,
        )

    def _poll_with_staging(
        self, extra_min_values: Optional[Sequence[int]] = None
    ):
        kwargs = dict(
            metadata_buffers=self.metadata_buffers,
            server_args=self.scheduler.server_args,
        )
        if extra_min_values is not None:
            kwargs["extra_min_values"] = extra_min_values
        return poll_and_all_reduce_with_staging(
            self.queue,
            self.staging_handler,
            self.gloo_group,
            **kwargs,
        )

    def _init_staging_handler(self, kv_manager):
        """Create staging handler from kv_manager. Must be called exactly once."""
        from sglang.srt.disaggregation.common.staging_handler import (
            DecodeStagingHandler,
        )

        self.staging_handler = DecodeStagingHandler.create(
            kv_manager, self.scheduler, self.tp_rank
        )
        kv_manager._staging_handler = self.staging_handler

    def pop_transferred(self, rids_to_check: Optional[List[str]] = None) -> List[Req]:
        prealloc = self.scheduler.disagg_decode_prealloc_queue
        if self.scheduler.enable_decode_hicache:
            if self.scheduler.ps.pp_size > 1:
                self.tree_cache.loading_check()
            restore_requests = [
                decode_req
                for decode_req in self.queue
                if rids_to_check is None or decode_req.req.rid in rids_to_check
            ]
            restore_requests.extend(prealloc.pending_compact_resumes.values())
            self._process_hicache_local_restores(restore_requests)
            prealloc.advance_compact_resumes()

        if not self.queue:
            return []

        pair_active_fn = getattr(self.scheduler, "_pair_scheduler_active", None)
        async_retract_fn = getattr(self.scheduler, "_async_retraction_enabled", None)
        piggyback_free_slots = (
            isinstance(prealloc, DecodePreallocQueue)
            and (
                (callable(pair_active_fn) and pair_active_fn() is True)
                or (callable(async_retract_fn) and async_retract_fn() is True)
            )
            and prealloc.can_piggyback_free_req_slots()
        )
        extra_min_values = None
        if piggyback_free_slots:
            local_kv_avail = prealloc._local_kv_avail_for_async_retract()
            if local_kv_avail is not None:
                extra_min_values = (
                    int(prealloc.req_to_token_pool.available_size()),
                    local_kv_avail,
                )
            else:
                extra_min_values = (int(prealloc.req_to_token_pool.available_size()),)
        if self.enable_staging:
            poll_res = self._poll_with_staging(extra_min_values=extra_min_values)
        else:
            poll_res = self._poll_with_metadata_gate(
                extra_min_values=extra_min_values
            )
        if extra_min_values is not None and isinstance(poll_res, tuple):
            polls, reduced_extras = poll_res
            prealloc.set_synced_free_req_slots(reduced_extras[0])
            if len(reduced_extras) >= 2:
                prealloc.set_synced_kv_avail_tokens(reduced_extras[1])
        else:
            polls = poll_res

        transferred_reqs = []
        indices_to_remove = set()
        for i, (decode_req, poll) in enumerate(zip(self.queue, polls)):
            if rids_to_check is not None and decode_req.req.rid not in rids_to_check:
                continue

            hicache_restore_status = decode_req.hicache_restore_status
            if decode_req.hicache_load_ack is not None:
                continue
            if (
                poll == KVPoll.Failed
                or hicache_restore_status == HiCacheRestoreResult.FAILED
            ):
                error_message = (
                    f"Decode transfer failed for request rank={self.tp_rank} "
                    f"{decode_req.req.rid=} {decode_req.req.bootstrap_room=}"
                )
                is_propagated = False
                if poll == KVPoll.Failed:
                    try:
                        decode_req.kv_receiver.failure_exception()
                    except Exception as e:
                        error_message += f" with exception {e}"
                        is_propagated = getattr(e, "is_from_another_rank", False)
                self._clean_hicache_prefetch_resources(decode_req)
                # Mute error message for propagated exceptions to avoid duplicate logging
                if is_propagated:
                    logger.debug(error_message)
                else:
                    logger.error(error_message)
                prepare_abort(
                    decode_req.req,
                    error_message,
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                )
                self.scheduler.output_streamer.stream_output(
                    [decode_req.req],
                    decode_req.req.return_logprob,
                )
                if self.scheduler.enable_hisparse:
                    self.scheduler.hisparse_coordinator.request_finished(decode_req.req)
                # release pre-allocated kv cache, but don't insert into the tree since it's failed
                release_kv_cache(decode_req.req, self.tree_cache, is_insert=False)
                if isinstance(prealloc, DecodePreallocQueue):
                    prealloc.clear_synced_free_req_slots()
                    prealloc.clear_synced_kv_avail_tokens()
                decode_req.kv_receiver.clear()
                decode_req.kv_receiver = None
                indices_to_remove.add(i)
                if self.scheduler.metrics_reporter.enable_metrics:
                    self.scheduler.metrics_collector.increment_transfer_failed_reqs()
                continue
            elif poll == KVPoll.Success:
                if (
                    self.scheduler.enable_decode_hicache
                    and hicache_restore_status == HiCacheRestoreResult.PENDING
                ):
                    continue
                self._commit_transfer_to_req(decode_req)
                indices_to_remove.add(i)
                # Check if request was aborted due to corruption
                if isinstance(decode_req.req.finished_reason, FINISH_ABORT):
                    self.scheduler.output_streamer.stream_output(
                        [decode_req.req],
                        decode_req.req.return_logprob,
                    )
                    if self.scheduler.enable_hisparse:
                        self.scheduler.hisparse_coordinator.request_finished(
                            decode_req.req
                        )
                    self._clean_hicache_prefetch_resources(decode_req)
                    release_kv_cache(decode_req.req, self.tree_cache, is_insert=False)
                    if isinstance(prealloc, DecodePreallocQueue):
                        prealloc.clear_synced_free_req_slots()
                        prealloc.clear_synced_kv_avail_tokens()
                    if self.scheduler.metrics_reporter.enable_metrics:
                        self.scheduler.metrics_collector.increment_transfer_failed_reqs()
                else:
                    transferred_reqs.append(decode_req.req)
            elif poll in [
                KVPoll.Bootstrapping,
                KVPoll.WaitingForInput,
                KVPoll.Transferring,
            ]:
                pass
            else:
                raise ValueError(f"Unexpected poll case: {poll}")

        for i in indices_to_remove:
            if self.enable_staging and self.staging_handler.is_staging_room(
                self.queue[i].req.bootstrap_room
            ):
                self.staging_handler.unregister_decode_req(
                    self.queue[i].req.bootstrap_room
                )
            idx = self.queue[i].metadata_buffer_index
            assert idx != -1
            # Reset so the next owner sees actual_room == 0 ("not yet written")
            # instead of the stale value, avoiding a false-positive mismatch.
            self.metadata_buffers.bootstrap_room[idx] = 0
            self.req_to_metadata_buffer_idx_allocator.free(idx)

        self.queue = [
            entry for i, entry in enumerate(self.queue) if i not in indices_to_remove
        ]

        return transferred_reqs

    def release_memory_occupation(self):
        """Clean up in-flight transfers before releasing GPU memory."""
        self.queue.clear()

    def resume_memory_occupation(self):
        """Queues are already cleared on release; new transfers can be accepted."""
        pass


class SchedulerDisaggregationDecodeMixin:
    @torch.no_grad()
    def event_loop_normal_disagg_decode(self: Scheduler):
        """A normal scheduler loop for decode worker in disaggregation mode."""

        while True:
            # Receive requests
            recv_reqs = self.request_receiver.recv_requests()
            self.process_input_requests(recv_reqs)
            if self._engine_paused:
                continue
            self.process_decode_queue()

            # Get the next batch to run
            plan = self.get_next_disagg_decode_batch_to_run(
                running_batch=self.running_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            batch = self.ngram_embedding_manager.prepare_for_forward(
                batch, chunked_req=self.chunked_req
            )
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                result = self.run_batch(batch)
                self.process_batch_result(batch, result)
            else:
                # When the server is idle, do self-check and re-init some states
                self.on_idle()

            # Update last_batch
            self.last_batch = batch

    @torch.no_grad()
    def event_loop_overlap_disagg_decode(self: Scheduler):
        self.result_queue = deque()
        self.last_batch: Optional[ScheduleBatch] = None

        def timed_call(name: str, fn: Callable, *args, **kwargs):
            if not self.metrics_reporter.is_stats_logging_rank:
                return fn(*args, **kwargs)
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            self.metrics_reporter.record_overlap_disagg_decode_timing(
                name, (time.perf_counter() - start) * 1000
            )
            return result

        def pop_and_process():
            tmp_batch, tmp_result = self.result_queue.popleft()
            timed_call(
                "process_batch_result", self.process_batch_result, tmp_batch, tmp_result
            )
            timed_call(
                "_finalize_pending_compact_pauses",
                self._finalize_pending_compact_pauses,
                tmp_batch,
            )
            timed_call(
                "_finalize_pending_async_retractions",
                self._finalize_pending_async_retractions,
                tmp_batch,
            )

        while True:
            # Receive requests
            recv_reqs = timed_call(
                "recv_requests", self.request_receiver.recv_requests
            )
            timed_call(
                "process_input_requests",
                self.process_input_requests,
                recv_reqs,
            )
            if self._engine_paused:
                continue
            timed_call("process_decode_queue", self.process_decode_queue)

            # Get the next batch to run
            plan = timed_call(
                "get_next_disagg_decode_batch_to_run",
                self.get_next_disagg_decode_batch_to_run,
                running_batch=self.running_batch,
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            batch = timed_call(
                "prepare_for_forward",
                self.ngram_embedding_manager.prepare_for_forward,
                batch,
                chunked_req=self.chunked_req,
            )
            self.cur_batch_for_debug = batch
            # overlap + spec + grammar is unsupported (would desync DP ranks).
            disable_overlap_for_batch = timed_call(
                "is_disable_overlap_for_batch",
                self.is_disable_overlap_for_batch,
                batch,
                last_batch=self.last_batch,
            )

            if disable_overlap_for_batch and self.last_batch:
                timed_call("pop_and_process", pop_and_process)

            # Launch the current batch
            if batch:
                batch_result = timed_call("run_batch", self.run_batch, batch)
                timed_call("_apply_war_barrier", self._apply_war_barrier)
                self.result_queue.append(
                    (timed_call("batch.copy", batch.copy), batch_result)
                )
            else:
                batch_result = None

            # Process the last batch
            if self.last_batch:
                if not disable_overlap_for_batch:
                    timed_call("pop_and_process", pop_and_process)
            elif batch is None:
                timed_call("on_idle", self.on_idle)

            # Run sample of the current batch
            # It depends on the result of the last batch (e.g., grammar), so we run it after the last batch is processed.
            timed_call(
                "launch_batch_sample_if_needed",
                self.launch_batch_sample_if_needed,
                batch_result,
                batch,
            )

            # Update last_batch
            self.last_batch = batch

    def _run_batch_prebuilt(
        self: Scheduler, batch: ScheduleBatch
    ) -> GenerationBatchResult:
        if batch.inner_idle_batch is not None:
            idle_batch = batch.inner_idle_batch
            # Reset the inner idle batch to avoid reusing it.
            batch.inner_idle_batch = None
            return self.run_batch(idle_batch)

        return GenerationBatchResult()

    @scheduler_nvtx_method("scheduler.get_next_batch_to_run")
    def get_next_disagg_decode_batch_to_run(
        self: Scheduler, running_batch: ScheduleBatch
    ) -> NextBatchPlan:
        """Process prebuilt batch and schedule the next decode batch."""
        timing = self.metrics_reporter.disagg_decode_batch_timing
        if timing is not None and not (
            running_batch.reqs or self.waiting_queue or self.paused_compact_queue
        ):
            timing = None
        start_ns = time.perf_counter_ns() if timing is not None else 0
        stage_start_ns = start_ns

        # Process pending prebuilt batch: output processing + filter + merge
        new_prebuilt_batch = self.get_new_prebuilt_batch(running_batch)
        if timing is not None:
            stage_start_ns = timing.record("get_new_prebuilt_batch", stage_start_ns)
        if new_prebuilt_batch:
            assert self.chunked_req is None
            before_prebuilt_count = len(new_prebuilt_batch.reqs)
            self.batch_result_processor.process_batch_result_prebuilt(
                new_prebuilt_batch
            )
            new_prebuilt_batch.filter_batch()
            if len(new_prebuilt_batch.reqs) != before_prebuilt_count and hasattr(
                self.disagg_decode_prealloc_queue, "clear_synced_free_req_slots"
            ):
                self.disagg_decode_prealloc_queue.clear_synced_free_req_slots()
                if hasattr(
                    self.disagg_decode_prealloc_queue, "clear_synced_kv_avail_tokens"
                ):
                    self.disagg_decode_prealloc_queue.clear_synced_kv_avail_tokens()
            if not new_prebuilt_batch.is_empty():
                if running_batch.is_empty():
                    running_batch = new_prebuilt_batch
                    if self.enable_hisparse:
                        running_batch.hisparse_coordinator = self.hisparse_coordinator
                else:
                    running_batch.merge_batch(new_prebuilt_batch)
            if timing is not None:
                stage_start_ns = timing.record("process_prebuilt_batch", stage_start_ns)

        before_resume_count = len(running_batch.reqs)
        running_batch = self._resume_paused_compacts(running_batch)
        if hasattr(self.disagg_decode_prealloc_queue, "clear_synced_free_req_slots"):
            self.disagg_decode_prealloc_queue.clear_synced_free_req_slots()
        if len(running_batch.reqs) != before_resume_count and hasattr(
            self.disagg_decode_prealloc_queue, "clear_synced_kv_avail_tokens"
        ):
            self.disagg_decode_prealloc_queue.clear_synced_kv_avail_tokens()
        if timing is not None:
            stage_start_ns = timing.record("_resume_paused_compacts", stage_start_ns)

        # Schedule decode batch
        if running_batch.is_empty():
            ret = None
        else:
            self._decode_paused_for_async_retract = False
            running_batch = self.update_running_batch(
                running_batch, decode_timing=timing
            )
            if timing is not None:
                stage_start_ns = timing.record("update_running_batch", stage_start_ns)
            if getattr(self, "_decode_paused_for_async_retract", False):
                ret = None
            else:
                ret = running_batch if not running_batch.is_empty() else None

        ret = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(ret)
        if timing is not None:
            timing.record("maybe_prepare_mlp_sync_batch", stage_start_ns)
        if hasattr(self.disagg_decode_prealloc_queue, "clear_synced_kv_avail_tokens"):
            self.disagg_decode_prealloc_queue.clear_synced_kv_avail_tokens()
        self._hicache_checked_in_step = False
        if ret:
            set_schedule_time_batch(ret)
        if timing is not None:
            end_ns = timing.record("get_next_disagg_decode_batch_to_run", start_ns)
            timing.maybe_log(end_ns, self, running_batch)
        return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)

    def get_new_prebuilt_batch(
        self: Scheduler, running_batch: ScheduleBatch
    ) -> Optional[ScheduleBatch]:
        """Create a schedulebatch for fake completed prefill"""
        if self.grammar_manager.has_waiting_grammars():
            ready_grammar_requests = self.grammar_manager.get_ready_grammar_requests()
            for req in ready_grammar_requests:
                self._add_request_to_queue(req)

        if len(self.waiting_queue) == 0:
            return None

        if self.enable_priority_scheduling:
            self.policy.calc_priority(self.waiting_queue, running_batch)

        curr_batch_size = running_batch.batch_size()

        batch_size = min(self.req_to_token_pool.size, self.max_running_requests)

        num_not_used_batch = batch_size - curr_batch_size

        # pop req from waiting queue
        pair_scheduler_active = self._pair_scheduler_active()
        main_turn_limit = (
            self.server_args.context_engineering_main_turn_decode_max_batch_size
            if pair_scheduler_active
            else None
        )
        if pair_scheduler_active:
            waiting_compact_pair_keys = {
                context_engineering_pair_key(req)
                for req in self.waiting_queue
                if req.is_context_engineering_compact()
                and context_engineering_pair_key(req)
            }
            admitted_main_pair_keys = getattr(
                self, "_context_engineering_admitted_main_pair_keys", set()
            )
            admitted_main_pair_keys.intersection_update(waiting_compact_pair_keys)
            can_run_indices = select_prebuilt_admission_indices(
                self.waiting_queue,
                running_batch.reqs,
                available_batch_slots=num_not_used_batch,
                main_turn_limit=main_turn_limit,
                admitted_main_pair_keys=admitted_main_pair_keys,
            )
        else:
            can_run_indices = list(
                range(min(num_not_used_batch, len(self.waiting_queue)))
            )

        can_run_index_set = set(can_run_indices)
        can_run_list = [self.waiting_queue[idx] for idx in can_run_indices]
        if pair_scheduler_active:
            admitted_main_pair_keys.update(
                pair_key
                for req in can_run_list
                if req.is_context_engineering_main()
                and (pair_key := context_engineering_pair_key(req))
                in waiting_compact_pair_keys
            )
            self._context_engineering_admitted_main_pair_keys = (
                admitted_main_pair_keys
            )
        waiting_queue = [
            req
            for idx, req in enumerate(self.waiting_queue)
            if idx not in can_run_index_set
        ]

        for req in can_run_list:
            # Fresh decode-radix requests were matched and locked in
            # pop_preallocated. A CPU-restored retraction owns private KV;
            # rematching here would label those pages cache-owned without
            # acquiring a lock or transferring the req_to_token row.
            tree_cache = (
                self.tree_cache
                if not get_disagg().disaggregation_decode_enable_radix_cache
                else None
            )
            req.init_next_round_input(tree_cache)
            # Truncate fill_len to kv_committed_len so cache_unfinished_req
            # only sees committed KV (full array includes one uncommitted
            # token because init_next_round_input rebuilt it as full).
            if req.kv_committed_len is not None:
                req.set_extend_range(len(req.prefix_indices), req.kv_committed_len)

        self.waiting_queue = waiting_queue
        if len(can_run_list) == 0:
            return None

        set_time_batch(can_run_list, "set_forward_entry_time")

        # construct a schedule batch with those requests and mark as decode
        new_batch = ScheduleBatch.init_new(
            can_run_list,
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            self.tree_cache,
            self.model_config,
            self.enable_overlap,
            self.spec_algorithm,
        )

        # construct fake completed prefill
        new_batch.prepare_for_prebuilt()
        new_batch.process_prebuilt(self.server_args, self.future_map)

        return new_batch

    def process_decode_queue(self: Scheduler):
        prealloc = self.disagg_decode_prealloc_queue
        if hasattr(prealloc, "clear_synced_free_req_slots"):
            prealloc.clear_synced_free_req_slots()
        if hasattr(prealloc, "clear_synced_kv_avail_tokens"):
            prealloc.clear_synced_kv_avail_tokens()
        self._hicache_checked_in_step = False
        if self.enable_decode_hicache:
            self.tree_cache.check_hicache_events()
            self._hicache_checked_in_step = True
            pop_slots = getattr(self.tree_cache, "pop_synced_free_req_slots", None)
            if callable(pop_slots) and hasattr(prealloc, "set_synced_free_req_slots"):
                synced_free_slots = pop_slots()
                if synced_free_slots is not None:
                    prealloc.set_synced_free_req_slots(synced_free_slots)
            pop_kv = getattr(self.tree_cache, "pop_synced_kv_avail_tokens", None)
            if callable(pop_kv) and hasattr(prealloc, "set_synced_kv_avail_tokens"):
                synced_kv_avail = pop_kv()
                if synced_kv_avail is not None:
                    prealloc.set_synced_kv_avail_tokens(synced_kv_avail)
        self._advance_pending_compact_pause_backups()

        resumed_h2d_reqs = prealloc.advance_async_retractions()
        if resumed_h2d_reqs:
            self.waiting_queue.extend(resumed_h2d_reqs)

        if get_disagg().disaggregation_decode_enable_offload_kvcache:
            self.decode_offload_manager.check_offload_progress()

        # try to resume retracted requests if there are enough space for another `num_reserved_decode_tokens` decode steps
        can_resume = (
            self._can_resume_context_engineering_retracted_req
            if self._pair_scheduler_active()
            else None
        )
        # Skip starting new H2D restores while D2H is still freeing GPU pages
        # under pressure, so freed pages serve the running batch first.
        if not getattr(prealloc, "pending_retract_d2h", None):
            if prealloc.retracted_queue:
                if hasattr(prealloc, "clear_synced_free_req_slots"):
                    prealloc.clear_synced_free_req_slots()
                if hasattr(prealloc, "clear_synced_kv_avail_tokens"):
                    prealloc.clear_synced_kv_avail_tokens()
            resumed_reqs = prealloc.resume_retracted_reqs(can_resume=can_resume)
            self.waiting_queue.extend(resumed_reqs)
        if not hasattr(self, "polling_count"):
            self.polling_count = 0
            self.polling_interval = get_disagg().disaggregation_decode_polling_interval

        self.polling_count = (self.polling_count + 1) % self.polling_interval

        poll_due = self.polling_count % self.polling_interval == 0
        has_runnable_retracted = any(
            can_resume is None or can_resume(req) for req in prealloc.retracted_queue
        )
        # Liveness guard: if running_batch is empty and resume_retracted_reqs()
        # could not fit a private-KV retracted request alongside waiting_queue
        # compacts, allow pop_preallocated() so a paired main turn can enter and
        # drain the waiting compacts instead of deadlocking.
        running_batch = getattr(self, "running_batch", None)
        idle_blocked_on_unfitting_retract = (
            (running_batch is None or running_batch.is_empty())
            and not prealloc.has_pending_async_retractions()
            and bool(prealloc.retracted_queue)
            and bool(self.waiting_queue)
        )
        has_retract_pressure = bool(
            (has_runnable_retracted and not idle_blocked_on_unfitting_retract)
            or prealloc.has_pending_async_retractions()
        )
        if poll_due and not has_retract_pressure:
            req_conns, _ = prealloc.pop_preallocated()
            if req_conns:
                if hasattr(prealloc, "clear_synced_free_req_slots"):
                    prealloc.clear_synced_free_req_slots()
                if hasattr(prealloc, "clear_synced_kv_avail_tokens"):
                    prealloc.clear_synced_kv_avail_tokens()
            self.disagg_decode_transfer_queue.extend(req_conns)

        if poll_due or prealloc.pending_compact_resumes:
            transferred_reqs = self.disagg_decode_transfer_queue.pop_transferred()
            if self.enable_hisparse:
                for req in transferred_reqs:
                    self.hisparse_coordinator.admit_request_direct(req)
            self.waiting_queue.extend(transferred_reqs)
