"""HiCache integration mixins for the decode side of PD disaggregation"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from datetime import datetime
from typing import TYPE_CHECKING, Any, List, Optional, Sequence

import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.managers.schedule_policy import match_prefix_for_req
from sglang.srt.mem_cache.base_prefix_cache import DecLockRefParams, InitLoadBackParams

if TYPE_CHECKING:
    from sglang.srt.disaggregation.decode import DecodeRequest
    from sglang.srt.managers.schedule_batch import Req

logger = logging.getLogger(__name__)


@dataclass
class DecodePrefixMatch:
    prefix_indices: torch.Tensor
    l2_host_hit_length: int
    l3_storage_hit_length: int
    last_device_node: Any
    last_host_node: Any = None
    prefetch_registered: bool = False
    match_full_kv_only: bool = False
    mamba_host_hit_length: int = 0

    @property
    def l1_prefix_len(self) -> int:
        return len(self.prefix_indices)

    @property
    def decode_prefix_len(self) -> int:
        return self.l1_prefix_len + self.l2_host_hit_length + self.l3_storage_hit_length

    @property
    def needs_local_restore(self) -> bool:
        return (
            self.decode_prefix_len > self.l1_prefix_len
            or self.mamba_host_hit_length > 0
        )

    @property
    def restore_token_count(self) -> int:
        """Number of tokens that need L2/L3 load_back to device."""
        return self.decode_prefix_len - self.l1_prefix_len


class HiCacheRestoreResult(Enum):
    """Outcome of one tick of the HiCache local-restore state machine."""

    PENDING = "pending"
    READY = "ready"
    FAILED = "failed"


class DecodeHiCachePreallocMixin:
    """HiCache hooks for ``DecodePreallocQueue``: issue prefetch + reserve tokens."""

    def _build_decode_prefix_match(
        self,
        req: Req,
        result: Any,
        token_ids: Optional[Sequence[int]] = None,
        *,
        match_full_kv_only: bool = False,
    ) -> DecodePrefixMatch:
        """Convert a ``match_prefix_for_req`` result into ``DecodePrefixMatch``.

        Performs the optional L3 storage hit length query when decode-side
        HiCache is enabled and the last host node is backed up.
        """
        prefix_indices = result.device_indices
        l1_prefix_len = len(prefix_indices)
        l2_host_hit_length = result.host_hit_length

        l3_storage_hit_length = 0
        last_host_node = None
        if token_ids is None:
            token_ids = req.origin_input_ids

        if self.scheduler.enable_decode_hicache:
            last_host_node = self.tree_cache.resolve_node_handle(result.last_host_node)
            if last_host_node.backuped or last_host_node is self.tree_cache.root_node:
                matched_len = l1_prefix_len + l2_host_hit_length
                suffix_tokens = token_ids[matched_len:]
                last_hash = last_host_node.get_last_hash_value()
                prefix_keys = (
                    last_host_node.get_prefix_hash_values(last_host_node.parent)
                    if self.tree_cache.hicache_storage_pass_prefix_keys
                    else None
                )
                l3_storage_hit_length = self.tree_cache.query_storage_hit_length(
                    result.last_host_node,
                    suffix_tokens,
                    last_hash,
                    prefix_keys,
                )
                logger.info(
                    "[HICACHE_DIAG] storage_query rid=%s node_id=%s node_evicted=%s "
                    "node_backuped=%s l1=%d l2=%d query_tokens=%d l3=%d last_hash=%s",
                    req.rid,
                    getattr(last_host_node, "id", None),
                    getattr(last_host_node, "evicted", None),
                    getattr(last_host_node, "backuped", None),
                    l1_prefix_len,
                    l2_host_hit_length,
                    len(suffix_tokens),
                    l3_storage_hit_length,
                    last_hash,
                )

        return DecodePrefixMatch(
            prefix_indices=prefix_indices,
            l2_host_hit_length=l2_host_hit_length,
            l3_storage_hit_length=l3_storage_hit_length,
            last_device_node=result.last_device_node,
            last_host_node=(
                result.last_host_node if l3_storage_hit_length > 0 else None
            ),
            match_full_kv_only=match_full_kv_only,
            mamba_host_hit_length=result.mamba_host_hit_length,
        )

    def _start_hicache_prefetch(
        self, req: Req, prefix_match: Optional[DecodePrefixMatch]
    ) -> None:
        """Issue L3 storage prefetch after admission succeeds.

        On failure, degrades to L2-only restore by clearing l3 fields.
        """
        if (
            prefix_match is None
            or prefix_match.l3_storage_hit_length <= 0
            or prefix_match.last_host_node is None
        ):
            return
        try:
            node = self.tree_cache.resolve_node_handle(prefix_match.last_host_node)
            matched_len = prefix_match.l1_prefix_len + prefix_match.l2_host_hit_length
            token_ids = (
                req.origin_input_ids + req.output_ids
                if getattr(req, "is_context_engineering_cache_paused", False)
                else req.origin_input_ids
            )
            suffix = token_ids[
                matched_len : matched_len + prefix_match.l3_storage_hit_length
            ]
            last_hash = node.get_last_hash_value()
            prefix_keys = (
                node.get_prefix_hash_values(node.parent)
                if self.tree_cache.hicache_storage_pass_prefix_keys
                else None
            )
            self.tree_cache.prefetch_from_storage(
                req.rid, prefix_match.last_host_node, suffix, last_hash, prefix_keys
            )
            prefix_match.prefetch_registered = (
                req.rid in self.tree_cache.ongoing_prefetch
            )
            operation = self.tree_cache.ongoing_prefetch.get(req.rid, (None, None, None))[2]
            logger.info(
                "[HICACHE_DIAG] prefetch_start rid=%s node_id=%s node_evicted=%s "
                "node_backuped=%s requested_tokens=%d registered=%s hash_pages=%s "
                "storage_hit=%s",
                req.rid,
                getattr(node, "id", None),
                getattr(node, "evicted", None),
                getattr(node, "backuped", None),
                len(suffix),
                prefix_match.prefetch_registered,
                len(getattr(operation, "hash_value", []) or []) if operation else None,
                getattr(operation, "storage_hit_count", None) if operation else None,
            )
            if not prefix_match.prefetch_registered:
                logger.info(
                    "[HICACHE_DIAG] prefetch_not_registered rid=%s "
                    "requested_tokens=%d prefetch_threshold=%s "
                    "storage_enabled=%s rate_limited=%s",
                    req.rid,
                    len(suffix),
                    getattr(self.tree_cache, "prefetch_threshold", None),
                    getattr(self.tree_cache, "enable_storage", None),
                    self.tree_cache.cache_controller.prefetch_rate_limited(),
                )
        except Exception as e:
            logger.warning(
                "HiCache L3 prefetch failed for rid=%s: %s; falling back to prefill/L2-only restore",
                req.rid,
                e,
            )
            prefix_match.l3_storage_hit_length = 0
            prefix_match.prefetch_registered = False

    def _hicache_pending_restore_tokens(self) -> int:
        """Total device tokens reserved for pending HiCache L2/L3 load_back."""
        if not self.scheduler.enable_decode_hicache:
            return 0
        return sum(
            dr.prefix_match.restore_token_count
            for dr in (
                *self.transfer_queue.queue,
                *self.pending_compact_resumes.values(),
            )
            if dr.prefix_match is not None
            and dr.hicache_restore_status == HiCacheRestoreResult.PENDING
            and dr.hicache_restored_node is None
        )


class HiCacheRestoreGatedKVReceiver:
    """Wraps a kv_receiver so KVPoll.Success is gated on HiCache restore READY."""

    def __init__(self, decode_req: DecodeRequest):
        self.decode_req = decode_req

    def poll(self) -> KVPoll:
        poll = self.decode_req.kv_receiver.poll()
        if (
            poll == KVPoll.Success
            and self.decode_req.hicache_restore_status == HiCacheRestoreResult.PENDING
        ):
            return KVPoll.Transferring
        return poll


class DecodeHiCacheTransferMixin:
    """HiCache hooks for ``DecodeTransferQueue``: drive restore state machine."""

    def _clean_hicache_prefetch_resources(self, decode_req: DecodeRequest) -> None:
        if (
            decode_req.prefix_match is not None
            and decode_req.prefix_match.prefetch_registered
        ):
            self.tree_cache.release_aborted_request(decode_req.req.rid)
            decode_req.prefix_match.prefetch_registered = False
        if decode_req.hicache_restored_node is not None:
            if decode_req.hicache_restored_lock_params is None:
                raise RuntimeError(
                    "HiCache restored node is missing its lock parameters for "
                    f"rid={decode_req.req.rid}"
                )
            self.tree_cache.dec_lock_ref(
                decode_req.hicache_restored_node,
                decode_req.hicache_restored_lock_params,
            )
            decode_req.hicache_restored_node = None
            decode_req.hicache_restored_lock_params = None

    def _try_hicache_queue_load_back(self, dr: DecodeRequest) -> bool:
        """Queue one L2->L1 load_back op for ``dr``; True iff a DMA was queued.

        On success, ``dr.hicache_restored_node`` and ``hicache_restored_kv_indices``
        are populated, and an inc_lock_ref is held until commit/abort.
        Trivial cases (all-on-device / no needed coverage) auto-flip to READY.
        Failback paths flip to FAILED.
        """
        pm = dr.prefix_match

        # Wait for L3 -> L2 prefetch to drain (skip when no L3 hit).
        if pm.l3_storage_hit_length > 0:
            prefetch_progress = self.tree_cache.check_prefetch_progress(dr.req.rid)
            logger.info(
                "[HICACHE_DIAG] prefetch_gate rid=%s l3_tokens=%d "
                "registered=%s ongoing=%s progress=%s",
                dr.req.rid,
                pm.l3_storage_hit_length,
                pm.prefetch_registered,
                dr.req.rid in self.tree_cache.ongoing_prefetch,
                prefetch_progress,
            )
            if not prefetch_progress:
                return False
            self.tree_cache.pop_prefetch_loaded_tokens(dr.req.rid)

        # Re-match without changing req's ownership of the original prefix lock.
        # The restored lock is held separately until commit or abort.
        token_ids = (
            dr.req.origin_input_ids + dr.req.output_ids
            if getattr(dr.req, "is_context_engineering_cache_paused", False)
            else dr.req.origin_input_ids
        )[:]
        rematch = match_prefix_for_req(
            self.tree_cache,
            dr.req,
            token_ids,
            cow_mamba=False,
            include_req=True,
            match_full_kv_only=pm.match_full_kv_only,
            update_req=False,
        )
        load_queue = self.tree_cache.cache_controller.load_queue
        queued_before = len(load_queue)
        if getattr(rematch, "mamba_host_hit_length", 0):
            dr.req.mamba_host_hit_length = rematch.mamba_host_hit_length
        loaded_indices, _ = self.tree_cache.init_load_back(
            InitLoadBackParams(
                best_match_node=rematch.best_match_node,
                host_hit_length=rematch.host_hit_length,
                req=dr.req,
                full_kv_only=pm.match_full_kv_only,
                force=pm.restore_token_count > 0,
            )
        )
        logger.info(
            "[HICACHE_DIAG] load_back_call rid=%s rematch_node_id=%s "
            "rematch_evicted=%s rematch_backuped=%s rematch_l1=%d rematch_l2=%d "
            "expected_l3=%d restore_tokens=%d loaded_indices=%d",
            dr.req.rid,
            getattr(rematch.best_match_node, "id", None),
            getattr(rematch.best_match_node, "evicted", None),
            getattr(rematch.best_match_node, "backuped", None),
            len(rematch.device_indices),
            rematch.host_hit_length,
            pm.l3_storage_hit_length,
            pm.restore_token_count,
            len(loaded_indices),
        )

        # init_load_back() returns the full radix path materialized by the load
        # operation.  That path may overlap the device prefix (or otherwise be
        # larger than this request's [L1, decode_prefix_len) hole), so it must
        # not be written to req_to_token directly.  Re-match the frozen request
        # key after load_back installed the device mappings and derive the exact
        # request-local interval from that result.
        restored_match = match_prefix_for_req(
            self.tree_cache,
            dr.req,
            token_ids,
            cow_mamba=False,
            include_req=True,
            match_full_kv_only=pm.match_full_kv_only,
            update_req=False,
        )
        expected_restore_tokens = pm.restore_token_count
        restored_prefix_len = len(restored_match.device_indices)
        if restored_prefix_len < pm.decode_prefix_len:
            logger.warning(
                "HiCache load_back failed for rid=%s: rematched_device_indices=%d, "
                "loaded_path_indices=%d, expected decode_prefix_len=%d "
                "(l1=%d, l2=%d, l3=%d)",
                dr.req.rid,
                restored_prefix_len,
                len(loaded_indices),
                pm.decode_prefix_len,
                pm.l1_prefix_len,
                pm.l2_host_hit_length,
                pm.l3_storage_hit_length,
            )
            dr.hicache_restore_status = HiCacheRestoreResult.FAILED
            return False

        restored_kv_indices = restored_match.device_indices[
            pm.l1_prefix_len : pm.decode_prefix_len
        ].clone()
        if len(restored_kv_indices) != expected_restore_tokens:
            logger.warning(
                "HiCache load_back produced an invalid restore interval for rid=%s: "
                "restored=%d, expected=%d, l1=%d, decode_prefix_len=%d",
                dr.req.rid,
                len(restored_kv_indices),
                expected_restore_tokens,
                pm.l1_prefix_len,
                pm.decode_prefix_len,
            )
            dr.hicache_restore_status = HiCacheRestoreResult.FAILED
            return False

        dr.hicache_restored_kv_indices = restored_kv_indices
        dr.hicache_restored_node = restored_match.last_device_node
        lock_result = self.tree_cache.inc_lock_ref(dr.hicache_restored_node)
        dr.hicache_restored_lock_params = lock_result.to_dec_params()

        if len(loaded_indices) == 0 and len(load_queue) == queued_before:
            # A Mamba-only load can enqueue DMA with zero FULL KV indices.
            dr.hicache_restore_status = HiCacheRestoreResult.READY
            return False
        return True

    def _process_hicache_local_restores(self, decode_reqs: List[DecodeRequest]) -> None:
        if not decode_reqs or not hasattr(self.tree_cache, "is_load_back_event_done"):
            return

        controller = self.tree_cache.cache_controller
        counter = controller.layer_done_counter
        # ACK objects have a per-submission event, unlike the producer ring
        # slots. The ACK queue is retired by collective loading_check().
        active_acks = {id(ack) for ack in controller.ack_load_queue}
        active: List[DecodeRequest] = []
        for dr in decode_reqs:
            if dr.hicache_load_ack is not None:
                if id(dr.hicache_load_ack) not in active_acks:
                    dr.hicache_load_ack = None
                    if dr.hicache_restore_status == HiCacheRestoreResult.PENDING:
                        dr.hicache_restore_status = HiCacheRestoreResult.READY
                continue
            if dr.hicache_restore_status != HiCacheRestoreResult.PENDING:
                continue
            if dr.compact_resume_cancelled:
                dr.hicache_restore_status = HiCacheRestoreResult.READY
                continue
            pm = dr.prefix_match
            if pm is None:
                dr.hicache_restore_status = HiCacheRestoreResult.READY
            elif not pm.needs_local_restore:
                # Prefix matching may see mappings installed by a previous
                # in-flight load. Its stream is ordered, so wait for the last
                # currently submitted ACK before using these device indices.
                if controller.ack_load_queue:
                    dr.hicache_load_ack = controller.ack_load_queue[-1]
                else:
                    dr.hicache_restore_status = HiCacheRestoreResult.READY
            else:
                active.append(dr)

        if not active:
            return
        if not self.tree_cache.is_load_back_event_done(
            (counter.producer_index + 1) % counter.num_counters
        ):
            return

        prepared = []
        for dr in active:
            queued = self._try_hicache_queue_load_back(dr)
            if queued or dr.hicache_restore_status != HiCacheRestoreResult.PENDING:
                prepared.append(dr)
        if controller.load_queue:
            consumer_index = self.tree_cache.ready_to_load_host_cache()
            assert consumer_index >= 0
        # Rematching can reuse mappings installed by another request, even
        # within this scheduler iteration. Bind those dependencies as well.
        for dr in prepared:
            if controller.ack_load_queue:
                dr.hicache_load_ack = controller.ack_load_queue[-1]
                if dr.hicache_restore_status != HiCacheRestoreResult.FAILED:
                    dr.hicache_restore_status = HiCacheRestoreResult.PENDING
                if dr.compact_resume_started_at and self.tp_rank == 0:
                    logger.info(
                        "Compact cache resume submitted rid=%s kv_host_tokens=%d "
                        "mamba_host=%d, server time: %s",
                        dr.req.rid,
                        dr.prefix_match.restore_token_count,
                        dr.prefix_match.mamba_host_hit_length,
                        datetime.now().isoformat(timespec="milliseconds"),
                    )
            elif dr.hicache_restore_status != HiCacheRestoreResult.FAILED:
                dr.hicache_restore_status = HiCacheRestoreResult.READY

    def _commit_hicache_local_restore_to_req(self, decode_req: DecodeRequest) -> None:
        prefix_match = decode_req.prefix_match
        if prefix_match is None or not prefix_match.needs_local_restore:
            return

        restored_kv_indices = decode_req.hicache_restored_kv_indices
        expected_restore_tokens = prefix_match.restore_token_count
        if (
            restored_kv_indices is None
            or len(restored_kv_indices) != expected_restore_tokens
        ):
            actual_restore_tokens = (
                None if restored_kv_indices is None else len(restored_kv_indices)
            )
            raise RuntimeError(
                "Cannot commit HiCache restore for "
                f"rid={decode_req.req.rid}: restored={actual_restore_tokens}, "
                f"expected={expected_restore_tokens}, "
                f"l1={prefix_match.l1_prefix_len}, "
                f"decode_prefix_len={prefix_match.decode_prefix_len}"
            )

        restored_node = decode_req.hicache_restored_node
        restored_lock_params = decode_req.hicache_restored_lock_params
        if restored_node is None or restored_lock_params is None:
            raise RuntimeError(
                "Cannot commit HiCache restore without a restored prefix lock for "
                f"rid={decode_req.req.rid}"
            )

        original_node = getattr(decode_req.req, "radix_lock_node", None)
        if original_node is None:
            original_node = decode_req.req.last_node
        original_lock_params = DecLockRefParams(
            swa_uuid_for_lock=decode_req.req.swa_uuid_for_lock,
            skip_lock_node_ids={
                component_type: set(node_ids)
                for component_type, node_ids in (
                    decode_req.req.skip_lock_node_ids.items()
                )
            },
        )

        self.tree_cache.req_to_token_pool.write(
            (
                decode_req.req.req_pool_idx,
                slice(prefix_match.l1_prefix_len, prefix_match.decode_prefix_len),
            ),
            restored_kv_indices,
        )
        decode_req.req.prefix_indices = torch.cat(
            [prefix_match.prefix_indices, restored_kv_indices]
        )
        decode_req.req.last_node = restored_node
        decode_req.req.radix_lock_node = restored_node
        decode_req.req.radix_lock_prefix_len = prefix_match.decode_prefix_len
        decode_req.req.swa_uuid_for_lock = restored_lock_params.swa_uuid_for_lock
        decode_req.req.skip_lock_node_ids = {
            component_type: set(node_ids)
            for component_type, node_ids in (
                restored_lock_params.skip_lock_node_ids.items()
            )
        }
        decode_req.req.swa_prefix_lock_released = False

        # Ownership of the restored lock now belongs to req.  Abort cleanup
        # must not release it separately before release_kv_cache handles req.
        decode_req.hicache_restored_node = None
        decode_req.hicache_restored_lock_params = None
        self.tree_cache.dec_lock_ref(original_node, original_lock_params)
