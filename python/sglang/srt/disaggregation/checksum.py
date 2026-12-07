from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
import socket
import struct
import threading
import time
from datetime import datetime, timezone
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple, Union

import torch

from sglang.kernels.ops.memory.adler32 import adler32_strided_checksum
from sglang.srt.constants import is_health_check_request
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.utils import get_dsa_tail_state_indices
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, MiniMaxSparseKVPool
from sglang.srt.utils import device as device_utils
from sglang.srt.utils.device import async_h2d

logger = logging.getLogger(__name__)

NestedInts = Sequence[int] | Sequence[Sequence[int]]


def _flatten_ints(values: NestedInts) -> list[int]:
    flattened: list[int] = []
    for value in values:
        if isinstance(value, (list, tuple)):
            flattened.extend(int(item) for item in value)
        else:
            flattened.append(int(value))
    return flattened


def is_health_check_req(req: Req) -> bool:
    return is_health_check_request(req.rid)


def _to_page_indices_gpu(idx: torch.Tensor, page_size: int) -> torch.Tensor:
    idx = idx.to(torch.int64).contiguous().reshape(-1)
    if page_size == 1:
        return idx
    return (idx[::page_size] // page_size).contiguous()


def page_indices_for_request(
    scheduler, req: Req, end_idx: int, start_idx: int = 0
) -> torch.Tensor:
    # start_idx is the page-aligned prefix decode already held, which prefill
    # never sent; both sides digest [start_idx, end_idx) of their own row.
    page_size = scheduler.token_to_kv_pool_allocator.page_size
    kv_indices = scheduler.req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, start_idx:end_idx
    ]
    return _to_page_indices_gpu(kv_indices, page_size)


def _window_rows(scheduler, req: Req, ids, window, seq_len, start_idx):
    page_size = scheduler.token_to_kv_pool_allocator.page_size
    window_start = max(start_idx, seq_len - window)
    window_start = (window_start // page_size) * page_size
    window_full = scheduler.req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, window_start:seq_len
    ]
    return _to_page_indices_gpu(ids.ids(window_full), page_size)


def state_indices_for_request(
    scheduler, req: Req, seq_len: int, start_idx: int = 0
) -> Union[None, torch.Tensor, List[torch.Tensor]]:
    """The state rows the transfer of ``req`` digests: one tensor for every
    entry, or one per entry for a unified pool of several windows."""
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

    storage = kv_storage_of(
        scheduler.req_to_token_pool, scheduler.token_to_kv_pool_allocator
    )
    sub_pools = storage.entry_sub_pools()
    # Only a storage whose entries are sub-pools keeps a tail per window.
    windows = storage.retained_window_lengths() if sub_pools else {}
    if any(name in windows for name in sub_pools):
        # Each entry digests the units the transfer sends of its own sub-pool:
        # a window its kept tail, a recurrent state the request's slots.
        state = set(storage.state_sub_pools())
        return [
            (
                storage.state_unit_ids(name, req)
                if name in state
                else storage.resume_units(
                    name, req, token_start=start_idx, token_boundary=seq_len
                ).unit_ids
            )
            for name in sub_pools
        ]
    return _state_indices(scheduler, req, seq_len, start_idx)


def _state_indices(
    scheduler, req: Req, seq_len: int, start_idx: int = 0
) -> Optional[torch.Tensor]:
    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    router = pool.layer_router
    # A pool wrapping one token KV view keeps its other layers' state per request.
    if router.wrapped_view() is not None:
        return (
            scheduler.req_to_token_pool.req_index_to_mamba_index_mapping[
                req.kv.req_pool_idx
            ]
            .to(torch.int64)
            .contiguous()
            .reshape(-1)
        )
    if router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None:
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        tails = kv_storage_of(
            scheduler.req_to_token_pool, scheduler.token_to_kv_pool_allocator
        ).retained_window_lengths()
        return _window_rows(
            scheduler,
            req,
            scheduler.token_to_kv_pool_allocator.id_spaces()[
                router.sub_pool(IdSpaceKind.SLIDING_WINDOW).name
            ],
            max(tails.values()),
            seq_len,
            start_idx,
        )
    if isinstance(pool, (DSATokenToKVPool, MiniMaxSparseKVPool)):
        device_page_size = pool.page_size
        kv_full = scheduler.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, start_idx:seq_len
        ]
        return _to_page_indices_gpu(kv_full, device_page_size)
    return None


_ADLER_MOD = 65521


def adler32_combine(left: int, right: int, right_len: int) -> int:
    """Adler-32 of left's bytes followed by right's (zlib's adler32_combine)."""
    left_a = left & 0xFFFF
    a = left_a + (right & 0xFFFF) - 1
    b = (left >> 16) + (right >> 16) + (right_len % _ADLER_MOD) * (left_a - 1)
    return ((b % _ADLER_MOD) << 16) | (a % _ADLER_MOD)


class KvChunkSums(NamedTuple):
    """General KV of one chunk prefill handed to the sender: its token range
    and, per KV buffer in kv_args order, (Adler-32, bytes) of its pages."""

    start: int
    end: int
    sums: List[Tuple[int, int]]


class StateIndices(NamedTuple):
    """What a checksum reads from one state type's buffers.

    Each index addresses `item_len // slots_per_item` bytes: whole items when
    slots_per_item is 1, single ring slots of a DSA tail row otherwise.
    """

    kind: str
    indices: torch.Tensor
    slots_per_item: int = 1
    # Set for a dsa_tail entry when the observer asked (SGLANG_KV_CHECKSUM_OBS_DIR):
    # how its slot ids reached the GPU, and the pin decision async_h2d took.
    path: Optional[str] = None
    pinned: Optional[bool] = None


def dsa_tail_slot_indices(descriptor: Sequence[int]) -> List[int]:
    """Flat slot ids (row * ring + slot) of the live tail slots named by a
    get_dsa_tail_state_indices descriptor, in the order the transfer copies
    them."""
    if not descriptor:
        return []
    row, off1, n1, off2, n2, ring = (int(v) for v in descriptor)
    base = row * ring
    return [base + off1 + i for i in range(n1)] + [base + off2 + i for i in range(n2)]


def per_state_indices_for_request(
    scheduler,
    req: Req,
    seq_len: int,
    start_idx: int,
    state_types: Sequence[StateType],
    device: torch.device,
    async_tail_h2d: bool = False,
    observe: bool = False,
) -> List[StateIndices]:
    """One StateIndices per state type, at the addresses that type's transfer
    uses (prefill/decode _mamba_payload, _dsa_pages_payload,
    _dsa_tail_payload). Other types keep the single shared index."""
    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    req_pool_idx = req.kv.req_pool_idx
    shared = None
    result: List[StateIndices] = []
    for entry, state_type in enumerate(state_types):
        if state_type == StateType.MAMBA:
            state_ids = scheduler.token_to_kv_pool_allocator.state_ids(
                scheduler.req_to_token_pool.state_sub_pool
            )
            indices = (
                state_ids.ids(
                    scheduler.req_to_token_pool.req_index_to_mamba_index_mapping[
                        req_pool_idx
                    ]
                )
                .to(torch.int64)
                .contiguous()
                .reshape(-1)
            )
            result.append(StateIndices("mamba", indices))
        elif state_type == StateType.DSA:
            kv_suffix = scheduler.req_to_token_pool.req_to_token[
                req_pool_idx, start_idx:seq_len
            ]
            result.append(
                StateIndices(
                    "dsa_page", _to_page_indices_gpu(kv_suffix, pool.page_size)
                )
            )
        elif state_type == StateType.DSA_TAIL:
            descriptor = get_dsa_tail_state_indices(pool, int(req_pool_idx), seq_len)
            slot_ids = dsa_tail_slot_indices(descriptor)
            if async_tail_h2d:
                slots = async_h2d(slot_ids, dtype=torch.int64, device=device)
            else:
                slots = torch.tensor(slot_ids, dtype=torch.int64, device=device)
            ring = int(descriptor[5]) if descriptor else 1
            if observe:
                pinned = (
                    bool(device_utils.is_pin_memory_available(device))
                    if async_tail_h2d
                    else None
                )
                path = "async" if async_tail_h2d else "sync"
                result.append(StateIndices("dsa_tail", slots, ring, path, pinned))
            else:
                result.append(StateIndices("dsa_tail", slots, ring))
        else:
            if shared is None:
                shared = state_indices_for_request(
                    scheduler, req, seq_len, start_idx=start_idx
                )
                assert shared is not None
            indices = shared if isinstance(shared, torch.Tensor) else shared[entry]
            result.append(StateIndices(state_type.value, indices))
    return result


class KvChecksumComputer:
    def __init__(
        self,
        device: torch.device,
        kv_data_ptrs: Sequence[int],
        kv_item_lens: Sequence[int],
        state_data_ptrs: NestedInts = (),
        state_item_lens: NestedInts = (),
        state_types: Sequence[StateType] = (),
    ):
        assert len(kv_data_ptrs) == len(kv_item_lens)
        self._device = torch.device(device)
        self._kv_data_ptrs = [int(ptr) for ptr in kv_data_ptrs]
        self._kv_item_lens = [int(item_len) for item_len in kv_item_lens]
        self._state_data_ptrs = _flatten_ints(state_data_ptrs)
        self._state_item_lens = _flatten_ints(state_item_lens)
        # How many of the flattened state buffers each state entry holds.
        self._state_entry_sizes = [
            len(value) if isinstance(value, (list, tuple)) else 1
            for value in state_data_ptrs
        ]
        assert len(self._state_data_ptrs) == len(self._state_item_lens)
        assert self._kv_data_ptrs or self._state_data_ptrs
        # Set by the caller when SGLANG_KV_CHECKSUM_CHUNK_DIAG is on.
        self.chunk_diag: Optional[KvChunkDiag] = None
        self.per_state_indices = envs.SGLANG_KV_CHECKSUM_PER_STATE_INDICES.get()
        self.async_tail_h2d = False
        if self.per_state_indices:
            # Per type: the nested kv_args lists, one entry per state type.
            assert len(state_types) == len(state_data_ptrs) == len(state_item_lens)
            self._state_types = list(state_types)
            self._state_groups = [
                ([int(p) for p in ptrs], [int(n) for n in lens])
                for ptrs, lens in zip(state_data_ptrs, state_item_lens)
            ]
            logger.info("kv checksum: per-state indices")
            self.async_tail_h2d = envs.SGLANG_KV_CHECKSUM_ASYNC_TAIL_H2D.get()
            if self.async_tail_h2d:
                logger.info("kv checksum: async tail h2d")
        self.chunk_expected = envs.SGLANG_KV_CHECKSUM_CHUNK_EXPECTED.get()
        if self.chunk_expected:
            logger.info("kv checksum: per-chunk expected")
        self.sent_describe = not envs.SGLANG_KV_CHECKSUM_SENT_NO_DESCRIBE.get()
        if not self.sent_describe:
            logger.info("kv checksum: sent line without describe")
        # Set by decode when SGLANG_KV_CHECKSUM_MATCHED_LOG is on.
        self.matched_log: Optional[KvMatchedLog] = None
        # Set by prefill and decode when SGLANG_KV_CHECKSUM_OBS_DIR is on.
        self.obs: Optional[KvChecksumObs] = None

    def state_indices_for_request(
        self, scheduler, req: Req, seq_len: int, start_idx: int = 0
    ):
        obs = self.obs
        if obs is None:
            return self._state_indices_for_request(scheduler, req, seq_len, start_idx)
        t0 = obs.clock()
        result = self._state_indices_for_request(
            scheduler, req, seq_len, start_idx, observe=True
        )
        obs.begin(t0, obs.clock())
        return result

    def _state_indices_for_request(
        self,
        scheduler,
        req: Req,
        seq_len: int,
        start_idx: int,
        observe: bool = False,
    ):
        if not self.per_state_indices:
            return state_indices_for_request(
                scheduler, req, seq_len, start_idx=start_idx
            )
        return per_state_indices_for_request(
            scheduler,
            req,
            seq_len,
            start_idx,
            self._state_types,
            self._device,
            self.async_tail_h2d,
            observe,
        )

    def _per_state_items(
        self, kv_page_indices_gpu: torch.Tensor, state_indices: List[StateIndices]
    ) -> List[tuple[str, int, int, torch.Tensor]]:
        """(kind, base pointer, bytes per index, indices) in digest order."""
        items = [
            ("kv", ptr, item_len, kv_page_indices_gpu)
            for ptr, item_len in zip(self._kv_data_ptrs, self._kv_item_lens)
        ]
        assert len(state_indices) == len(self._state_groups)
        for (ptrs, lens), state in zip(self._state_groups, state_indices):
            for ptr, item_len in zip(ptrs, lens):
                if item_len == 0:
                    continue
                items.append(
                    (state.kind, ptr, item_len // state.slots_per_item, state.indices)
                )
        return items

    def describe(
        self,
        kv_page_indices_gpu: torch.Tensor,
        state_indices: List[StateIndices],
        kv_sum: Optional[Tuple[int, int]] = None,
    ) -> str:
        """Bytes read and digest per buffer kind, to tell which buffer differs.
        kv_sum, (Adler-32, bytes), replaces reading the general KV."""
        items = self._per_state_items(kv_page_indices_gpu, state_indices)
        parts = []
        for kind in dict.fromkeys(item[0] for item in items):
            if kind == "kv" and kv_sum is not None:
                parts.append(f"kv:bytes={kv_sum[1]},digest={kv_sum[0]:#x}")
                continue
            mine = [item for item in items if item[0] == kind]
            nbytes = sum(stride * indices.numel() for _, _, stride, indices in mine)
            digest = adler32_strided_checksum(
                [item[1] for item in mine],
                [item[2] for item in mine],
                [item[3] for item in mine],
            )
            parts.append(f"{kind}:bytes={nbytes},digest={digest:#x}")
        return " ".join(parts)

    def sent_summary(
        self,
        kv_page_indices_gpu: torch.Tensor,
        state_indices: List[StateIndices],
        kv_sum: Optional[Tuple[int, int]] = None,
    ) -> str:
        """The per-buffer part of prefill's `KV checksum sent` line. Without
        describe it keeps only what needs no read: the general KV's sum when
        the chunks gave one."""
        if self.sent_describe:
            return self.describe(kv_page_indices_gpu, state_indices, kv_sum)
        if kv_sum is None:
            return ""
        return f"kv:bytes={kv_sum[1]},digest={kv_sum[0]:#x}"

    def record_chunk(
        self,
        req: Req,
        start: int,
        end: int,
        kv_indices: torch.Tensor,
        page_size: int,
        wait_event=None,
    ) -> None:
        """Sums the general KV of tokens [start, end) at kv_indices, the pages
        prefill hands the sender for them: the request holds them now, and
        their writes are done (an early send's prefix is still being written
        on the forward stream until wait_event)."""
        if wait_event is not None:
            torch.cuda.current_stream().wait_event(wait_event)
        page_ids = _to_page_indices_gpu(kv_indices, page_size)
        sums = [
            (
                adler32_strided_checksum([ptr], [item_len], [page_ids]),
                item_len * page_ids.numel(),
            )
            for ptr, item_len in zip(self._kv_data_ptrs, self._kv_item_lens)
        ]
        chunks = getattr(req, "kv_checksum_chunks", None)
        if chunks is None:
            chunks = req.kv_checksum_chunks = []
        chunks.append(KvChunkSums(start, end, sums))

    def kv_sum_of_chunks(
        self, chunks: Sequence[KvChunkSums], start: int, end: int
    ) -> Tuple[int, int]:
        """(Adler-32, bytes) of the general KV in compute's order (each buffer
        over all pages, buffers in kv_args order) from the recorded chunks.
        Chunks that do not tile [start, end) are logged and summed as they
        are, so a chunk never handed to the sender cannot match decode."""
        covered = start
        for chunk in chunks:
            if chunk.start != covered:
                break
            covered = chunk.end
        if covered != end or len(chunks) != len({c.start for c in chunks}):
            logger.warning(
                "KV checksum chunks %s do not tile %d:%d",
                ",".join(f"{c.start}:{c.end}" for c in chunks) or "-",
                start,
                end,
            )
        digest, nbytes = 1, 0
        for i in range(len(self._kv_data_ptrs)):
            for chunk in chunks:
                value, length = chunk.sums[i]
                digest = adler32_combine(digest, value, length)
                nbytes += length
        return digest, nbytes

    def compute_with_kv_sum(
        self,
        kv_sum: Tuple[int, int],
        state_indices_gpu: Optional[torch.Tensor] | List[StateIndices] = None,
    ) -> int:
        """compute(), with the general KV given as kv_sum."""
        return self._stamped(self._compute_with_kv_sum(kv_sum, state_indices_gpu))

    def _stamped(self, digest: int) -> int:
        if self.obs is not None:
            self.obs.end(digest)
        return digest

    def _compute_with_kv_sum(
        self,
        kv_sum: Tuple[int, int],
        state_indices_gpu: Optional[torch.Tensor] | List[StateIndices] = None,
    ) -> int:
        if self.per_state_indices:
            items = [
                item[1:]
                for item in self._per_state_items(
                    torch.empty(0, dtype=torch.int64), state_indices_gpu
                )
                if item[0] != "kv"
            ]
        elif self._state_data_ptrs:
            items = list(
                zip(
                    self._state_data_ptrs,
                    self._state_item_lens,
                    self._state_buffer_indices(state_indices_gpu),
                )
            )
        else:
            items = []
        state_bytes = sum(stride * indices.numel() for _, stride, indices in items)
        state = (
            adler32_strided_checksum(
                [item[0] for item in items],
                [item[1] for item in items],
                [item[2] for item in items],
            )
            if items
            else 1
        )
        return adler32_combine(kv_sum[0], state, state_bytes)

    @classmethod
    def for_kv_args(cls, kv_args, device: torch.device) -> KvChecksumComputer:
        """Leaves out a DFLASH draft KV ring's two entries (rows and floor): they
        are addressed per position, not by the request's state slots."""
        keep = list(range(len(kv_args.state_types)))
        if StateType.DRAFT_RING in kv_args.state_types:
            ring = kv_args.state_types.index(StateType.DRAFT_RING)
            keep = [i for i in keep if i not in (ring, ring + 1)]
        return cls(
            device=device,
            kv_data_ptrs=kv_args.kv_data_ptrs,
            kv_item_lens=kv_args.kv_item_lens,
            state_data_ptrs=[kv_args.state_data_ptrs[i] for i in keep],
            state_item_lens=[kv_args.state_item_lens[i] for i in keep],
            state_types=[kv_args.state_types[i] for i in keep],
        )

    def compute(
        self,
        kv_page_indices_gpu: torch.Tensor,
        state_indices_gpu: Union[
            None, torch.Tensor, Sequence[torch.Tensor], List[StateIndices]
        ] = None,
    ) -> int:
        """``state_indices_gpu`` is one tensor for every state buffer, or one
        per state entry (`state_indices_for_request`), or with
        SGLANG_KV_CHECKSUM_PER_STATE_INDICES one StateIndices per entry."""
        return self._stamped(self._compute(kv_page_indices_gpu, state_indices_gpu))

    def _compute(
        self,
        kv_page_indices_gpu: torch.Tensor,
        state_indices_gpu: Union[
            None, torch.Tensor, Sequence[torch.Tensor], List[StateIndices]
        ] = None,
    ) -> int:
        assert kv_page_indices_gpu.is_cuda and kv_page_indices_gpu.is_contiguous()
        if self.per_state_indices:
            items = self._per_state_items(kv_page_indices_gpu, state_indices_gpu)
            for _, _, _, indices in items:
                assert indices.is_cuda and indices.is_contiguous()
            return adler32_strided_checksum(
                [item[1] for item in items],
                [item[2] for item in items],
                [item[3] for item in items],
            )
        all_ptrs = list(self._kv_data_ptrs)
        all_lens = list(self._kv_item_lens)
        all_indices: List[torch.Tensor] = [kv_page_indices_gpu] * len(
            self._kv_data_ptrs
        )
        if self._state_data_ptrs:
            for indices in self._state_buffer_indices(state_indices_gpu):
                assert indices.is_cuda and indices.is_contiguous()
                all_indices.append(indices)
            all_ptrs += self._state_data_ptrs
            all_lens += self._state_item_lens
        return adler32_strided_checksum(all_ptrs, all_lens, all_indices)

    def _state_buffer_indices(self, state_indices_gpu) -> List[torch.Tensor]:
        """The indices of each flattened state buffer: one tensor shared by
        every buffer, or one per state entry."""
        assert state_indices_gpu is not None
        if isinstance(state_indices_gpu, torch.Tensor):
            per_entry = [state_indices_gpu] * len(self._state_entry_sizes)
        else:
            per_entry = list(state_indices_gpu)
            assert len(per_entry) == len(self._state_entry_sizes)
        result: List[torch.Tensor] = []
        for indices, size in zip(per_entry, self._state_entry_sizes):
            result += [indices] * size
        return result


# --- Opt-in request observation (SGLANG_KV_CHECKSUM_OBS_DIR) ------------------

_OBS_MODES = ("time", "paths")


class _CudaBytes:
    """A device byte range as an object torch.as_tensor reads without copying."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 2,
        }


def _byte_view(ptr: int, nbytes: int, device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return torch.frombuffer(
            (ctypes.c_ubyte * nbytes).from_address(ptr), dtype=torch.uint8
        )
    return torch.as_tensor(_CudaBytes(ptr, nbytes), device=device)


class _ObsProbe:
    """One request's clock readings: t0 before its state indices are built, t1
    after, t2 once its digest is a Python int."""

    __slots__ = ("t0", "t1", "t2", "digest")

    def __init__(self, t0: int, t1: int):
        self.t0, self.t1 = t0, t1
        self.t2: Optional[int] = None
        self.digest: Optional[int] = None


def _items_summary(items) -> List[dict]:
    """Per kind, in digest order: bytes read and a hash of what addresses them
    (each buffer's pointer, stride and indices)."""
    kinds = []
    for kind in dict.fromkeys(item[0] for item in items):
        digest = hashlib.sha256()
        total = count = 0
        first = last = None
        for _, ptr, stride, indices in (i for i in items if i[0] == kind):
            ids = indices.to("cpu", torch.int64).reshape(-1).tolist()
            digest.update(struct.pack("<qq", int(ptr), int(stride)))
            digest.update(struct.pack(f"<{len(ids)}q", *ids))
            total += stride * len(ids)
            count += len(ids)
            if ids:
                first = ids[0] if first is None else first
                last = ids[-1]
        kinds.append(
            {
                "kind": kind,
                "bytes": total,
                "indices_sha": digest.hexdigest()[:16],
                "first": first,
                "last": last,
                "n": count,
            }
        )
    return kinds


class KvChecksumObs:
    """Per request, one JSON line in `<dir>/<role>-tp<rank>.jsonl` saying how
    long the checksum's CPU work took: `prep_ns` for building the state indices
    (the DSA tail's slot ids reach the GPU here) and `digest_ns` until the
    digest is a Python int. The `time` mode adds no GPU work, copy or
    synchronization. The `paths` mode, after the digest, builds the tail ids
    the other way too and compares; it synchronizes, so its timings are not for
    comparing performance.

    A request's life: `computer.state_indices_for_request` (begin),
    `computer.compute*` (end), then `snapshot` and `write`."""

    def __init__(
        self,
        directory: str,
        mode: str,
        role: str,
        tp_rank: int,
        tp_size: int,
        device: torch.device,
        async_tail_h2d: bool,
        corrupt: Optional[Tuple[int, int]] = None,
        clock=time.monotonic_ns,
    ):
        assert mode in _OBS_MODES
        self.clock = clock
        self._mode = mode
        self._device = torch.device(device)
        self._async_tail_h2d = async_tail_h2d
        self._tp_rank = int(tp_rank)
        self._corrupt = corrupt
        self._tail_checks = 0
        self._probe: Optional[_ObsProbe] = None
        self._injected: Optional[dict] = None
        self._slot_owner: Dict[int, str] = {}
        self._file = None
        pin_available = bool(device_utils.is_pin_memory_available(self._device))
        self._wall_ns, self._mono_ns = time.time_ns(), clock()
        try:
            os.makedirs(directory, exist_ok=True)
            self._file = open(
                os.path.join(directory, f"{role}-tp{tp_rank}.jsonl"),
                "a",
                encoding="utf-8",
            )
        except OSError as e:
            logger.warning("kv checksum obs: cannot open under %s: %s", directory, e)
        self._write(
            {
                "kind": "meta",
                "role": role,
                "tp_rank": self._tp_rank,
                "tp_size": int(tp_size),
                "pid": os.getpid(),
                "host": socket.gethostname(),
                "mode": mode,
                "async_tail_h2d": async_tail_h2d,
                "pin_available": pin_available,
                "clock": "CLOCK_MONOTONIC",
                "t": self._utc(self._mono_ns),
                "mono_ns": self._mono_ns,
                "commit": os.environ.get("SGLANG_GIT_COMMIT") or None,
            }
        )
        logger.info(
            "kv checksum obs: dir=%s mode=%s pin_available=%s",
            directory,
            mode,
            pin_available,
        )

    @classmethod
    def from_env(
        cls,
        computer: KvChecksumComputer,
        role: str,
        tp_rank: int,
        tp_size: int,
    ) -> Optional[KvChecksumObs]:
        directory = envs.SGLANG_KV_CHECKSUM_OBS_DIR.get()
        if not directory:
            return None
        if not computer.per_state_indices:
            logger.info("kv checksum obs: needs per-state indices")
            return None
        mode = envs.SGLANG_KV_CHECKSUM_OBS_MODE.get()
        if mode not in _OBS_MODES:
            logger.warning("kv checksum obs: unknown mode %r, off", mode)
            return None
        corrupt = None
        spec = envs.SGLANG_KV_CHECKSUM_OBS_CORRUPT.get()
        if spec and role == "decode":
            if mode != "paths":
                logger.info("kv checksum obs: corrupt ignored outside paths mode")
            else:
                try:
                    rank, nth = (int(v) for v in spec.split(":"))
                    corrupt = (rank, nth)
                except ValueError:
                    logger.warning("kv checksum obs: bad corrupt %r, ignored", spec)
        return cls(
            directory,
            mode,
            role,
            tp_rank,
            tp_size,
            computer._device,
            computer.async_tail_h2d,
            corrupt,
        )

    def _utc(self, mono_ns: int) -> str:
        wall_ns = self._wall_ns + (mono_ns - self._mono_ns)
        return datetime.fromtimestamp(wall_ns / 1e9, timezone.utc).isoformat(
            timespec="microseconds"
        )

    def _write(self, row: dict) -> None:
        if self._file is None:
            return
        try:
            self._file.write(json.dumps(row, separators=(",", ":")) + "\n")
            self._file.flush()
        except (OSError, ValueError) as e:
            logger.warning("kv checksum obs: write failed, recording stops: %s", e)
            self._file = None

    def begin(self, t0: int, t1: int) -> None:
        self._probe = _ObsProbe(t0, t1)

    def end(self, digest: int) -> None:
        probe = self._probe
        if probe is not None and probe.t2 is None:
            probe.t2, probe.digest = self.clock(), digest

    def maybe_corrupt(self, computer: KvChecksumComputer, state_indices) -> None:
        """Decode, `paths` mode: on this rank's n-th checked request with live
        tail slots, flip one bit of the first tail slot's first byte, before the
        digest reads it."""
        if self._corrupt is None or self._corrupt[0] != self._tp_rank:
            return
        tail = next((s for s in state_indices if s.kind == "dsa_tail"), None)
        if tail is None or tail.indices.numel() == 0:
            return
        self._tail_checks += 1
        if self._tail_checks != self._corrupt[1]:
            return
        items = computer._per_state_items(
            torch.empty(0, dtype=torch.int64), state_indices
        )
        _, ptr, stride, indices = next(i for i in items if i[0] == "dsa_tail")
        slot = int(indices[0])
        offset = slot * stride
        _byte_view(ptr + offset, 1, self._device).bitwise_xor_(1)
        self._injected = {"kind": "dsa_tail", "slot": slot, "byte_offset": offset}

    def snapshot(
        self,
        computer: KvChecksumComputer,
        scheduler,
        req: Req,
        seq_len: int,
        start_idx: int,
        page_indices_gpu: torch.Tensor,
        state_indices: List[StateIndices],
        kv_sum: Optional[Tuple[int, int]] = None,
    ) -> Optional[dict]:
        """The request's line, once its digest is known; the `paths` mode's
        extra work is here, after the clock stopped."""
        probe, self._probe = self._probe, None
        injected, self._injected = self._injected, None
        if probe is None or probe.t2 is None:
            return None
        items = computer._per_state_items(page_indices_gpu, state_indices)
        tail = next((s for s in state_indices if s.kind == "dsa_tail"), None)
        row = {
            "kind": "req",
            "rid": req.rid,
            "bootstrap_room": req.bootstrap_room,
            "seq_len": seq_len,
            "start_idx": start_idx,
            "kv_pages": int(page_indices_gpu.numel()),
            "tail_slots": int(tail.indices.numel()) if tail else 0,
            "tail_ring": tail.slots_per_item if tail else None,
            "state_bytes": sum(
                stride * indices.numel()
                for kind, _, stride, indices in items
                if kind != "kv"
            ),
            "kv_sum": kv_sum is not None,
            "path": tail.path if tail else None,
            "pinned": tail.pinned if tail else None,
            "prep_ns": probe.t1 - probe.t0,
            "digest_ns": probe.t2 - probe.t1,
            "total_ns": probe.t2 - probe.t0,
            "t0_mono_ns": probe.t0,
            "t": self._utc(probe.t2),
            "verdict": None,
        }
        if self._mode == "paths":
            row.update(
                self._compare_paths(
                    computer,
                    scheduler,
                    req,
                    seq_len,
                    start_idx,
                    page_indices_gpu,
                    state_indices,
                    kv_sum,
                    probe.digest,
                    items,
                )
            )
        if injected is not None:
            row["injected"] = injected
        return row

    def _compare_paths(
        self,
        computer,
        scheduler,
        req,
        seq_len,
        start_idx,
        page_indices_gpu,
        state_indices,
        kv_sum,
        digest_main,
        items,
    ) -> dict:
        tail = next((s for s in state_indices if s.kind == "dsa_tail"), None)
        if tail is None:
            return {"case": "tail_empty", "slot_reused": False}
        pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
        descriptor = get_dsa_tail_state_indices(pool, int(req.kv.req_pool_idx), seq_len)
        slot_ids = dsa_tail_slot_indices(descriptor)
        if self._async_tail_h2d:
            other = torch.tensor(slot_ids, dtype=torch.int64, device=self._device)
        else:
            other = async_h2d(slot_ids, dtype=torch.int64, device=self._device)
        other_state = [
            s._replace(indices=other) if s is tail else s for s in state_indices
        ]
        if kv_sum is not None:
            digest_other = computer._compute_with_kv_sum(kv_sum, other_state)
        else:
            digest_other = computer._compute(page_indices_gpu, other_state)
        page_size = scheduler.token_to_kv_pool_allocator.page_size
        if not slot_ids:
            case = "tail_empty"
        elif descriptor[4] > 0:
            case = "tail_wrap"
        elif start_idx > 0 and seq_len % page_size != 0:
            case = "last_partial_page"
        else:
            case = "tail_partial"
        rid = str(req.rid)
        reused = any(self._slot_owner.get(slot, rid) != rid for slot in slot_ids)
        self._slot_owner.update(dict.fromkeys(slot_ids, rid))
        return {
            "paths": {
                "equal_indices": tail.indices.dtype == other.dtype
                and torch.equal(tail.indices.cpu(), other.cpu()),
                "dtype": [str(tail.indices.dtype), str(other.dtype)],
                "digest_main": digest_main,
                "digest_other": digest_other,
                "equal_digest": digest_main == digest_other,
                "kinds": _items_summary(items),
            },
            "case": case,
            "slot_reused": reused,
        }

    def write(self, row: Optional[dict], verdict: Optional[str] = None) -> None:
        if row is not None:
            row["verdict"] = verdict
            self._write(row)


# --- Opt-in chunk diagnostics (SGLANG_KV_CHECKSUM_CHUNK_DIAG) ---------------
#
# Three log lines describe the general KV of one logical page range, so a
# checksum mismatch can be placed: the Mooncake worker right before it copies
# a chunk ("worker"), prefill's last chunk re-reading every chunk at the page
# list the request holds then ("final"), and decode before its first forward
# ("decode"). Decode never learns prefill's chunk boundaries, so digests are
# reported per fixed cell of pages counted from the first page the transfer
# sends (CELL_TOKENS tokens, at least one page), and are sums mod 2**32 over
# rows: a cell split between two chunks is the sum of the two chunks' values
# for that cell. A row is one token of one KV buffer; each is hashed with its
# buffer and logical position, so moving a page changes the digest. Main-model and draft buffers, and the
# rows a range holds versus the unused rows of its last page, are summed apart.
# A failure inside the diagnostic is logged and never reaches the request.

_MASK32 = (1 << 32) - 1


def _signed64(value: int) -> int:
    value &= (1 << 64) - 1
    return value - (1 << 64) if value >= 1 << 63 else value


_MIX1 = _signed64(0xBF58476D1CE4E5B9)
_MIX2 = _signed64(0x94D049BB133111EB)
_SALT_BUFFER = _signed64(0x9E3779B97F4A7C15)
_SALT_POSITION = _signed64(0xC2B2AE3D27D4EB4F)


def _shr(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Logical right shift of int64 values."""
    return (x >> bits) & ((1 << (64 - bits)) - 1)


def _mix64(x: torch.Tensor) -> torch.Tensor:
    """splitmix64 finalizer, wrapping int64 arithmetic."""
    x = x ^ _shr(x, 30)
    x = x * _MIX1
    x = x ^ _shr(x, 27)
    x = x * _MIX2
    return x ^ _shr(x, 31)


class _DeviceBytes:
    """Exposes a registered device buffer to torch.as_tensor without a copy."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


def _byte_rows(
    ptr: int, nbytes: int, item_len: int, device: torch.device
) -> torch.Tensor:
    """The buffer at ptr as uint8 [items, item_len]."""
    if device.type == "cuda":
        flat = torch.as_tensor(_DeviceBytes(ptr, nbytes))
    else:
        flat = torch.frombuffer(
            (ctypes.c_uint8 * nbytes).from_address(ptr), dtype=torch.uint8
        )
    return flat[: nbytes // item_len * item_len].view(-1, item_len)


def pages_hash(page_ids: Sequence[int] | torch.Tensor, rel_page_start: int) -> int:
    """Order-sensitive hash of a page id list, computed on CPU."""
    ids = torch.as_tensor(page_ids, dtype=torch.int64).cpu().reshape(-1)
    positions = torch.arange(
        rel_page_start, rel_page_start + ids.numel(), dtype=torch.int64
    )
    return int(_mix64(ids + positions * _SALT_POSITION).sum().item()) & _MASK32


class RangeDigest(NamedTuple):
    rows: int
    unused_rows: int
    # group ("main" | "draft") -> cell -> digest, for held and unused rows.
    held: Dict[str, Dict[int, int]]
    unused: Dict[str, Dict[int, int]]

    def format(self) -> str:
        def cells(values: Dict[int, int]) -> str:
            return (
                ",".join(f"{c}:{v:08x}" for c, v in sorted(values.items())) or "-"
            )

        parts = [f"rows={self.rows}/{self.unused_rows}"]
        for group in self.held:
            parts.append(f"{group}={cells(self.held[group])}")
            parts.append(f"{group}_unused={cells(self.unused[group])}")
        return " ".join(parts)


class KvMatchedLog:
    """Decode: one line per request whose comparison matched on this rank
    and, by the drop-set collective, on every peer rank. `check` numbers the
    verification calls; every TP rank makes the same calls, since each joins
    that collective, so the four lines of one transfer share it and lines of
    another verification of the same room do not."""

    def __init__(self, rank: int):
        self._rank = int(rank)
        self._check = 0
        logger.info("kv checksum: matched log rank=%d", self._rank)

    @classmethod
    def from_kv_args(cls, kv_args) -> Optional[KvMatchedLog]:
        if not envs.SGLANG_KV_CHECKSUM_MATCHED_LOG.get():
            return None
        return cls(rank=kv_args.engine_rank)

    def log(
        self,
        reqs: Sequence[Req],
        matched: Sequence[bool],
        mismatched_any_rank: Sequence[int],
    ) -> None:
        """Called once per verification call, after the collective.
        matched: this rank compared and the digests were equal."""
        self._check += 1
        for req, ok, bad in zip(reqs, matched, mismatched_any_rank):
            if ok and not bad:
                logger.info(
                    "KV checksum matched req=%s bootstrap_room=%s check=%d rank=%d",
                    req.rid,
                    req.bootstrap_room,
                    self._check,
                    self._rank,
                )


class KvChunkDiag:
    CELL_TOKENS = 4096
    BATCH_TOKENS = 4096

    def __init__(
        self,
        device: torch.device,
        rank: int,
        page_size: int,
        kv_data_ptrs: Sequence[int],
        kv_data_lens: Sequence[int],
        kv_item_lens: Sequence[int],
        num_draft_entries: int,
    ):
        self._device = torch.device(device)
        self._rank = int(rank)
        self._page_size = int(page_size)
        self._cell_pages = max(1, self.CELL_TOKENS // self._page_size)
        self._batch_pages = max(1, self.BATCH_TOKENS // self._page_size)
        num_main = len(kv_data_ptrs) - int(num_draft_entries)
        self._groups = ["main"] + (["draft"] if num_draft_entries else [])
        # (salt from the buffer's ordinal in kv_args, group, uint8 [pages, item_len])
        self._buffers: List[Tuple[int, str, torch.Tensor]] = []
        for i, (ptr, nbytes, item_len) in enumerate(
            zip(kv_data_ptrs, kv_data_lens, kv_item_lens)
        ):
            if not item_len or not nbytes:
                continue
            assert item_len % self._page_size == 0, (item_len, self._page_size)
            self._buffers.append(
                (
                    _signed64((i + 1) * _SALT_BUFFER),
                    "draft" if i >= num_main else "main",
                    _byte_rows(int(ptr), int(nbytes), int(item_len), self._device),
                )
            )
        self._weights: Dict[int, torch.Tensor] = {}
        self._worker_seq: Dict[int, int] = {}
        self._worker_lock = threading.Lock()
        self._stream = (
            torch.cuda.Stream(self._device) if self._device.type == "cuda" else None
        )
        logger.info(
            "kv checksum: chunk diag cell_pages=%d rank=%d buffers=%d draft=%d",
            self._cell_pages,
            self._rank,
            len(self._buffers),
            num_draft_entries,
        )

    @classmethod
    def from_kv_args(cls, kv_args, device, page_size: int) -> Optional["KvChunkDiag"]:
        if not envs.SGLANG_KV_CHECKSUM_CHUNK_DIAG.get():
            return None
        return cls(
            device=device,
            rank=kv_args.engine_rank,
            page_size=page_size,
            kv_data_ptrs=kv_args.kv_data_ptrs,
            kv_data_lens=kv_args.kv_data_lens,
            kv_item_lens=kv_args.kv_item_lens,
            num_draft_entries=getattr(kv_args, "num_draft_entries", 0) or 0,
        )

    def _word_weights(self, words: int) -> torch.Tensor:
        weights = self._weights.get(words)
        if weights is None:
            weights = _mix64(torch.arange(1, words + 1, dtype=torch.int64))
            weights = weights.to(self._device)
            if self._stream is not None:
                # Shared by the worker's side stream and the scheduler's stream.
                torch.cuda.current_stream(self._device).synchronize()
            self._weights[words] = weights
        return weights

    def digest(
        self, page_ids: torch.Tensor, rel_page_start: int, rows: int
    ) -> RangeDigest:
        """Digests of the pages page_ids names, which hold logical pages
        [rel_page_start, rel_page_start + len) of the transfer; the first
        `rows` tokens of the range are held, the rest unused."""
        ps = self._page_size
        page_ids = page_ids.to(device=self._device, dtype=torch.int64).reshape(-1)
        num_pages = page_ids.numel()
        rows = min(int(rows), num_pages * ps)
        held = {g: {} for g in self._groups}
        unused = {g: {} for g in self._groups}
        if num_pages == 0:
            return RangeDigest(0, 0, held, unused)
        first_cell = rel_page_start // self._cell_pages
        num_cells = (
            rel_page_start + num_pages - 1
        ) // self._cell_pages - first_cell + 1
        # Per group, [cells * 2]: held rows at 2c, unused rows at 2c + 1.
        sums = {
            g: torch.zeros(num_cells * 2, dtype=torch.int64, device=self._device)
            for g in self._groups
        }
        counts = torch.zeros(num_cells * 2, dtype=torch.int64, device=self._device)
        row_in_page = torch.arange(ps, dtype=torch.int64, device=self._device)
        for start in range(0, num_pages, self._batch_pages):
            ids = page_ids[start : start + self._batch_pages]
            local = torch.arange(
                start, start + ids.numel(), dtype=torch.int64, device=self._device
            )
            token = local[:, None] * ps + row_in_page[None, :]
            position = token + rel_page_start * ps
            cell = (local + rel_page_start) // self._cell_pages - first_cell
            key = (cell[:, None] * 2 + (token >= rows).to(torch.int64)).reshape(-1)
            counts.index_add_(0, key, torch.ones_like(key))
            for salt, group, buf in self._buffers:
                data = buf.index_select(0, ids).view(ids.numel(), ps, -1)
                if data.shape[-1] % 4 == 0:
                    data = data.view(torch.int32)
                words = data.to(torch.int64)
                row = (words * self._word_weights(words.shape[-1])).sum(-1)
                row = _mix64(row + salt + position * _SALT_POSITION)
                sums[group].index_add_(0, key, row.reshape(-1))
        present = counts.tolist()
        for group, values in sums.items():
            for i, value in enumerate(values.tolist()):
                if present[i]:
                    cell, is_unused = divmod(i, 2)
                    target = unused if is_unused else held
                    target[group][cell + first_cell] = value & _MASK32
        return RangeDigest(rows, num_pages * ps - rows, held, unused)

    def _run(self, fn):
        if self._stream is None:
            return fn()
        with torch.cuda.device(self._device), torch.cuda.stream(self._stream):
            return fn()

    @staticmethod
    def _guarded(point: str, fn) -> None:
        try:
            fn()
        except Exception as e:  # never fail a request or the sender thread
            logger.warning("KV diag %s failed: %r", point, e)

    # Mooncake transfer worker, after the chunk's events, before its copies.
    def log_worker(
        self,
        room: int,
        index_slice,
        page_ids,
        num_kv_tokens: Optional[int],
        is_last_chunk: bool,
    ) -> None:
        self._guarded(
            "worker",
            lambda: self._log_worker(
                room, index_slice, page_ids, num_kv_tokens, is_last_chunk
            ),
        )

    def _log_worker(
        self, room, index_slice, page_ids, num_kv_tokens, is_last_chunk
    ) -> None:
        # A slice, except under KV sharding (an index array): its first page.
        if isinstance(index_slice, slice):
            rel_page_start = index_slice.start or 0
        else:
            rel_page_start = int(index_slice[0]) if len(index_slice) else 0
        with self._worker_lock:
            seq = self._worker_seq.pop(room, 0)
            if not is_last_chunk:
                self._worker_seq[room] = seq + 1
        ids = torch.as_tensor(page_ids, dtype=torch.int64).reshape(-1)
        rows = ids.numel() * self._page_size if num_kv_tokens is None else num_kv_tokens
        digest = self._run(lambda: self.digest(ids, rel_page_start, rows))
        logger.info(
            "KV diag worker room=%s rank=%d chunk=%d pages=%d:%d pages_hash=%08x %s",
            room,
            self._rank,
            seq,
            rel_page_start,
            rel_page_start + ids.numel(),
            pages_hash(ids, rel_page_start),
            digest.format(),
        )

    # Prefill: each page list the scheduler handed to the sender.
    def record_sent(
        self, req: Req, seg_start: int, seg_end: int, kv_indices: torch.Tensor
    ) -> None:
        self._guarded(
            "record", lambda: self._record_sent(req, seg_start, seg_end, kv_indices)
        )

    def _record_sent(self, req, seg_start, seg_end, kv_indices) -> None:
        sent = getattr(req, "kv_diag_sent", None)
        if sent is None:
            sent = req.kv_diag_sent = []
        page_ids = _to_page_indices_gpu(kv_indices, self._page_size).clone()
        sent.append((seg_start, seg_end, page_ids))

    # Prefill's last chunk: every recorded chunk at the page list held now.
    def log_final(self, scheduler, req: Req) -> None:
        sent = getattr(req, "kv_diag_sent", None) or []
        req.kv_diag_sent = None
        self._guarded("final", lambda: self._log_final(scheduler, req, sent))

    def _log_final(self, scheduler, req: Req, sent) -> None:
        rel_page_start = 0
        for seq, (seg_start, seg_end, sent_ids) in enumerate(sent):
            raw = scheduler.req_to_token_pool.req_to_token[
                req.kv.req_pool_idx, seg_start:seg_end
            ]
            current = _to_page_indices_gpu(
                scheduler.token_to_kv_pool_allocator.translate_kv_indices_for_transfer(
                    raw
                ),
                self._page_size,
            )
            if current.numel() == sent_ids.numel():
                changed = int((current != sent_ids).sum().item())
            else:
                changed = max(current.numel(), sent_ids.numel())
            digest = self.digest(current, rel_page_start, seg_end - seg_start)
            logger.info(
                "KV diag final room=%s rank=%d chunk=%d pages=%d:%d "
                "pages_hash=%08x sent_pages_hash=%08x pages_same=%d "
                "changed_pages=%d %s",
                req.bootstrap_room,
                self._rank,
                seq,
                rel_page_start,
                rel_page_start + sent_ids.numel(),
                pages_hash(current, rel_page_start),
                pages_hash(sent_ids, rel_page_start),
                int(changed == 0),
                changed,
                digest.format(),
            )
            rel_page_start += sent_ids.numel()

    # Decode, before the first forward: the whole range it received.
    def log_decode(self, req: Req, page_ids: torch.Tensor, rows: int) -> None:
        self._guarded("decode", lambda: self._log_decode(req, page_ids, rows))

    def _log_decode(self, req: Req, page_ids: torch.Tensor, rows: int) -> None:
        digest = self.digest(page_ids, 0, rows)
        logger.info(
            "KV diag decode room=%s rank=%d pages=0:%d %s",
            req.bootstrap_room,
            self._rank,
            page_ids.numel(),
            digest.format(),
        )
