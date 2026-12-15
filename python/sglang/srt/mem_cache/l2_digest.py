"""Byte digests of HiCache pages across the GPU <-> host round trip.

When HiCache backs a page up to host memory, this module digests every device
buffer the model reads for that page; when the page is loaded back, it digests
the same buffers at the new device rows and compares. KV, index-K and recurrent
state are copied byte for byte, so a correct round trip gives equal digests.

The buffers come from the device pools themselves (the entries a PD peer
registers: ``get_contiguous_buf_infos`` and the static state entries), not from
the host pool list. A device buffer that the host side forgets to back up or
restore therefore shows up as a mismatch instead of passing unseen.

Off by default. ``SGLANG_HICACHE_L2_DIGEST_SAMPLE`` (0 to 1) sets the share of
tree nodes whose backup is digested; a load-back verifies exactly the pages
whose backup was digested. Results reach the CPU through pinned memory and are
compared on a later call, so neither the forward nor the scheduler waits.

Environment (read once when a controller first backs up or loads):
- ``SGLANG_HICACHE_L2_DIGEST_SAMPLE``: 0 (off), 1 (every node), or a share.
- ``SGLANG_HICACHE_L2_DIGEST_ACTION``: ``log`` (default). ``fail`` is reserved
  for discarding the copies and failing the request; it is not implemented yet
  and runs as ``log``.
- ``SGLANG_HICACHE_L2_DIGEST_ENGINE``: ``jit`` (default on CUDA, the Adler-32
  kernel of the PD KV checksum) or ``host`` (reads every item back to the CPU;
  slow and synchronizing, for debugging only).
- ``SGLANG_HICACHE_L2_DIGEST_LOG_DETAIL``: mismatches logged in full (10).
- ``SGLANG_HICACHE_L2_DIGEST_LOG_BACKUPS``: backed-up pages whose digests are
  logged, to compare ranks (0).
- ``SGLANG_HICACHE_L2_DIGEST_LOG_INTERVAL``: seconds between summaries (30).
- ``SGLANG_HICACHE_L2_DIGEST_SEED``: node sampling seed (0).
- ``SGLANG_HICACHE_L2_DIGEST_SPLIT_LAYERS``: 1 digests every layer of every
  buffer on its own, so a mismatch names the layer (diagnosis; slower).
- ``SGLANG_HICACHE_L2_DIGEST_CHUNK_BYTES``: the longest run one kernel thread
  reads (16384); larger items are split, which leaves the digest unchanged.
- ``SGLANG_HICACHE_L2_DIGEST_INJECT``: test only, ``<group>:<mode>:<rate>``.
  After a load-back, before the digest, damages the verified pages of buffer
  group ``<group>`` (``kv``, ``index_k``, ``mamba``, ...; a prefix matches its
  ``:field`` and ``#chunk`` groups) at the given share: ``flip`` changes one
  byte of the group's first non-empty item, ``zero`` clears every item of the
  group for that page (the page as if the buffer had not been restored).
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import logging
import os
import threading
import time
import weakref
import zlib
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

logger = logging.getLogger(__name__)

ENV_SAMPLE = "SGLANG_HICACHE_L2_DIGEST_SAMPLE"
ENV_ACTION = "SGLANG_HICACHE_L2_DIGEST_ACTION"
ENV_ENGINE = "SGLANG_HICACHE_L2_DIGEST_ENGINE"
ENV_LOG_DETAIL = "SGLANG_HICACHE_L2_DIGEST_LOG_DETAIL"
ENV_LOG_BACKUPS = "SGLANG_HICACHE_L2_DIGEST_LOG_BACKUPS"
ENV_LOG_INTERVAL = "SGLANG_HICACHE_L2_DIGEST_LOG_INTERVAL"
ENV_SEED = "SGLANG_HICACHE_L2_DIGEST_SEED"
ENV_INJECT = "SGLANG_HICACHE_L2_DIGEST_INJECT"
ENV_SPLIT_LAYERS = "SGLANG_HICACHE_L2_DIGEST_SPLIT_LAYERS"
ENV_CHUNK_BYTES = "SGLANG_HICACHE_L2_DIGEST_CHUNK_BYTES"

# Items per digest segment. A segment is one (page or slot, buffer group): the
# Adler-32 kernel reduces each block of this many consecutive items into one
# state, so padding every segment to a whole block gives one digest per segment.
SEGMENT_ITEMS = 256

# A digest row of -1 marks a page whose device rows were not one aligned run.
UNVERIFIABLE = -1

PAGE = "page"
SLOT = "slot"

_MASK64 = (1 << 64) - 1
_UNSET = object()


# ----------------------------------------------------------------------------
# Buffer catalog
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class BufferGroup:
    """Device buffers digested together for one page or one state slot.

    Item ``i`` of id ``x`` is ``item_lens[i]`` bytes at ``ptrs[i] + x *
    item_lens[i]``: the addressing a PD peer uses for the same buffers.
    """

    name: str
    index: str  # PAGE: indexed by device page id; SLOT: by state slot id
    ptrs: tuple[int, ...]
    lens: tuple[int, ...]  # whole buffer bytes, for bounds and fault injection
    item_lens: tuple[int, ...]

    def __post_init__(self):
        assert self.index in (PAGE, SLOT), self.index
        assert len(self.ptrs) == len(self.lens) == len(self.item_lens)
        assert len(self.ptrs) > 0, self.name


def _groups_of(name, index, ptrs, lens, item_lens) -> list[BufferGroup]:
    """A one-group list, or an empty one for a pool without such buffers."""
    if not list(ptrs):
        return []
    return [BufferGroup(name, index, tuple(ptrs), tuple(lens), tuple(item_lens))]


@dataclass(frozen=True)
class Column:
    """One digest per id: up to SEGMENT_ITEMS ``(base, stride, length)``
    entries whose bytes, concatenated in order, are digested together. Entry
    ``j`` of id ``x`` is ``lengths[j]`` bytes at ``bases[j] + x * strides[j]``.
    A large item is split into consecutive entries of at most ``chunk_bytes``
    each: the digest of the concatenation is unchanged and each kernel thread
    reads a bounded run."""

    name: str
    group: str
    bases: tuple[int, ...]
    strides: tuple[int, ...]
    lengths: tuple[int, ...]


def columns_for(groups: Sequence[BufferGroup], chunk_bytes: int) -> list[Column]:
    """Split every group's items into entries and the entries into columns of at
    most SEGMENT_ITEMS; a group that needs several columns names them ``#k``."""
    assert chunk_bytes > 0
    columns = []
    for group in groups:
        entries = []
        for ptr, item_len in zip(group.ptrs, group.item_lens):
            for offset in range(0, item_len, chunk_bytes):
                entries.append(
                    (ptr + offset, item_len, min(chunk_bytes, item_len - offset))
                )
        if not entries:
            entries.append((group.ptrs[0], 0, 0))
        parts = [
            entries[i : i + SEGMENT_ITEMS]
            for i in range(0, len(entries), SEGMENT_ITEMS)
        ]
        for k, part in enumerate(parts):
            columns.append(
                Column(
                    name=group.name if len(parts) == 1 else f"{group.name}#{k}",
                    group=group.name,
                    bases=tuple(e[0] for e in part),
                    strides=tuple(e[1] for e in part),
                    lengths=tuple(e[2] for e in part),
                )
            )
    return columns


# State entries a cached page carries, by PD wire type: page-indexed ones ride
# the KV page ids; recurrent state is indexed by the node's state slot.
_PAGE_STATE_NAMES = {
    "dsa": "index_k",
    "minimax_index_k": "index_k",
    "minimax_dense_kv": "dense_kv",
    "block_scale": "kv_scale",
}
_SLOT_STATE_NAMES = {"mamba": "mamba"}


def _state_type_value(state_type) -> str:
    return str(getattr(state_type, "value", state_type))


def _mamba_field_labels(mamba_pool, count: int) -> Optional[list[str]]:
    """Field name of each recurrent-state entry, aligned with its buffer list."""
    iterate = getattr(mamba_pool, "_iter_transfer_state_entries", None)
    if iterate is None:
        return None
    try:
        labels = [str(entry[0]) for entry in iterate()]
    except Exception:  # labels only name the groups
        return None
    return labels if len(labels) == count else None


def _split_by_label(name, index, region, labels) -> list[BufferGroup]:
    if labels is None:
        return _groups_of(name, index, region[0], region[1], region[2])
    order: list[str] = []
    members: dict[str, list[int]] = {}
    for i, label in enumerate(labels):
        if label not in members:
            order.append(label)
            members[label] = []
        members[label].append(i)
    groups = []
    for label in order:
        idx = members[label]
        groups.extend(
            _groups_of(
                f"{name}:{label}",
                index,
                [region[0][i] for i in idx],
                [region[1][i] for i in idx],
                [region[2][i] for i in idx],
            )
        )
    return groups


def _draft_groups(draft_pools: Sequence[Any]) -> list[BufferGroup]:
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

    groups: list[BufferGroup] = []
    multiple = len(draft_pools) > 1
    for depth, pool in enumerate(draft_pools):
        router = getattr(pool, "layer_router", None)
        inner = router.wrapped_view() if router is not None else None
        token_pool = inner if inner is not None else pool
        suffix = f".d{depth}" if multiple else ""
        groups.extend(
            _groups_of(
                f"draft_kv{suffix}", PAGE, *token_pool.get_contiguous_buf_infos()
            )
        )
        if isinstance(token_pool, DSATokenToKVPool):
            groups.extend(
                _groups_of(
                    f"draft_index_k{suffix}",
                    PAGE,
                    *token_pool.get_state_buf_infos(),
                )
            )
    return groups


def draft_mamba_groups(buffer_infos: Sequence[Any]) -> list[BufferGroup]:
    """Slot-indexed groups of MTP draft recurrent state (``MambaStateBufferInfo``
    of each draft layer pool), which shares the target's state slot ids."""
    groups: list[BufferGroup] = []
    multiple = len(buffer_infos) > 1
    for depth, info in enumerate(buffer_infos):
        suffix = f".d{depth}" if multiple else ""
        named = [("temporal", info.temporal)]
        named += [(f"conv{i}", conv) for i, conv in enumerate(info.conv)]
        for label, tensor in named:
            layers = [tensor[layer] for layer in range(tensor.shape[0])]
            groups.extend(
                _groups_of(
                    f"draft_mamba{suffix}:{label}",
                    SLOT,
                    [t.data_ptr() for t in layers],
                    [t.nbytes for t in layers],
                    [t[0].nbytes if t.shape[0] else 0 for t in layers],
                )
            )
        extras = list(getattr(info, "extra_checkpoint_buffers", ()) or ())
        if extras:
            groups.extend(
                _groups_of(
                    f"draft_mamba{suffix}:extra",
                    SLOT,
                    [t.data_ptr() for t in extras],
                    [t.nbytes for t in extras],
                    [t[0].nbytes for t in extras],
                )
            )
    return groups


def split_by_item(groups: Sequence[BufferGroup]) -> list[BufferGroup]:
    """One group per non-empty item (``name@i``): a mismatch then names the
    layer. Many more segments; for diagnosing a mismatch, not for serving."""
    out = []
    for group in groups:
        for i, item_len in enumerate(group.item_lens):
            if item_len:
                out.append(
                    BufferGroup(
                        f"{group.name}@{i}",
                        group.index,
                        (group.ptrs[i],),
                        (group.lens[i],),
                        (item_len,),
                    )
                )
    return out


def build_catalog(
    kvcache, *, draft_pools: Sequence[Any] = (), state_pool=None
) -> tuple[list[BufferGroup], list[tuple[str, str]]]:
    """The device buffers a cached page is read from, and the PD state entries
    left out with the reason. Uses the same enumeration as a PD peer, so it does
    not depend on which pools the host side backs up."""
    from sglang.srt.mem_cache.static_kv_storage import (
        _static_owner_region,
        _static_state_entries,
    )

    owner = _static_owner_region(kvcache)
    groups = _groups_of("kv", PAGE, owner.ptrs, owner.lens, owner.item_lens)
    excluded: list[tuple[str, str]] = []
    states = _static_state_entries(
        kvcache,
        draft_token_to_kv_pool=None,
        total_kv_layers=None,
        state_pool=state_pool,
    )
    seen_names: Counter = Counter()
    for entry in states.wire_entries:
        region = states.regions[entry.sub_pool]
        state_type = _state_type_value(entry.state_type)
        triple = (list(region.ptrs), list(region.lens), list(region.item_lens))
        if not triple[0]:
            continue
        if state_type in _PAGE_STATE_NAMES:
            name = _PAGE_STATE_NAMES[state_type]
        elif state_type in _SLOT_STATE_NAMES:
            name = _SLOT_STATE_NAMES[state_type]
        else:
            excluded.append(
                (state_type, "per-request or window state, not part of a cached page")
            )
            continue
        seen_names[name] += 1
        if seen_names[name] > 1:
            name = f"{name}.{seen_names[name] - 1}"
        if state_type in _SLOT_STATE_NAMES:
            mamba_pool = getattr(kvcache, "mamba_pool", None) or state_pool
            labels = _mamba_field_labels(mamba_pool, len(triple[0]))
            groups.extend(_split_by_label(name, SLOT, triple, labels))
        else:
            groups.extend(_groups_of(name, PAGE, *triple))
    groups.extend(_draft_groups(draft_pools))
    return groups, excluded


# ----------------------------------------------------------------------------
# Digest computation
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class SegmentTables:
    """[C, SEGMENT_ITEMS] bases, strides and lengths of each column, zero-padded."""

    bases: torch.Tensor
    strides: torch.Tensor
    lengths: torch.Tensor

    @property
    def num_columns(self) -> int:
        return self.bases.shape[0]


def segment_tables(columns: Sequence[Column], device) -> SegmentTables:
    shape = (len(columns), SEGMENT_ITEMS)
    bases = torch.zeros(shape, dtype=torch.int64)
    strides = torch.zeros(shape, dtype=torch.int64)
    lengths = torch.zeros(shape, dtype=torch.int64)
    for c, column in enumerate(columns):
        n = len(column.bases)
        bases[c, :n] = torch.tensor(column.bases, dtype=torch.int64)
        strides[c, :n] = torch.tensor(column.strides, dtype=torch.int64)
        lengths[c, :n] = torch.tensor(column.lengths, dtype=torch.int64)
    return SegmentTables(bases.to(device), strides.to(device), lengths.to(device))


def build_segments(
    tables: SegmentTables, ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Entry pointers and lengths of every (id, column) segment, id-major.

    Each segment is padded with zero-length entries to SEGMENT_ITEMS, so
    segment ``s`` is exactly kernel block ``s``. Pure tensor ops, no host sync.
    """
    n = ids.numel()
    ptrs = tables.bases.unsqueeze(0) + ids.view(n, 1, 1) * tables.strides.unsqueeze(0)
    lens = tables.lengths.to(torch.int32).unsqueeze(0).expand(n, -1, -1)
    return (
        ptrs.reshape(-1).contiguous(),
        lens.reshape(-1).contiguous(),
        n * tables.num_columns,
    )


def page_ids_from_tokens(tokens: torch.Tensor, page_size: int):
    """Device page id per page of token rows, and whether the page is one
    aligned run ``[p * page_size, (p + 1) * page_size)``."""
    rows = tokens.to(torch.int64).view(-1, page_size)
    first = rows[:, 0]
    offsets = torch.arange(page_size, dtype=torch.int64, device=tokens.device)
    ok = (first % page_size == 0) & (rows == first.unsqueeze(1) + offsets).all(dim=1)
    return torch.div(first, page_size, rounding_mode="floor"), ok


def read_bytes(ptr: int, nbytes: int, device: torch.device) -> bytes:
    """``nbytes`` at a raw address of ``device`` memory, copied to the host."""
    return raw_bytes_view(ptr, nbytes, device).cpu().numpy().tobytes()


class _CudaArray:
    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
            "strides": None,
        }


def raw_bytes_view(ptr: int, nbytes: int, device) -> torch.Tensor:
    """A writable uint8 tensor over ``nbytes`` at a raw address, no copy."""
    device = torch.device(device)
    if device.type == "cpu":
        array = (ctypes.c_uint8 * nbytes).from_address(ptr)
        return torch.frombuffer(array, dtype=torch.uint8, count=nbytes)
    if device.type == "cuda":
        return torch.as_tensor(_CudaArray(ptr, nbytes), device=device)
    raise NotImplementedError(f"raw views on {device.type} are not supported")


def adler32_segments_reference(
    ptrs: torch.Tensor, lens: torch.Tensor, num_segments: int
) -> torch.Tensor:
    """Adler-32 of each segment's items concatenated in order: what the kernel
    computes, from bytes read back to the host. Slow; for tests and debugging."""
    device = ptrs.device
    p = ptrs.view(num_segments, SEGMENT_ITEMS).tolist()
    n = lens.view(num_segments, SEGMENT_ITEMS).tolist()
    out = []
    for seg in range(num_segments):
        value = 1
        for ptr, nbytes in zip(p[seg], n[seg]):
            if nbytes:
                value = zlib.adler32(read_bytes(ptr, nbytes, device), value)
        out.append(value)
    return torch.tensor(out, dtype=torch.int64, device=device)


class HostAdlerEngine:
    name = "host"

    def digest(self, ptrs, lens, num_segments: int) -> torch.Tensor:
        return adler32_segments_reference(ptrs, lens, num_segments)


class JitAdlerEngine:
    """The PD KV checksum's Adler-32 kernel, one block per segment, no sync."""

    name = "jit"

    def __init__(self):
        from sglang.kernels.ops.memory import adler32

        assert adler32._BLOCK_SIZE == SEGMENT_ITEMS, adler32._BLOCK_SIZE
        self._module = adler32._jit_adler32_module()

    def digest(self, ptrs, lens, num_segments: int) -> torch.Tensor:
        # Block states: a[num_blocks] u32, b[num_blocks] u32, len[num_blocks] u64.
        states = torch.empty(2 * num_segments, dtype=torch.int64, device=ptrs.device)
        self._module.adler32_strided(ptrs, lens, states, num_segments * SEGMENT_ITEMS)
        words = states.view(torch.int32)
        a = words[:num_segments].to(torch.int64)
        b = words[num_segments : 2 * num_segments].to(torch.int64)
        return (b << 16) | a


def digest_ids(engine, tables: SegmentTables, ids: torch.Tensor) -> torch.Tensor:
    """[len(ids), C] digests of every column at each id."""
    num_columns = tables.num_columns
    if ids.numel() == 0 or num_columns == 0:
        return torch.empty(
            (ids.numel(), num_columns), dtype=torch.int64, device=ids.device
        )
    ptrs, lens, num_segments = build_segments(tables, ids)
    return engine.digest(ptrs, lens, num_segments).view(ids.numel(), num_columns)


# ----------------------------------------------------------------------------
# Sampling and fault injection
# ----------------------------------------------------------------------------


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def unit_hash(*values: int) -> float:
    """A deterministic value in [0, 1) for integers, equal on every rank."""
    h = 0
    for v in values:
        h = _splitmix64(h ^ (int(v) & _MASK64))
    return h / float(1 << 64)


def node_sampled(node_id: int, rate: float, seed: int = 0) -> bool:
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    return unit_hash(seed, node_id) < rate


@dataclass(frozen=True)
class InjectSpec:
    group: str
    mode: str  # "flip" | "zero"
    rate: float

    def matches(self, name: str) -> bool:
        return (
            name == self.group
            or name.startswith(self.group + ":")
            or name.startswith(self.group + "#")
            or name.startswith(self.group + ".")
        )


def parse_inject(value: Optional[str]) -> Optional[InjectSpec]:
    if not value:
        return None
    parts = value.split(":")
    if len(parts) != 3 or parts[1] not in ("flip", "zero"):
        raise ValueError(f"{ENV_INJECT}={value!r}: expected <group>:<flip|zero>:<rate>")
    rate = float(parts[2])
    if not 0.0 < rate <= 1.0:
        raise ValueError(f"{ENV_INJECT}={value!r}: rate must be in (0, 1]")
    return InjectSpec(parts[0], parts[1], rate)


def inject_damage(
    groups: Sequence[BufferGroup],
    spec: InjectSpec,
    ids: torch.Tensor,
    ok: Optional[torch.Tensor],
    device,
) -> list[str]:
    """Damage the matching groups at ``ids`` (test only); returns their names.
    A position whose ``ok`` is False is left as it is."""
    hit = []
    for group in groups:
        if not spec.matches(group.name):
            continue
        items = [
            i for i, n in enumerate(group.item_lens) if n > 0 and group.lens[i] > 0
        ]
        if not items:
            continue
        if spec.mode == "flip":
            items = items[:1]
        for i in items:
            item_len = group.item_lens[i]
            buf = raw_bytes_view(group.ptrs[i], group.lens[i], device)
            if spec.mode == "flip":
                pos = ids * item_len + item_len // 2
                keep = ok
            else:
                offsets = torch.arange(item_len, dtype=torch.int64, device=ids.device)
                pos = (ids.unsqueeze(1) * item_len + offsets).reshape(-1)
                keep = None if ok is None else ok.repeat_interleave(item_len)
            old = buf[pos]
            new = old ^ 0x5A if spec.mode == "flip" else torch.zeros_like(old)
            if keep is not None:
                new = torch.where(keep, new, old)
            buf[pos] = new
        hit.append(group.name)
    return hit


# ----------------------------------------------------------------------------
# Tracker
# ----------------------------------------------------------------------------


@dataclass
class DigestConfig:
    sample: float = 0.0
    action: str = "log"
    engine: str = "jit"
    log_detail: int = 10
    log_backups: int = 0
    log_interval: float = 30.0
    seed: int = 0
    inject: Optional[InjectSpec] = None
    split_layers: bool = False
    chunk_bytes: int = 16384

    @classmethod
    def from_env(cls) -> DigestConfig:
        env = os.environ
        return cls(
            sample=float(env.get(ENV_SAMPLE, "0") or 0),
            action=(env.get(ENV_ACTION, "log") or "log").lower(),
            engine=(env.get(ENV_ENGINE, "jit") or "jit").lower(),
            log_detail=int(env.get(ENV_LOG_DETAIL, "10") or 10),
            log_backups=int(env.get(ENV_LOG_BACKUPS, "0") or 0),
            log_interval=float(env.get(ENV_LOG_INTERVAL, "30") or 30),
            seed=int(env.get(ENV_SEED, "0") or 0),
            inject=parse_inject(env.get(ENV_INJECT)),
            split_layers=(env.get(ENV_SPLIT_LAYERS, "0") or "0").lower()
            in ("1", "true", "yes"),
            chunk_bytes=int(env.get(ENV_CHUNK_BYTES, "16384") or 16384),
        )


class _DoneEvent:
    """Stands in for a device event on the CPU, where work is synchronous."""

    def record(self, stream=None):
        pass

    def query(self) -> bool:
        return True

    def synchronize(self):
        pass

    def elapsed_time(self, other) -> float:
        return 0.0


@dataclass
class _Expect:
    """Where the backup digest of one host page or slot lives."""

    record: _Result
    row: int

    def values(self) -> Optional[np.ndarray]:
        if self.record.values is None:
            return None
        return self.record.values[self.row]

    def backup_node(self) -> int:
        pages = self.record.pages
        if self.row < len(pages):
            return pages.nodes[self.row]
        return self.record.slots.nodes[self.row - len(pages)]


@dataclass
class _Side:
    """One kind of id (pages or slots) of a backup or load submission."""

    keys: list[int] = field(default_factory=list)  # host page ids or host slots
    nodes: list[int] = field(default_factory=list)  # tree node id per key
    device_parts: list[torch.Tensor] = field(default_factory=list)
    expect: list[_Expect] = field(default_factory=list)  # load only

    def __len__(self):
        return len(self.keys)


@dataclass
class _Result:
    kind: str  # "backup" | "load"
    seq: int
    event: Any
    pages: _Side
    slots: _Side
    page_out: Optional[torch.Tensor] = None  # pinned [n_pages, Gp]
    slot_out: Optional[torch.Tensor] = None  # pinned [n_slots, Gs]
    page_dev: Optional[torch.Tensor] = None  # pinned device page id per page
    slot_dev: Optional[torch.Tensor] = None  # pinned device slot id per slot
    values: Optional[np.ndarray] = None  # backup: [n_pages + n_slots, ...] once drained
    injected: tuple[str, ...] = ()
    injected_pages: frozenset = frozenset()
    injected_slots: frozenset = frozenset()


@dataclass
class _Plan:
    kind: str
    pages: _Side
    slots: _Side


class L2DigestTracker:
    """Digests sampled pages at backup, re-digests them after load-back."""

    def __init__(
        self,
        *,
        page_groups: Sequence[BufferGroup],
        slot_groups: Sequence[BufferGroup],
        page_size: int,
        device,
        config: DigestConfig,
        engine=None,
        rank: int = 0,
    ):
        self.page_groups = list(page_groups)
        self.slot_groups = list(slot_groups)
        self.page_size = page_size
        self.device = torch.device(device)
        self.config = config
        self.rank = rank
        self._cuda = self.device.type == "cuda"
        if engine is None:
            engine = (
                JitAdlerEngine()
                if self._cuda and config.engine == "jit"
                else HostAdlerEngine()
            )
        self.engine = engine
        self.page_columns = columns_for(self.page_groups, config.chunk_bytes)
        self.slot_columns = columns_for(self.slot_groups, config.chunk_bytes)
        self._page_tables = segment_tables(self.page_columns, self.device)
        self._slot_tables = segment_tables(self.slot_columns, self.device)
        self._lock = threading.Lock()
        self._page_table: dict[int, _Expect] = {}
        self._slot_table: dict[int, _Expect] = {}
        self._backups: deque[_Result] = deque()
        self._loads: deque[_Result] = deque()
        self._seq = 0
        self.stats: Counter = Counter()
        self.mismatch_by_group: Counter = Counter()
        self.injected_by_group: Counter = Counter()
        self._details_logged = 0
        self._backups_logged = 0
        self._last_summary = time.monotonic()
        self._summary_snapshot: dict = {}
        self._restore_allocs: list[Callable[[], None]] = []
        self.on_mismatch: list[Callable[[dict], None]] = []

    # -- configuration ------------------------------------------------------

    def describe(self) -> str:
        columns = Counter(c.group for c in self.page_columns + self.slot_columns)

        def fmt(group):
            nonzero = [n for n in group.item_lens if n]
            item = max(nonzero) if nonzero else 0
            return (
                f"{group.name}[{group.index}, {len(nonzero)} items of <= {item} B, "
                f"{columns[group.name]} columns]"
            )

        return ", ".join(fmt(g) for g in self.page_groups + self.slot_groups)

    def watch_host_pool(self, host_pool, index: str) -> None:
        """Forget digests of host pages (or slots) when they are allocated
        again: a page filled by any path other than a digested backup (an L3
        prefetch, a later unsampled backup) has no expected digest."""
        original = host_pool.alloc
        tracker_ref = weakref.ref(self)

        def alloc(*args, **kwargs):
            indices = original(*args, **kwargs)
            tracker = tracker_ref()
            if indices is not None and tracker is not None:
                tracker.forget_host(indices, index)
            return indices

        host_pool.alloc = alloc

        def restore():
            if host_pool.__dict__.get("alloc") is alloc:
                del host_pool.alloc

        self._restore_allocs.append(restore)

    def detach(self) -> None:
        for restore in self._restore_allocs:
            restore()
        self._restore_allocs.clear()

    def forget_host(self, indices: torch.Tensor, index: str) -> None:
        if indices.numel() == 0:
            return
        values = indices.detach().to("cpu", torch.int64)
        if index == PAGE:
            keys = torch.unique(
                torch.div(values, self.page_size, rounding_mode="floor")
            )
            table = self._page_table
        else:
            keys = values
            table = self._slot_table
        with self._lock:
            if table:
                for key in keys.tolist():
                    table.pop(key, None)

    # -- planning (scheduler thread, before the ops are merged) -------------

    def _host_pages(self, host_indices: torch.Tensor) -> Optional[list[int]]:
        if host_indices.device.type != "cpu":
            self.stats["skipped_host_indices_on_device"] += 1
            return None
        n = host_indices.numel()
        size = self.page_size
        if n == 0 or n % size:
            self.stats["skipped_unaligned"] += 1
            return None
        rows = host_indices.to(torch.int64).view(-1, size)
        first = rows[:, 0]
        offsets = torch.arange(size, dtype=torch.int64)
        if bool((first % size != 0).any()) or not bool(
            (rows == first.unsqueeze(1) + offsets).all()
        ):
            self.stats["skipped_host_noncontiguous"] += 1
            return None
        return torch.div(first, size, rounding_mode="floor").tolist()

    @staticmethod
    def _mamba_transfers(op, *, load: bool):
        from sglang.srt.mem_cache.hicache_storage import PoolName

        for transfer in op.pool_transfers or ():
            if (
                transfer.name != PoolName.MAMBA
                or transfer.indices_from_pool is not None
                or transfer.host_indices is None
                or transfer.device_indices is None
                or transfer.host_indices.numel() == 0
            ):
                continue
            if load and not transfer.nodes_to_load:
                # A request's copy-on-write slot: the forward advances it in
                # place right after its layer lands, so only the node's own
                # restored slot is a stable copy to digest.
                yield transfer, False
                continue
            yield transfer, True

    def plan_backup(self, ops: Sequence[Any]) -> Optional[_Plan]:
        pages, slots = _Side(), _Side()
        for op in ops:
            self.stats["backup_ops"] += 1
            node_id = op.node_ids[0] if op.node_ids else -1
            if node_id is None or node_id < 0:
                self.stats["backup_ops_not_tree"] += 1
                continue
            if not node_sampled(node_id, self.config.sample, self.config.seed):
                continue
            self.stats["backup_nodes_sampled"] += 1
            if self.page_groups and op.host_indices.numel() > 0:
                keys = self._host_pages(op.host_indices)
                if (
                    keys is not None
                    and len(op.device_indices) == op.host_indices.numel()
                ):
                    pages.keys.extend(keys)
                    pages.nodes.extend([node_id] * len(keys))
                    pages.device_parts.append(op.device_indices)
            if self.slot_groups:
                for transfer, stable in self._mamba_transfers(op, load=False):
                    host = transfer.host_indices
                    if host.device.type != "cpu" or len(host) != len(
                        transfer.device_indices
                    ):
                        self.stats["skipped_slot_shape"] += 1
                        continue
                    slots.keys.extend(host.to(torch.int64).tolist())
                    slots.nodes.extend([node_id] * len(host))
                    slots.device_parts.append(transfer.device_indices)
        if not pages.keys and not slots.keys:
            return None
        return _Plan("backup", pages, slots)

    def plan_load(self, ops: Sequence[Any]) -> Optional[_Plan]:
        pages, slots = _Side(), _Side()
        with self._lock:
            for op in ops:
                self._plan_load_op(op, pages, slots)
        if not pages.keys and not slots.keys:
            return None
        return _Plan("load", pages, slots)

    def _plan_load_op(self, op, pages: _Side, slots: _Side) -> None:
        page_table, slot_table = self._page_table, self._slot_table
        node_id = op.node_ids[0] if op.node_ids else -1
        if self.page_groups and op.host_indices.numel() > 0:
            keys = self._host_pages(op.host_indices)
            if keys is not None and len(op.device_indices) == op.host_indices.numel():
                chosen = [k for k, key in enumerate(keys) if key in page_table]
                self.stats["load_pages_unsampled"] += len(keys) - len(chosen)
                if chosen:
                    rows = op.device_indices.view(-1, self.page_size)
                    if len(chosen) != len(keys):
                        rows = rows[self._index_tensor(chosen, rows.device)]
                    pages.device_parts.append(rows.reshape(-1))
                    for k in chosen:
                        pages.keys.append(keys[k])
                        pages.nodes.append(node_id)
                        pages.expect.append(page_table[keys[k]])
        if self.slot_groups:
            for transfer, stable in self._mamba_transfers(op, load=True):
                if not stable:
                    self.stats["load_slots_cow_only"] += len(transfer.host_indices)
                    continue
                host = transfer.host_indices
                if host.device.type != "cpu" or len(host) != len(
                    transfer.device_indices
                ):
                    self.stats["skipped_slot_shape"] += 1
                    continue
                keys = host.to(torch.int64).tolist()
                chosen = [k for k, key in enumerate(keys) if key in slot_table]
                self.stats["load_slots_unsampled"] += len(keys) - len(chosen)
                if not chosen:
                    continue
                dev = transfer.device_indices
                if len(chosen) != len(keys):
                    dev = dev[self._index_tensor(chosen, dev.device)]
                slots.device_parts.append(dev)
                for k in chosen:
                    slots.keys.append(keys[k])
                    slots.nodes.append(node_id)
                    slots.expect.append(slot_table[keys[k]])

    def _index_tensor(self, positions: list[int], device) -> torch.Tensor:
        index = torch.tensor(positions, dtype=torch.int64)
        if torch.device(device).type == "cuda":
            # A pageable host-to-device copy would wait for the stream.
            return index.pin_memory().to(device, non_blocking=True)
        return index.to(device)

    # -- submission (on the copy's stream, after its copies) ----------------

    def _stream_ctx(self, stream):
        if self._cuda and stream is not None:
            return torch.cuda.stream(stream)
        return contextlib.nullcontext()

    def _new_event(self, timing: bool):
        if self._cuda:
            return torch.cuda.Event(enable_timing=timing)
        return _DoneEvent()

    def _pinned(self, tensor: torch.Tensor) -> torch.Tensor:
        out = torch.empty(
            tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=self._cuda
        )
        out.copy_(tensor, non_blocking=self._cuda)
        return out

    @staticmethod
    def _cat(parts: list[torch.Tensor], stream) -> torch.Tensor:
        if stream is not None:
            for part in parts:
                if part.is_cuda:
                    part.record_stream(stream)
        tensors = [p.to(torch.int64) for p in parts]
        return tensors[0] if len(tensors) == 1 else torch.cat(tensors)

    def _digest_plan(self, plan: _Plan, stream, *, inject: bool) -> _Result:
        self._seq += 1
        result = _Result(plan.kind, self._seq, None, plan.pages, plan.slots)
        page_ids = page_ok = slot_ids = None
        if plan.pages.keys:
            tokens = self._cat(plan.pages.device_parts, stream).to(self.device)
            page_ids, page_ok = page_ids_from_tokens(tokens, self.page_size)
        if plan.slots.keys:
            slot_ids = self._cat(plan.slots.device_parts, stream).to(self.device)
        # A backup record outlives the copy (its host pages keep it as their
        # expected digest); keep no device index tensors alive through it.
        plan.pages.device_parts = []
        plan.slots.device_parts = []
        if inject and self.config.inject is not None:
            self._inject(result, page_ids, page_ok, slot_ids)
        if page_ids is not None:
            digests = digest_ids(self.engine, self._page_tables, page_ids)
            digests = torch.where(page_ok.unsqueeze(1), digests, UNVERIFIABLE)
            result.page_out = self._pinned(digests)
            result.page_dev = self._pinned(page_ids)
        if slot_ids is not None:
            result.slot_out = self._pinned(
                digest_ids(self.engine, self._slot_tables, slot_ids)
            )
            result.slot_dev = self._pinned(slot_ids)
        return result

    def _inject(self, result: _Result, page_ids, page_ok, slot_ids) -> None:
        spec = self.config.inject
        names: list[str] = []
        for side, ids, ok, groups, attr in (
            (result.pages, page_ids, page_ok, self.page_groups, "injected_pages"),
            (result.slots, slot_ids, None, self.slot_groups, "injected_slots"),
        ):
            if ids is None or not any(spec.matches(g.name) for g in groups):
                continue
            chosen = [
                i
                for i, key in enumerate(side.keys)
                if unit_hash(self.config.seed, result.seq, key, 7) < spec.rate
            ]
            if not chosen:
                continue
            index = self._index_tensor(chosen, ids.device)
            hit = inject_damage(
                groups,
                spec,
                ids[index],
                None if ok is None else ok[index],
                self.device,
            )
            if hit:
                setattr(result, attr, frozenset(chosen))
                names.extend(hit)
                for name in hit:
                    self.injected_by_group[name] += len(chosen)
        result.injected = tuple(names)

    def _submit(self, plan: _Plan, completion, stream, *, load: bool):
        timing = bool(getattr(completion, "timing_enabled", False))
        with self._stream_ctx(stream):
            result = self._digest_plan(plan, stream, inject=load)
            event = self._new_event(timing)
            if self._cuda:
                if stream is not None:
                    event.record(stream)
                else:
                    event.record()
        result.event = event
        if load:
            self._loads.append(result)
            self.stats["load_pages_submitted"] += len(plan.pages)
            self.stats["load_slots_submitted"] += len(plan.slots)
        else:
            with self._lock:
                for row, key in enumerate(plan.pages.keys):
                    self._page_table[key] = _Expect(result, row)
                base = len(plan.pages)
                for row, key in enumerate(plan.slots.keys):
                    self._slot_table[key] = _Expect(result, base + row)
            self._backups.append(result)
            self.stats["backup_pages"] += len(plan.pages)
            self.stats["backup_slots"] += len(plan.slots)
        # The copy's finish event now also covers the digest: the locks that
        # hold the rows until the ack therefore hold them through the digest.
        return completion._replace(finish_event=event)

    def submit_backup(self, plan: _Plan, completion, stream):
        return self._submit(plan, completion, stream, load=False)

    def submit_load(self, plan: _Plan, completion, stream):
        return self._submit(plan, completion, stream, load=True)

    # -- draining (later calls, no waiting) ---------------------------------

    def poll(self) -> None:
        while self._backups and self._backups[0].event.query():
            result = self._backups.popleft()
            parts = []
            width = max(len(self.page_columns), len(self.slot_columns), 1)
            for out in (result.page_out, result.slot_out):
                if out is None:
                    continue
                values = out.numpy()
                padded = np.full((values.shape[0], width), UNVERIFIABLE, np.int64)
                padded[:, : values.shape[1]] = values
                parts.append(padded)
            result.values = np.concatenate(parts) if parts else np.empty((0, width))
            unverifiable = 0
            if result.page_out is not None:
                unverifiable = int((result.page_out[:, 0] == UNVERIFIABLE).sum())
                self._log_backup_pages(result)
            self.stats["backup_pages_noncontiguous"] += unverifiable
            result.page_out = result.slot_out = None
            result.page_dev = result.slot_dev = None
        while self._loads and self._loads[0].event.query():
            self._compare(self._loads.popleft())
        self._maybe_summary()

    def _log_backup_pages(self, result: _Result) -> None:
        """The first backed-up page digests, for comparing ranks: a page of
        TP-replicated KV has the same host page and digest on every rank."""
        budget = self.config.log_backups - self._backups_logged
        if budget <= 0:
            return
        devices = result.page_dev.tolist()
        for row, key in enumerate(result.pages.keys[:budget]):
            self._backups_logged += 1
            logger.info(
                "L2DIGEST backup rank=%s node=%s host=%s device=%s digests=%s",
                self.rank,
                result.pages.nodes[row],
                key,
                devices[row],
                dict(
                    zip(
                        (c.name for c in self.page_columns),
                        (int(v) for v in result.page_out[row].tolist()),
                    )
                ),
            )

    def _compare(self, result: _Result) -> None:
        sides = (
            (
                "page",
                result.pages,
                result.page_out,
                self.page_columns,
                result.injected_pages,
            ),
            (
                "slot",
                result.slots,
                result.slot_out,
                self.slot_columns,
                result.injected_slots,
            ),
        )
        devs = {
            "page": None if result.page_dev is None else result.page_dev.tolist(),
            "slot": None if result.slot_dev is None else result.slot_dev.tolist(),
        }
        for kind, side, out, columns, injected in sides:
            if out is None:
                continue
            actual = out.numpy()
            width = len(columns)
            for i, key in enumerate(side.keys):
                expected = side.expect[i].values()
                if expected is None:
                    self.stats[f"load_{kind}s_expect_not_ready"] += 1
                    continue
                expected = expected[:width]
                if expected[0] == UNVERIFIABLE:
                    self.stats[f"load_{kind}s_backup_unverifiable"] += 1
                    continue
                if actual[i, 0] == UNVERIFIABLE:
                    self.stats[f"load_{kind}s_load_unverifiable"] += 1
                    continue
                self.stats[f"load_{kind}s_checked"] += 1
                diff = np.nonzero(expected != actual[i])[0]
                was_injected = i in injected
                if diff.size == 0:
                    if was_injected:
                        self.stats["injected_undetected"] += 1
                        logger.error(
                            "L2DIGEST rank=%s injected damage was NOT detected: %s "
                            "host=%s node=%s",
                            self.rank,
                            kind,
                            key,
                            side.nodes[i],
                        )
                    continue
                differing = diff.tolist()
                names = list(dict.fromkeys(columns[c].group for c in differing))
                if was_injected:
                    self.stats["injected_detected"] += 1
                else:
                    self.stats[f"load_{kind}s_mismatch"] += 1
                    for name in names:
                        self.mismatch_by_group[name] += 1
                detail = {
                    "rank": self.rank,
                    "kind": kind,
                    "host": key,
                    "device": devs[kind][i] if devs[kind] is not None else None,
                    "load_node": side.nodes[i],
                    "backup_node": side.expect[i].backup_node(),
                    "groups": names,
                    "columns": [columns[c].name for c in differing],
                    "expected": [int(expected[c]) for c in differing],
                    "actual": [int(actual[i, c]) for c in differing],
                    "injected": was_injected,
                }
                self._log_detail(detail)
                for callback in self.on_mismatch:
                    callback(detail)

    def _log_detail(self, detail: dict) -> None:
        if self._details_logged >= self.config.log_detail:
            return
        self._details_logged += 1
        log = logger.info if detail["injected"] else logger.warning
        log(
            "L2DIGEST mismatch rank=%(rank)s kind=%(kind)s host=%(host)s "
            "device=%(device)s load_node=%(load_node)s backup_node=%(backup_node)s "
            "groups=%(groups)s columns=%(columns)s expected=%(expected)s "
            "actual=%(actual)s "
            "injected=%(injected)s",
            detail,
        )

    def summary(self) -> str:
        mismatches = (
            self.stats["load_pages_mismatch"] + self.stats["load_slots_mismatch"]
        )
        other = {
            k: v
            for k, v in sorted(self.stats.items())
            if k.startswith(("skipped", "load_slots_cow", "backup_pages_non"))
            or "unverifiable" in k
            or "not_ready" in k
        }
        return (
            f"L2DIGEST summary rank={self.rank} engine={self.engine.name} "
            f"sample={self.config.sample} "
            f"backup(nodes={self.stats['backup_nodes_sampled']} "
            f"pages={self.stats['backup_pages']} slots={self.stats['backup_slots']}) "
            f"load(pages_checked={self.stats['load_pages_checked']} "
            f"slots_checked={self.stats['load_slots_checked']} "
            f"pages_unsampled={self.stats['load_pages_unsampled']}) "
            f"mismatch={mismatches} by_group={dict(self.mismatch_by_group)} "
            f"injected(detected={self.stats['injected_detected']} "
            f"undetected={self.stats['injected_undetected']} "
            f"by_group={dict(self.injected_by_group)}) "
            f"other={other}"
        )

    def _maybe_summary(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_summary < self.config.log_interval:
            return
        snapshot = dict(self.stats)
        if snapshot == self._summary_snapshot and not force:
            self._last_summary = now
            return
        self._summary_snapshot = snapshot
        self._last_summary = now
        logger.info(self.summary())

    def final_summary(self) -> None:
        try:
            self.poll()
            self._maybe_summary(force=True)
        except Exception:  # interpreter shutdown: best effort
            pass


# ----------------------------------------------------------------------------
# Controller glue
# ----------------------------------------------------------------------------


def _self_test(engine, device) -> Optional[str]:
    """Run the engine on known bytes; returns an error text or None."""
    gen = torch.Generator().manual_seed(1234)
    data = torch.randint(0, 256, (8192,), dtype=torch.uint8, generator=gen)
    scratch = data.to(device)
    base = scratch.data_ptr()
    # Two groups with odd lengths and unaligned bases, one with a 0-length item.
    groups = [
        BufferGroup("a", PAGE, (base + 3, base + 1001), (4000, 4000), (37, 101)),
        BufferGroup(
            "b",
            PAGE,
            (base + 5000, base + 6000, base + 7001),
            (900, 900, 900),
            (0, 64, 13),
        ),
    ]
    # A 40-byte chunk splits the 101-byte items into three entries each.
    tables = segment_tables(columns_for(groups, chunk_bytes=40), device)
    ids = torch.tensor([0, 2, 1, 5], dtype=torch.int64, device=device)
    got = digest_ids(engine, tables, ids).cpu()
    host = data.numpy().tobytes()
    for r, x in enumerate(ids.tolist()):
        for g, group in enumerate(groups):
            value = 1
            for ptr, item_len in zip(group.ptrs, group.item_lens):
                if item_len:
                    off = ptr - base + x * item_len
                    value = zlib.adler32(host[off : off + item_len], value)
            if int(got[r, g]) != value:
                return f"id={x} group={group.name}: got {int(got[r, g])}, want {value}"
    return None


def _controller_rank(controller) -> int:
    try:
        if torch.distributed.is_initialized():
            return torch.distributed.get_rank()
    except Exception:
        pass
    return 0


def _disabled_reason(controller) -> Optional[str]:
    from sglang.srt.mem_cache.pool_host.base import uses_shared_host_layout

    if getattr(controller, "kv_storage", None) is not None:
        return "a unified KV storage moves pages and translates ids"
    if getattr(controller, "host_memory_mode", "cache") != "cache":
        return "host memory is staging only (buffer mode)"
    if getattr(controller, "is_kv_sharded", False):
        return "page-interleaved host KV"
    host = controller.mem_pool_host
    entries = list(getattr(host, "entry_map", {}).values())
    pools = [e.host_pool for e in entries] if entries else [host]
    for pool in pools:
        if getattr(pool, "dcp_size", 1) > 1:
            return "decode context parallel widens host ids"
        if uses_shared_host_layout(pool):
            return "a shared host layout can move pages"
    for entry in entries:
        if getattr(entry, "device_translate", None) is not None:
            return f"{entry.name} device ids are translated"
    # HiCacheController keeps the device as a string such as "cuda" or "cuda:3".
    device = torch.device(controller.device)
    if device.type != "cuda":
        return f"device {device.type} is not CUDA"
    return None


def _build_for_controller(controller) -> Optional[L2DigestTracker]:
    config = DigestConfig.from_env()
    if config.sample <= 0.0:
        return None
    reason = _disabled_reason(controller)
    if reason is not None:
        logger.warning("L2DIGEST disabled: %s.", reason)
        return None
    if config.action == "fail":
        logger.warning(
            "L2DIGEST %s=fail is not implemented in this version; mismatches are "
            "only counted and logged.",
            ENV_ACTION,
        )
    allocator = controller.mem_pool_device_allocator
    kvcache = allocator.get_kvcache()
    state = getattr(allocator, "state", None)
    host = controller.mem_pool_host
    entries = list(getattr(host, "entry_map", {}).values())
    drafts: list[Any] = []
    for entry in entries:
        for pool in getattr(entry, "packed_draft_device_pools", ()) or ():
            if all(pool is not d for d in drafts):
                drafts.append(pool)
    groups, excluded = build_catalog(
        kvcache, draft_pools=drafts, state_pool=getattr(state, "pool", None)
    )
    from sglang.srt.mem_cache.hicache_storage import PoolName

    mamba_entry = getattr(host, "entry_map", {}).get(PoolName.MAMBA)
    draft_infos = getattr(
        getattr(mamba_entry, "host_pool", None), "mtp_draft_buffer_infos", ()
    )
    if draft_infos:
        # Listed by the state host pool: the one draft source that is not
        # independent of the host side (the device runner keeps no other list
        # the controller can reach).
        groups.extend(draft_mamba_groups(draft_infos))
    if config.split_layers:
        groups = split_by_item(groups)
    rank = _controller_rank(controller)
    tracker = L2DigestTracker(
        page_groups=[g for g in groups if g.index == PAGE],
        slot_groups=[g for g in groups if g.index == SLOT],
        page_size=controller.page_size,
        device=controller.device,
        config=config,
        rank=rank,
    )
    error = _self_test(tracker.engine, controller.device)
    if error is not None:
        logger.error(
            "L2DIGEST disabled: the %s engine failed its self-test (%s).",
            tracker.engine.name,
            error,
        )
        return None
    if entries:
        for entry in entries:
            if entry.name == PoolName.MAMBA:
                tracker.watch_host_pool(entry.host_pool, SLOT)
            elif entry is host.anchor_entry:
                tracker.watch_host_pool(entry.host_pool, PAGE)
    else:
        tracker.watch_host_pool(host, PAGE)
    host_names = sorted(str(getattr(e.name, "value", e.name)) for e in entries) or [
        "kv"
    ]
    logger.info(
        "L2DIGEST enabled rank=%s sample=%s engine=%s page_size=%s groups: %s; "
        "host pools: %s; left out: %s; inject=%s",
        rank,
        config.sample,
        tracker.engine.name,
        controller.page_size,
        tracker.describe(),
        host_names,
        excluded or "none",
        config.inject,
    )
    atexit.register(tracker.final_summary)
    return tracker


def tracker_for(controller) -> Optional[L2DigestTracker]:
    """The controller's tracker, built on first use; None when off. When off
    this costs one attribute lookup per backup or load submission."""
    tracker = controller.__dict__.get("_l2_digest_tracker", _UNSET)
    if tracker is _UNSET:
        try:
            tracker = _build_for_controller(controller)
        except Exception:
            logger.exception("L2DIGEST disabled: setup failed.")
            tracker = None
        controller._l2_digest_tracker = tracker
    return tracker


def plan_backup(controller, ops) -> Optional[_Plan]:
    """Pick the sampled nodes of the queued backup ops (before they merge)."""
    tracker = tracker_for(controller)
    if tracker is None:
        return None
    tracker.poll()
    return tracker.plan_backup(ops)


def plan_load(controller, ops) -> Optional[_Plan]:
    """Pick the queued load-back pages whose backup was digested."""
    tracker = tracker_for(controller)
    if tracker is None:
        return None
    tracker.poll()
    return tracker.plan_load(ops)


def finish_backup(controller, plan: Optional[_Plan], completion):
    """Digest the planned device rows on the backup stream after its copies."""
    if plan is None:
        return completion
    return controller._l2_digest_tracker.submit_backup(
        plan, completion, controller.l2_transfer_engine.device_to_host_stream
    )


def finish_load(controller, plan: Optional[_Plan], completion):
    """Digest the loaded device rows on the load stream after its copies."""
    if plan is None:
        return completion
    engine = controller.l2_transfer_engine
    stream = (
        torch.cuda.current_stream()
        if getattr(engine, "_h2d_on_current_stream", False)
        else engine.host_to_device_stream
    )
    return controller._l2_digest_tracker.submit_load(plan, completion, stream)
