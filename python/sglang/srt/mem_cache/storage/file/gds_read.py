"""Direct storage -> GPU reads for the HiCache file backend (cuFile / GDS).

Under ``--hicache-host-memory-mode buffer_only`` a storage hit waits in a
transient bounce until prefill admission copies it into the GPU KV pool. This
module keeps that bounce in GPU memory for the MLA KV pool and its KV-derived
DSA indexer sidecar: each page file is read with cuFile straight into a GPU
staging slot, and the admission-time load then copies staging -> KV pool with
the host pools' own kernels, which accept a GPU source. The file format, the
write path (GPU -> host -> file) and every other pool (Mamba) are unchanged.

Invariants the callers keep (see the HybridCacheController wiring):

- TP lockstep: staging slots are allocated and freed only on the scheduler
  thread at the rank-synchronized points the host bounce used; the free list
  is deterministic, so every rank hands out the same slot ids.
- Staging lifetime: a slot is freed only after the load that reads it is
  acknowledged (its finish event), or when no load was ever submitted.
- Visibility: ``cufile.read`` is synchronous. When it returns the bytes are
  in GPU memory, and stream work the scheduler issues afterwards on the same
  GPU (the load copy runs at admission, after the IO thread's ack) sees them.
  This is cuFile's documented contract, not something this code enforces;
  ``probe`` checks it at startup by reading page-sized files into the last
  KV and indexer slots and copying them back on a stream, and the GPU unit
  test checks it byte for byte.
"""

from __future__ import annotations

import copy
import logging
import os
import socket
import threading
import uuid
from concurrent.futures import ALL_COMPLETED, ThreadPoolExecutor, wait
from typing import Any, NamedTuple, Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

GDS_ALIGN_BYTES = 4096
DEFAULT_STAGING_MIB = 1024
DEFAULT_READ_WORKERS = 32

# O_DIRECT exists on Linux, the only platform cuFile supports; GDS mode needs it.
_OPEN_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECT", 0)


def _round_up(value: int, align: int) -> int:
    return -(-value // align) * align


def gds_read_options(extra_config: Optional[dict]) -> tuple[int, int]:
    """(staging bytes, read workers) from the storage backend extra config.

    The staging size is a byte budget (``gds_staging_mib``) because it is
    reserved before the KV pool is sized, when the host pools that fix each
    pool's page bytes do not exist yet.
    """
    extra_config = extra_config or {}
    staging_mib = extra_config.get("gds_staging_mib", DEFAULT_STAGING_MIB)
    workers = extra_config.get("gds_read_workers", DEFAULT_READ_WORKERS)
    for name, value in (
        ("gds_staging_mib", staging_mib),
        ("gds_read_workers", workers),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive int, got {value!r}")
    return staging_mib << 20, workers


def gds_read_config_matches(memory: Any) -> bool:
    """The server configuration the automatic check can turn GDS reads on for."""
    return (
        memory.hicache_host_memory_mode == "buffer_only"
        and memory.hicache_storage_backend == "file"
        and memory.hicache_mem_layout == "page_first"
        and memory.hicache_io_backend == "kernel"
    )


# ---- GPU memory for the staging region ----

_reserved_region: Optional[torch.Tensor] = None
# Bytes reserved before KV sizing, which the KV pool gave up for good.
_reserved_bytes = 0


def kv_pool_has_gds_pools(kv_pool: Any) -> bool:
    """Whether the device KV pool is MLA with a DSA indexer beside it, the
    pools GPU staging exists for. Uses the resolution the host pool group is
    built from, on the pool or the view its layer router wraps."""
    from sglang.srt.mem_cache.device_pool_info import (
        IndexKeyBufferInfo,
        MLABufferInfo,
    )
    from sglang.srt.mem_cache.hicache_storage import PoolName
    from sglang.srt.mem_cache.hybrid_cache.host_pool_config import _host_pool_infos

    router = getattr(kv_pool, "layer_router", None)
    inner = router.wrapped_view() if router is not None else None
    for pool in (kv_pool, inner):
        if pool is None:
            continue
        try:
            _, infos = _host_pool_infos(pool)
        except Exception:
            continue
        if isinstance(infos[PoolName.KV].buffer_info, MLABufferInfo) and any(
            isinstance(info.buffer_info, IndexKeyBufferInfo)
            for name, info in infos.items()
            if name != PoolName.KV
        ):
            return True
    return False


def maybe_reserve_staging_region(
    memory: Any, extra_config: Optional[dict], kv_pool: Any, device: torch.device
) -> None:
    """Allocate the staging region before post-capture KV sizing measures free
    GPU memory, so the KV pool shrinks by it instead of the activation
    headroom. The attach takes it, or releases it if GDS reads stay off; the
    KV pool stays smaller either way, so only a pool set that can use it
    reserves."""
    global _reserved_region, _reserved_bytes
    if envs.SGLANG_HICACHE_GDS_READ.get() is False:
        return
    if not gds_read_config_matches(memory) or not kv_pool_has_gds_pools(kv_pool):
        return
    staging_bytes, _ = gds_read_options(extra_config)
    _reserved_region = torch.empty(
        staging_bytes + GDS_ALIGN_BYTES, dtype=torch.uint8, device=device
    )
    _reserved_bytes = _reserved_region.numel()
    logger.info(
        "HiCache GDS read staging reserved before KV sizing: %.0f MiB",
        staging_bytes / (1 << 20),
    )


def end_staging_reserve() -> int:
    """Drop an unused reservation. Returns the bytes reserved before KV
    sizing (0 if none): what the KV pool gave up if GDS reads stay off."""
    global _reserved_region, _reserved_bytes
    reserved, _reserved_region, _reserved_bytes = _reserved_bytes, None, 0
    return reserved


def cuda_bindings_version() -> str:
    try:
        import cuda.bindings

        return str(cuda.bindings.__version__)
    except Exception:
        return "unknown"


def take_staging_region(nbytes: int, device: torch.device) -> torch.Tensor:
    """A 4 KiB-aligned uint8 region of ``nbytes``, from the reservation when
    there is one large enough."""
    global _reserved_region
    region, _reserved_region = _reserved_region, None
    if region is None or region.numel() < nbytes + GDS_ALIGN_BYTES:
        logger.warning(
            "HiCache GDS read staging (%.0f MiB) is allocated after KV sizing "
            "and uses activation headroom.",
            nbytes / (1 << 20),
        )
        region = torch.empty(nbytes + GDS_ALIGN_BYTES, dtype=torch.uint8, device=device)
    offset = (-region.data_ptr()) % GDS_ALIGN_BYTES
    return region[offset : offset + nbytes]


# ---- staging pools ----


class _SlotAllocator:
    """Token-slot free list, page-granular like ``HostKVCache.alloc``."""

    def __init__(self, size: int, page_size: int):
        self.size = size
        self.page_size = page_size
        self.lock = threading.Lock()
        self.clear()

    def clear(self) -> None:
        with self.lock:
            self.free_slots = torch.arange(self.size, dtype=torch.int64)
            self.release_slots: list[torch.Tensor] = []
            self.num_release_slots = 0
            self.slot_used = torch.zeros(self.size, dtype=torch.bool)

    def available_size(self) -> int:
        return len(self.free_slots) + self.num_release_slots

    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        assert need_size % self.page_size == 0, (
            "The requested size should be a multiple of the page size."
        )
        with self.lock:
            if need_size > self.available_size():
                return None
            if need_size > len(self.free_slots):
                self.free_slots = torch.cat([self.free_slots, *self.release_slots])
                self.release_slots = []
                self.num_release_slots = 0
            select = self.free_slots[:need_size]
            self.free_slots = self.free_slots[need_size:]
            assert not self.slot_used[select].any(), "Double-alloc of staging slots."
            self.slot_used[select] = True
            return select

    def free(self, indices: torch.Tensor) -> int:
        indices = indices.cpu()
        if indices.numel() == 0:
            return 0
        with self.lock:
            assert self.slot_used[indices].all(), "Double-free of staging slots."
            self.slot_used[indices] = False
            self.release_slots.append(indices)
            self.num_release_slots += len(indices)
        return len(indices)


class _StagingPool:
    """A GPU copy of one host pool's ``page_first`` pages, for reads only.

    The load runs the host pool's own ``load_to_device_per_layer`` on a
    shallow copy of it whose page buffer is the staging tensor, so the kernel
    choice, layer mapping and draft layers stay the host pool's.
    """

    dcp_size = 1
    layout = "page_first"
    shared_allocation_domain = None

    def __init__(self, source: Any, page_num: int):
        self.source = source
        self.page_size = source.page_size
        self.layer_num = source.layer_num
        self.page_num = page_num
        self.size = page_num * self.page_size
        # Slots one storage key covers (``l3_page_span``).
        self.storage_page_span = self.page_size
        self._shadow = copy.copy(source)
        self._shadow.pin_memory = False

    def prepare_transfer_indices(self, host_indices, device_indices, io_backend):
        return host_indices, device_indices

    def load_to_device_per_layer_physical(
        self,
        device_pool,
        host_indices,
        device_indices,
        layer_id,
        io_backend,
        *,
        is_draft: bool = False,
    ) -> None:
        self._shadow.load_to_device_per_layer(
            device_pool,
            host_indices,
            device_indices,
            layer_id,
            io_backend,
            is_draft=is_draft,
        )

    def _page_ptrs(self, indices: torch.Tensor, base_ptr: int) -> list[int]:
        assert len(indices) % self.page_size == 0
        pages = (indices[:: self.page_size] // self.page_size).tolist()
        return [base_ptr + page * self.page_stride for page in pages]


class MLAStagingPool(_StagingPool):
    """GPU staging for ``MLATokenToKVPoolHost`` pages; owns the slot ids that
    its KV-derived sidecars reuse."""

    @staticmethod
    def page_stride_of(source: Any) -> int:
        # The caller only enables GDS reads when this is a 4 KiB multiple,
        # so pages stay packed and the per-token row stride stays uniform.
        return source.page_size * source.layout_dim

    def __init__(self, source: Any, region: torch.Tensor, page_num: int):
        super().__init__(source, page_num)
        self.page_bytes = self.page_stride = self.page_stride_of(source)
        self.kv_buffer = (
            region[: page_num * self.page_stride]
            .view(source.dtype)
            .view(self.size, self.layer_num, 1, source.kv_cache_dim)
        )
        self._shadow.kv_buffer = self.kv_buffer
        transposed = self.kv_buffer.transpose(0, 1)
        self._shadow.data_refs = [transposed[i] for i in range(self.layer_num)]
        self._shadow.data_ptrs = None
        self._allocator = _SlotAllocator(self.size, self.page_size)

    def alloc(self, need_size: int) -> Optional[torch.Tensor]:
        return self._allocator.alloc(need_size)

    def free(self, indices: torch.Tensor) -> int:
        return self._allocator.free(indices)

    def available_size(self) -> int:
        return self._allocator.available_size()

    def clear(self) -> None:
        self._allocator.clear()

    def get_page_buffer_meta(self, indices: torch.Tensor):
        ptrs = self._page_ptrs(indices, self.kv_buffer.data_ptr())
        return ptrs, [self.page_bytes] * len(ptrs)


class IndexerStagingPool(_StagingPool):
    """GPU staging for ``DSAIndexerPoolHost`` pages, addressed by the KV
    staging slot ids (``indices_from_pool=KV``); it has no allocator."""

    @staticmethod
    def page_stride_of(source: Any) -> int:
        # An indexer file is not a 4 KiB multiple for GLM-5.3-Flash (101,376 B).
        # Each slot is padded to the next 4 KiB so every cuFile read is aligned
        # in GPU offset, file offset and length: the read asks for the rounded
        # length and the file ends first. The other choice, reading this pool
        # through host memory, would need host slots the write path also uses.
        # The load kernel takes the padded stride as its source page stride.
        return _round_up(
            source.layer_num * source.indexer_page_stride_size, GDS_ALIGN_BYTES
        )

    def __init__(self, source: Any, region: torch.Tensor, page_num: int):
        super().__init__(source, page_num)
        self.page_bytes = source.layer_num * source.indexer_page_stride_size
        self.page_stride = self.page_stride_of(source)
        self.buffer = region[: page_num * self.page_stride].view(
            page_num, self.page_stride
        )
        self._shadow.index_k_with_scale_buffer = self.buffer
        self._shadow.indexer_layout_dim = self.page_stride

    def get_page_buffer_meta(self, indices: torch.Tensor):
        ptrs = self._page_ptrs(indices, self.buffer.data_ptr())
        return ptrs, [self.page_bytes] * len(ptrs)


# ---- cuFile reader ----


class GdsReadJob(NamedTuple):
    path: str
    buf_ptr: int
    size: int


def load_cufile():
    from cuda.bindings import cufile

    return cufile


_driver_lock = threading.Lock()
_opened_drivers: set[int] = set()


def _open_driver(cufile) -> None:
    # Opened once per process and left open; cuFile closes it at exit.
    with _driver_lock:
        if id(cufile) not in _opened_drivers:
            cufile.driver_open()
            _opened_drivers.add(id(cufile))


def _set_worker_device(device_index: Optional[int]) -> None:
    if device_index is not None:
        torch.cuda.set_device(device_index)


class CuFileReader:
    """Reads whole page files into one cuFile-registered region, many at once.

    The aggregate rate grows with the number of reads in flight, so each rank
    runs a pool of worker threads, each doing synchronous ``cufile.read``s.
    """

    def __init__(
        self,
        region: torch.Tensor,
        num_workers: int,
        device_index: Optional[int],
        cufile=None,
    ):
        self._cufile = cufile if cufile is not None else load_cufile()
        _open_driver(self._cufile)
        self.region = region
        self.base_ptr = region.data_ptr()
        self.nbytes = region.numel() * region.element_size()
        self.num_workers = num_workers
        # Set when cufile.read returned None (no byte count to check).
        self.read_returned_none = False
        self._cufile.buf_register(self.base_ptr, self.nbytes, 0)
        self._executor = ThreadPoolExecutor(
            max_workers=num_workers,
            thread_name_prefix="hicache-gds-read",
            initializer=_set_worker_device,
            initargs=(device_index,),
        )

    def read(self, jobs: list[GdsReadJob]) -> list[bool]:
        """Per job, whether the whole file landed at its address. Returns
        only after every read finished, failed ones included, so no read is
        still writing staging when the caller acks or frees it."""
        futures = [self._executor.submit(self._read_one, job) for job in jobs]
        wait(futures, return_when=ALL_COMPLETED)
        results = []
        for job, future in zip(jobs, futures):
            try:
                results.append(future.result())
            except Exception:
                logger.exception("HiCache GDS read of %s failed", job.path)
                results.append(False)
        return results

    def _read_one(self, job: GdsReadJob) -> bool:
        cufile = self._cufile
        read_len = _round_up(job.size, GDS_ALIGN_BYTES)
        buf_offset = job.buf_ptr - self.base_ptr
        if buf_offset < 0 or buf_offset + read_len > self.nbytes:
            logger.error(
                "HiCache GDS read of %s targets [%d, %d) outside the %d B region",
                job.path,
                buf_offset,
                buf_offset + read_len,
                self.nbytes,
            )
            return False
        try:
            fd = os.open(job.path, _OPEN_FLAGS)
        except OSError:
            return False
        try:
            if os.fstat(fd).st_size != job.size:
                return False
            descr = cufile.Descr()
            descr.type = cufile.FileHandleType.OPAQUE_FD
            descr.handle.fd = fd
            handle = cufile.handle_register(descr.ptr)
            try:
                done = cufile.read(handle, self.base_ptr, read_len, 0, buf_offset)
            finally:
                cufile.handle_deregister(handle)
        except Exception:
            logger.warning("HiCache GDS read of %s failed", job.path, exc_info=True)
            return False
        finally:
            os.close(fd)
        if done is None:
            # cuda-bindings 12.9.0-12.9.4 and 13.0.0-13.0.3 return None here.
            if not self.read_returned_none:
                logger.error(
                    "cuda-bindings %s does not return the byte count of cuFile "
                    "read; GDS reads count as failed",
                    cuda_bindings_version(),
                )
            self.read_returned_none = True
            return False
        return done == job.size

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        self._cufile.buf_deregister(self.base_ptr)


STATS_LEVEL_PER_GPU = 3


def read_path_counts(cufile) -> Optional[tuple[int, int]]:
    """(reads, reads that went through POSIX) counted by cuFile in this
    process over all GPUs, or None when its level-3 statistics cannot be read.

    A file system that cannot take the read into GPU memory (WekaFS answers
    the RDMA read with EOPNOTSUPP when its client runs without RDMA) makes
    cuFile fall back to a POSIX read through a host bounce buffer, and the
    read still succeeds; only these counters tell the two paths apart."""
    try:
        stats = cufile.StatsLevel3()
        cufile.get_stats_l3(stats.ptr)
        per_gpu = stats.per_gpu_stats
        reads = sum(int(n) for n in per_gpu.n_total_reads)
        posix = sum(int(n) for n in per_gpu.n_posix_reads)
    except Exception:
        logger.debug("cuFile level-3 statistics are not readable", exc_info=True)
        return None
    return reads, posix


class _PathStats:
    """Turns on cuFile's per-GPU statistics for the probe and restores the
    previous level afterwards."""

    def __init__(self, cufile):
        self._cufile = cufile
        self._previous = None

    def __enter__(self) -> _PathStats:
        try:
            self._previous = self._cufile.get_stats_level()
            if self._previous < STATS_LEVEL_PER_GPU:
                self._cufile.set_stats_level(STATS_LEVEL_PER_GPU)
            self._cufile.stats_start()
        except Exception:
            logger.debug("cuFile statistics could not be started", exc_info=True)
        return self

    def __exit__(self, *exc) -> None:
        if self._previous is None or self._previous >= STATS_LEVEL_PER_GPU:
            return
        try:
            self._cufile.set_stats_level(self._previous)
            if self._previous == 0:
                self._cufile.stats_stop()
        except Exception:
            logger.debug("cuFile statistics level not restored", exc_info=True)


def read_path_of(before, after) -> tuple[str, int, int]:
    """("direct" | "posix" | "unknown", reads, POSIX reads) between two
    ``read_path_counts`` readings."""
    if before is None or after is None:
        return "unknown", 0, 0
    reads, posix = after[0] - before[0], after[1] - before[1]
    if reads <= 0:
        return "unknown", 0, 0
    return ("posix" if posix > 0 else "direct"), reads, posix


class GdsReadStaging:
    """The KV staging pool, its KV-derived sidecar staging pools, and the
    reader over the one region they share."""

    def __init__(
        self,
        kv_pool: MLAStagingPool,
        sidecar_pools: dict[Any, IndexerStagingPool],
        reader: CuFileReader,
    ):
        self.kv_pool = kv_pool
        self.sidecar_pools = sidecar_pools
        self.reader = reader
        # How the last probe's reads reached GPU memory (see read_path_of).
        self.read_path = "unknown"

    @classmethod
    def create(
        cls,
        kv_source: Any,
        sidecar_sources: dict[Any, Any],
        *,
        staging_bytes: int,
        num_workers: int,
        device: torch.device,
        cufile=None,
    ) -> GdsReadStaging:
        bytes_per_page = MLAStagingPool.page_stride_of(kv_source) + sum(
            IndexerStagingPool.page_stride_of(s) for s in sidecar_sources.values()
        )
        page_num = staging_bytes // bytes_per_page
        if page_num < 1:
            raise ValueError(
                f"GDS staging of {staging_bytes} B holds no page of {bytes_per_page} B"
            )
        region = take_staging_region(page_num * bytes_per_page, device)
        offset = page_num * MLAStagingPool.page_stride_of(kv_source)
        kv_pool = MLAStagingPool(kv_source, region[:offset], page_num)
        sidecar_pools = {}
        for name, source in sidecar_sources.items():
            end = offset + page_num * IndexerStagingPool.page_stride_of(source)
            sidecar_pools[name] = IndexerStagingPool(
                source, region[offset:end], page_num
            )
            offset = end
        device_index = region.device.index if region.is_cuda else None
        reader = CuFileReader(region, num_workers, device_index, cufile=cufile)
        return cls(kv_pool, sidecar_pools, reader)

    def probe(
        self,
        storage_dir: str,
        tag: Optional[str] = None,
        require_direct: bool = True,
    ) -> Optional[str]:
        """Read one file of real page size per pool (KV page, indexer file)
        through cuFile into that pool's last slot, the far end of the
        registered region, and compare the bytes after a stream copy. With
        ``require_direct`` the reads must also have gone straight into GPU
        memory, not through cuFile's POSIX fallback. None on success, else
        why it failed. The files are removed afterwards."""
        tag = tag or f"{socket.gethostname()}-{os.getpid()}-{uuid.uuid4().hex}"
        version = cuda_bindings_version()
        pools = [("kv", self.kv_pool)]
        pools += [(str(name), pool) for name, pool in self.sidecar_pools.items()]
        paths, jobs, expected = [], [], []
        try:
            for name, pool in pools:
                last = (pool.page_num - 1) * pool.page_size
                slots = torch.arange(last, last + pool.page_size)
                (ptr,), (size,) = pool.get_page_buffer_meta(slots)
                data = os.urandom(size)
                path = os.path.join(storage_dir, f".gds-probe-{tag}-{name}.bin")
                paths.append(path)
                with open(path, "wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                jobs.append(GdsReadJob(path, ptr, size))
                expected.append((name, ptr - self.reader.base_ptr, data))
            with _PathStats(self.reader._cufile):
                before = read_path_counts(self.reader._cufile)
                ok = self.reader.read(jobs)
                after = read_path_counts(self.reader._cufile)
            self.read_path, reads, posix = read_path_of(before, after)
            if self.reader.read_returned_none:
                return (
                    f"cuda-bindings {version} does not return the byte count "
                    "of cuFile read"
                )
            for (name, _, _), done in zip(expected, ok):
                if not done:
                    return (
                        f"cuFile read of the {name} probe file failed "
                        f"(cuda-bindings {version})"
                    )
            for name, offset, data in expected:
                got = self.reader.region[offset : offset + len(data)].cpu()
                if got.numpy().tobytes() != data:
                    return (
                        f"the {name} probe bytes differ after the cuFile read "
                        f"into its last slot (cuda-bindings {version})"
                    )
            if require_direct and self.read_path == "posix":
                return (
                    f"cuFile fell back to POSIX reads through a host bounce "
                    f"buffer for {posix} of {reads} probe reads; the file "
                    f"system does not take reads straight into GPU memory here"
                )
            if require_direct and self.read_path == "unknown":
                return (
                    "cuFile statistics do not show how the probe reads reached "
                    f"GPU memory (cuda-bindings {version})"
                )
            return None
        except Exception as error:
            return f"probe failed: {error!r} (cuda-bindings {version})"
        finally:
            for path in paths:
                try:
                    os.remove(path)
                except OSError:
                    pass

    def clear(self) -> None:
        self.kv_pool.clear()

    def close(self) -> None:
        self.reader.close()
