"""
CPU unit tests for HiCache direct storage -> GPU reads (cuFile / GDS) in
buffer_only mode: staging slot allocation and release, page addresses and
padding, the parallel reader against a fake cuFile, the file backend's staging
read, the controller's routing and ack count, and the startup decision.

cuFile is replaced by a fake that reads the registered file descriptor into the
region's (CPU) memory, so these tests need neither CUDA nor GDS.
Run with:
    python3 -m pytest test/registered/unit/mem_cache/test_hicache_gds_read_unit.py -v
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import ctypes
import itertools
import os
import shutil
import socket
import tempfile
import threading
import time
import unittest
from queue import Queue
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.buffer_mode.pipeline import BufferModePipeline
from sglang.srt.mem_cache.hicache_storage import (
    STORAGE_BATCH_SIZE,
    HiCacheFile,
    HiCacheStorageConfig,
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.l2_transfer import L2Transfer
from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.storage.file import gds_read
from sglang.srt.mem_cache.storage.file.gds_read import (
    GDS_ALIGN_BYTES,
    CuFileReader,
    GdsReadJob,
    GdsReadStaging,
    IndexerStagingPool,
    MLAStagingPool,
)

PAGE = 4


def _same_file(path, fd):
    a, b = os.stat(path), os.fstat(fd)
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _pread_buffered(fd, size, offset):
    """Read like a page-cache read even though the reader opened ``fd`` with
    O_DIRECT: on Linux an O_DIRECT pread into an unaligned Python buffer fails
    with EINVAL, so read through a second, buffered open of the same file."""
    proc_path = f"/proc/self/fd/{fd}"
    if not os.path.exists(proc_path):
        return os.pread(fd, size, offset)
    plain = os.open(proc_path, os.O_RDONLY)
    try:
        return os.pread(plain, size, offset)
    finally:
        os.close(plain)


class FakeCuFile:
    """cuFile stand-in: ``read`` copies the registered fd's bytes into the
    (CPU) target address, short at EOF like a real read."""

    class FileHandleType:
        OPAQUE_FD = 1

    def __init__(
        self,
        *,
        fail_paths=(),
        short_by=0,
        delay_s=0.0,
        return_none=False,
        posix=False,
        stats=True,
    ):
        self.fail_paths = list(fail_paths)
        self.short_by = short_by
        self.delay_s = delay_s
        # cuda-bindings 12.9.0-12.9.4 / 13.0.0-13.0.3 return None from read.
        self.return_none = return_none
        # Count reads as cuFile's POSIX fallback; stats=False: level-3
        # statistics cannot be read.
        self.posix = posix
        self.stats = stats
        self.stats_level = 0
        self.stats_started = False
        self.level_history = []
        self.n_total_reads = 0
        self.n_posix_reads = 0
        self.reads = []
        self.registered = []
        self.deregistered = []
        self.open_handles = 0
        self.max_in_flight = 0
        self._in_flight = 0
        self._lock = threading.Lock()
        self._handles = {}
        self._descrs = {}
        self._ids = itertools.count(1)
        fake = self

        class Descr:
            def __init__(self):
                self.type = None
                self.handle = SimpleNamespace(fd=-1)
                self.ptr = next(fake._ids)
                fake._descrs[self.ptr] = self

        self.Descr = Descr
        self._stats_objs = {}

        class StatsLevel3:
            def __init__(self):
                self.ptr = next(fake._ids)
                self.per_gpu_stats = SimpleNamespace(
                    n_total_reads=[0] * 16, n_posix_reads=[0] * 16
                )
                fake._stats_objs[self.ptr] = self

        self.StatsLevel3 = StatsLevel3

    def driver_open(self):
        pass

    def get_stats_level(self):
        return self.stats_level

    def set_stats_level(self, level):
        self.stats_level = level
        self.level_history.append(level)

    def stats_start(self):
        self.stats_started = True

    def stats_stop(self):
        self.stats_started = False

    def get_stats_l3(self, ptr):
        if not self.stats or self.stats_level < 3 or not self.stats_started:
            raise RuntimeError("cuFile stats unavailable")
        obj = self._stats_objs.pop(ptr)
        with self._lock:
            obj.per_gpu_stats.n_total_reads[0] = self.n_total_reads
            obj.per_gpu_stats.n_posix_reads[0] = self.n_posix_reads

    def buf_register(self, ptr, length, flags):
        self.registered.append((ptr, length, flags))

    def buf_deregister(self, ptr):
        self.deregistered.append(ptr)

    def handle_register(self, descr_ptr):
        descr = self._descrs.pop(descr_ptr)
        assert descr.type == self.FileHandleType.OPAQUE_FD
        handle = next(self._ids)
        with self._lock:
            self._handles[handle] = descr.handle.fd
            self.open_handles += 1
        return handle

    def handle_deregister(self, handle):
        with self._lock:
            del self._handles[handle]
            self.open_handles -= 1

    def read(self, handle, base, size, file_offset, buf_offset):
        # The reader keeps every read aligned in length and GPU offset.
        assert size % GDS_ALIGN_BYTES == 0 and buf_offset % GDS_ALIGN_BYTES == 0
        with self._lock:
            self._in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self._in_flight)
        try:
            fd = self._handles[handle]
            if self.delay_s:
                time.sleep(self.delay_s)
            if any(_same_file(p, fd) for p in self.fail_paths):
                return -5
            data = _pread_buffered(fd, size, file_offset)
            data = data[: max(0, len(data) - self.short_by)]
            ctypes.memmove(base + buf_offset, data, len(data))
            with self._lock:
                self.reads.append((size, buf_offset, os.fstat(fd).st_size))
                if self.stats_started and self.stats_level >= 3:
                    self.n_total_reads += 1
                    self.n_posix_reads += int(self.posix)
            return None if self.return_none else len(data)
        finally:
            with self._lock:
                self._in_flight -= 1


class _RecordingMLAHost(MLATokenToKVPoolHost):
    def load_to_device_per_layer(
        self, device_pool, host_indices, device_indices, layer_id, io, *, is_draft=False
    ):
        self.loads.append((self.kv_buffer, layer_id, is_draft))


def _mla_source(
    layer_num=2, kv_cache_dim=128, dtype=torch.float32, page_size=PAGE, cls=None
):
    """An MLA host pool shell carrying only what staging and its checks read."""
    pool = object.__new__(cls or MLATokenToKVPoolHost)
    pool.page_size = page_size
    pool.layer_num = layer_num
    pool.kv_cache_dim = kv_cache_dim
    pool.dtype = dtype
    pool.layout = "page_first"
    pool.token_stride_size = kv_cache_dim * dtype.itemsize
    pool.layout_dim = pool.token_stride_size * layer_num
    pool._is_dummy = False
    pool._native_buffers = None
    pool.pin_memory = True
    pool.kv_buffer = "host kv buffer"
    pool.data_refs = "host refs"
    pool.loads = []
    return pool


def _indexer_source(layer_num=3, stride=1000, page_size=PAGE):
    pool = object.__new__(DSAIndexerPoolHost)
    pool.page_size = page_size
    pool.layer_num = layer_num
    pool.indexer_page_stride_size = stride
    pool.indexer_layout_dim = stride * layer_num
    pool.layout = "page_first"
    pool.storage_pages_per_key = 1
    pool._is_dummy = False
    pool.pin_memory = True
    pool.index_k_with_scale_buffer = "host index buffer"
    return pool


def _staging(page_num=8, cufile=None, workers=4):
    kv = _mla_source(cls=_RecordingMLAHost)
    idx = _indexer_source()
    per_page = MLAStagingPool.page_stride_of(kv)
    per_page += IndexerStagingPool.page_stride_of(idx)
    return GdsReadStaging.create(
        kv,
        {PoolName.INDEXER: idx},
        staging_bytes=page_num * per_page + 100,
        num_workers=workers,
        device=torch.device("cpu"),
        cufile=cufile or FakeCuFile(),
    )


def _config(model="gdsmodel", extra_config=None):
    return HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=True,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name=model,
        extra_config=extra_config,
    )


class TestStagingPools(unittest.TestCase):
    def setUp(self):
        self.staging = _staging()
        self.addCleanup(self.staging.close)

    def test_geometry_and_padding(self):
        kv = self.staging.kv_pool
        idx = self.staging.sidecar_pools[PoolName.INDEXER]
        self.assertEqual(kv.page_num, 8)
        self.assertEqual(kv.size, 8 * PAGE)
        self.assertEqual(kv.page_stride, GDS_ALIGN_BYTES)
        self.assertEqual(tuple(kv.kv_buffer.shape), (8 * PAGE, 2, 1, 128))
        # 3 layers x 1000 B = 3000 B per file, padded to one 4 KiB slot.
        self.assertEqual(idx.page_bytes, 3000)
        self.assertEqual(idx.page_stride, GDS_ALIGN_BYTES)
        self.assertEqual(self.staging.reader.nbytes, 8 * 2 * GDS_ALIGN_BYTES)
        self.assertEqual(self.staging.reader.base_ptr % GDS_ALIGN_BYTES, 0)

    def test_page_meta_addresses(self):
        kv = self.staging.kv_pool
        idx = self.staging.sidecar_pools[PoolName.INDEXER]
        slots = torch.cat([torch.arange(8, 12), torch.arange(20, 24)])
        ptrs, sizes = kv.get_page_buffer_meta(slots)
        base = kv.kv_buffer.data_ptr()
        self.assertEqual(ptrs, [base + 2 * 4096, base + 5 * 4096])
        self.assertEqual(sizes, [4096, 4096])
        ptrs, sizes = idx.get_page_buffer_meta(slots)
        base = idx.buffer.data_ptr()
        self.assertEqual(ptrs, [base + 2 * 4096, base + 5 * 4096])
        self.assertEqual(sizes, [3000, 3000])

    def test_alloc_free_and_clear(self):
        kv = self.staging.kv_pool
        a = kv.alloc(3 * PAGE)
        b = kv.alloc(5 * PAGE)
        self.assertEqual(kv.available_size(), 0)
        self.assertIsNone(kv.alloc(PAGE))
        kv.free(a)
        self.assertEqual(kv.available_size(), 3 * PAGE)
        with self.assertRaises(AssertionError):
            kv.free(a)
        c = kv.alloc(3 * PAGE)
        self.assertTrue(torch.equal(c.sort().values, a.sort().values))
        kv.clear()
        self.assertEqual(kv.available_size(), kv.size)
        del b

    def test_allocation_order_is_deterministic(self):
        def run():
            s = _staging()
            try:
                pool = s.kv_pool
                x = pool.alloc(2 * PAGE)
                y = pool.alloc(3 * PAGE)
                pool.free(x)
                z = pool.alloc(4 * PAGE)
                return [x.tolist(), y.tolist(), z.tolist()]
            finally:
                s.close()

        self.assertEqual(run(), run())

    def test_load_runs_host_pool_code_on_staging(self):
        kv = self.staging.kv_pool
        kv.load_to_device_per_layer_physical(
            None, None, None, 1, "kernel", is_draft=True
        )
        self.assertIs(kv.source.loads[-1][0], kv.kv_buffer)
        self.assertEqual(kv.source.loads[-1][1:], (1, True))
        # The host pool itself keeps its buffers.
        self.assertEqual(kv.source.kv_buffer, "host kv buffer")
        idx = self.staging.sidecar_pools[PoolName.INDEXER]
        self.assertIs(idx._shadow.index_k_with_scale_buffer, idx.buffer)
        self.assertEqual(idx._shadow.indexer_layout_dim, GDS_ALIGN_BYTES)
        self.assertEqual(idx.source.indexer_layout_dim, 3000)

    def test_too_small_budget_raises(self):
        with self.assertRaises(ValueError):
            GdsReadStaging.create(
                _mla_source(),
                {},
                staging_bytes=100,
                num_workers=1,
                device=torch.device("cpu"),
                cufile=FakeCuFile(),
            )

    def test_reserved_region_is_used(self):
        gds_read._reserved_region = torch.empty(1 << 20, dtype=torch.uint8)
        reserved_ptr = gds_read._reserved_region.data_ptr()
        region = gds_read.take_staging_region(8192, torch.device("cpu"))
        self.assertIsNone(gds_read._reserved_region)
        self.assertEqual(region.data_ptr() % GDS_ALIGN_BYTES, 0)
        self.assertLess(region.data_ptr() - reserved_ptr, GDS_ALIGN_BYTES)

    def test_reservation_needs_mla_with_indexer(self):
        memory = SimpleNamespace(
            hicache_host_memory_mode="buffer_only",
            hicache_storage_backend="file",
            hicache_mem_layout="page_first",
            hicache_io_backend="kernel",
        )
        extra = {"gds_staging_mib": 1}
        cpu = torch.device("cpu")
        self.addCleanup(gds_read.end_staging_reserve)
        self.assertFalse(gds_read.kv_pool_has_gds_pools(object()))
        with envs.SGLANG_HICACHE_GDS_READ.override(None):
            with mock.patch.object(
                gds_read, "kv_pool_has_gds_pools", return_value=False
            ):
                gds_read.maybe_reserve_staging_region(memory, extra, "pool", cpu)
            self.assertIsNone(gds_read._reserved_region)
            self.assertEqual(gds_read.end_staging_reserve(), 0)
            with mock.patch.object(
                gds_read, "kv_pool_has_gds_pools", return_value=True
            ):
                gds_read.maybe_reserve_staging_region(memory, extra, "pool", cpu)
            self.assertIsNotNone(gds_read._reserved_region)
        # Taking the region keeps the count: the KV pool still gave it up.
        gds_read.take_staging_region(4096, cpu)
        self.assertEqual(gds_read.end_staging_reserve(), (1 << 20) + GDS_ALIGN_BYTES)
        self.assertEqual(gds_read.end_staging_reserve(), 0)
        with envs.SGLANG_HICACHE_GDS_READ.override(False), mock.patch.object(
            gds_read, "kv_pool_has_gds_pools", return_value=True
        ):
            gds_read.maybe_reserve_staging_region(memory, extra, "pool", cpu)
        self.assertIsNone(gds_read._reserved_region)

    def test_options(self):
        self.assertEqual(gds_read.gds_read_options(None), (1024 << 20, 32))
        self.assertEqual(
            gds_read.gds_read_options({"gds_staging_mib": 2, "gds_read_workers": 4}),
            (2 << 20, 4),
        )
        with self.assertRaises(ValueError):
            gds_read.gds_read_options({"gds_read_workers": 0})


class TestCuFileReader(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        backing = torch.zeros(9 * GDS_ALIGN_BYTES, dtype=torch.uint8)
        offset = (-backing.data_ptr()) % GDS_ALIGN_BYTES
        self.region = backing[offset : offset + 8 * GDS_ALIGN_BYTES]

    def _file(self, name, size, seed):
        data = bytes((seed + i) % 256 for i in range(size))
        path = os.path.join(self.dir, name)
        with open(path, "wb") as f:
            f.write(data)
        return path, data

    def _reader(self, cufile, workers=4):
        reader = CuFileReader(self.region, workers, None, cufile=cufile)
        self.addCleanup(reader.close)
        return reader

    def test_reads_land_at_their_slots(self):
        fake = FakeCuFile()
        reader = self._reader(fake)
        base = reader.base_ptr
        a, data_a = self._file("a.bin", 4096, 1)
        b, data_b = self._file("b.bin", 3000, 2)  # unaligned: padded slot
        ok = reader.read(
            [GdsReadJob(a, base + 4096, 4096), GdsReadJob(b, base + 3 * 4096, 3000)]
        )
        self.assertEqual(ok, [True, True])
        raw = self.region.numpy().tobytes()
        self.assertEqual(raw[4096:8192], data_a)
        self.assertEqual(raw[3 * 4096 : 3 * 4096 + 3000], data_b)
        self.assertEqual(fake.registered, [(base, 8 * 4096, 0)])
        self.assertEqual(fake.open_handles, 0)

    def test_failures_are_per_page(self):
        bad, _ = self._file("bad.bin", 4096, 3)
        fake = FakeCuFile(fail_paths=[bad])
        reader = self._reader(fake)
        base = reader.base_ptr
        good, _ = self._file("good.bin", 4096, 4)
        wrong_size, _ = self._file("wrong.bin", 4000, 5)
        jobs = [
            GdsReadJob(good, base, 4096),
            GdsReadJob(bad, base + 4096, 4096),
            GdsReadJob(os.path.join(self.dir, "missing.bin"), base + 2 * 4096, 4096),
            GdsReadJob(wrong_size, base + 3 * 4096, 4096),
        ]
        self.assertEqual(reader.read(jobs), [True, False, False, False])
        self.assertEqual(fake.open_handles, 0)

    def test_short_read_fails(self):
        reader = self._reader(FakeCuFile(short_by=8))
        path, _ = self._file("short.bin", 4096, 6)
        job = GdsReadJob(path, reader.base_ptr, 4096)
        self.assertEqual(reader.read([job]), [False])

    def test_cufile_exception_fails_page(self):
        fake = FakeCuFile()
        fake.read = mock.Mock(side_effect=RuntimeError("cuFile error"))
        reader = self._reader(fake)
        path, _ = self._file("x.bin", 4096, 7)
        job = GdsReadJob(path, reader.base_ptr, 4096)
        self.assertEqual(reader.read([job]), [False])
        self.assertEqual(fake.open_handles, 0)

    def test_out_of_region_job_fails(self):
        fake = FakeCuFile()
        reader = self._reader(fake)
        path, _ = self._file("x.bin", 4096, 8)
        job = GdsReadJob(path, reader.base_ptr + 8 * 4096, 4096)
        self.assertEqual(reader.read([job]), [False])
        self.assertEqual(fake.reads, [])

    def test_read_without_byte_count_fails(self):
        reader = self._reader(FakeCuFile(return_none=True))
        path, _ = self._file("x.bin", 4096, 9)
        job = GdsReadJob(path, reader.base_ptr, 4096)
        self.assertEqual(reader.read([job]), [False])
        self.assertTrue(reader.read_returned_none)

    def test_read_returns_after_every_job(self):
        reader = self._reader(FakeCuFile(), workers=2)
        finished = threading.Event()

        def read_one(job):
            if job.size == 1:
                raise RuntimeError("worker failure")
            time.sleep(0.1)
            finished.set()
            return True

        reader._read_one = read_one
        jobs = [GdsReadJob("a", 0, 1), GdsReadJob("b", 0, 2)]
        self.assertEqual(reader.read(jobs), [False, True])
        self.assertTrue(finished.is_set())

    def test_reads_run_in_parallel(self):
        fake = FakeCuFile(delay_s=0.05)
        reader = self._reader(fake, workers=4)
        jobs = []
        for i in range(8):
            path, _ = self._file(f"p{i}.bin", 4096, i)
            jobs.append(GdsReadJob(path, reader.base_ptr + i * 4096, 4096))
        self.assertEqual(reader.read(jobs), [True] * 8)
        self.assertGreaterEqual(fake.max_in_flight, 2)
        self.assertLessEqual(fake.max_in_flight, 4)

    def test_close_deregisters(self):
        fake = FakeCuFile()
        reader = CuFileReader(self.region, 2, None, cufile=fake)
        reader.close()
        self.assertEqual(fake.deregistered, [reader.base_ptr])

    def test_probe_reads_page_sized_files_into_last_slots(self):
        fake = FakeCuFile()
        staging = _staging(cufile=fake)
        self.addCleanup(staging.close)
        self.assertIsNone(staging.probe(self.dir))
        self.assertEqual(os.listdir(self.dir), [])
        # 8 pages: last KV slot at 7 x 4 KiB, last indexer slot after the
        # 8-page KV region; files of a KV page and of an indexer page.
        # (read length, region offset, file size)
        self.assertEqual(
            sorted(fake.reads), [(4096, 7 * 4096, 4096), (4096, 15 * 4096, 3000)]
        )

    def test_probe_failures_name_the_bindings_version(self):
        version = mock.patch.object(
            gds_read, "cuda_bindings_version", return_value="13.0.3"
        )
        with version:
            bad = _staging(cufile=FakeCuFile(short_by=1))
            self.addCleanup(bad.close)
            reason = bad.probe(self.dir)
            self.assertIn("failed", reason)
            self.assertIn("13.0.3", reason)
            none = _staging(cufile=FakeCuFile(return_none=True))
            self.addCleanup(none.close)
            reason = none.probe(self.dir)
            self.assertIn("byte count", reason)
            self.assertIn("13.0.3", reason)
        self.assertEqual(os.listdir(self.dir), [])

    def test_probe_detects_wrong_bytes(self):
        class Corrupting(FakeCuFile):
            def read(self, handle, base, size, file_offset, buf_offset):
                done = super().read(handle, base, size, file_offset, buf_offset)
                ctypes.memset(base + buf_offset, 0, 16)
                return done

        staging = _staging(cufile=Corrupting())
        self.addCleanup(staging.close)
        self.assertIn("differ", staging.probe(self.dir))

    def test_probe_needs_direct_reads_unless_forced(self):
        fallback = FakeCuFile(posix=True)
        staging = _staging(cufile=fallback)
        self.addCleanup(staging.close)
        reason = staging.probe(self.dir)
        self.assertIn("POSIX", reason)
        self.assertIn("2 of 2", reason)
        self.assertEqual(staging.read_path, "posix")
        # Forced on (SGLANG_HICACHE_GDS_READ=1): the fallback is accepted.
        self.assertIsNone(staging.probe(self.dir, require_direct=False))
        self.assertEqual(os.listdir(self.dir), [])

    def test_probe_reports_direct_reads(self):
        staging = _staging(cufile=FakeCuFile())
        self.addCleanup(staging.close)
        self.assertIsNone(staging.probe(self.dir))
        self.assertEqual(staging.read_path, "direct")

    def test_probe_without_stats_cannot_prove_direct(self):
        staging = _staging(cufile=FakeCuFile(stats=False))
        self.addCleanup(staging.close)
        self.assertIn("statistics", staging.probe(self.dir))
        self.assertEqual(staging.read_path, "unknown")
        self.assertIsNone(staging.probe(self.dir, require_direct=False))

    def test_probe_restores_stats_level(self):
        fake = FakeCuFile()
        staging = _staging(cufile=fake)
        self.addCleanup(staging.close)
        staging.probe(self.dir)
        self.assertEqual(fake.level_history, [3, 0])
        self.assertFalse(fake.stats_started)
        # A level the operator already raised is left alone.
        fake.level_history.clear()
        fake.stats_level = 3
        staging.probe(self.dir)
        self.assertEqual(fake.level_history, [])
        self.assertEqual(fake.stats_level, 3)

    def test_read_path_of(self):
        self.assertEqual(gds_read.read_path_of((5, 1), (9, 1)), ("direct", 4, 0))
        self.assertEqual(gds_read.read_path_of((5, 1), (9, 3)), ("posix", 4, 2))
        self.assertEqual(gds_read.read_path_of((5, 1), (5, 1))[0], "unknown")
        self.assertEqual(gds_read.read_path_of(None, (5, 1))[0], "unknown")

    def test_probe_tags_are_unique(self):
        staging = _staging()
        self.addCleanup(staging.close)
        seen = []
        real_open = open

        def spy(path, *args, **kwargs):
            seen.append(os.path.basename(path))
            return real_open(path, *args, **kwargs)

        with mock.patch("builtins.open", spy):
            staging.probe(self.dir)
            staging.probe(self.dir)
        self.assertEqual(len(set(seen)), len(seen))
        self.assertTrue(all(socket.gethostname() in name for name in seen))


class TestFileBackendStagingRead(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        with envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(self.dir):
            self.backend = HiCacheFile(_config())
        self.staging = _staging()
        self.addCleanup(self.staging.close)
        self.backend.attach_gds_reader(
            self.staging.reader,
            {PoolName.KV: self.staging.kv_pool, **self.staging.sidecar_pools},
        )

    def test_pages_land_in_staging_with_host_path_bytes(self):
        kv = self.staging.kv_pool
        idx = self.staging.sidecar_pools[PoolName.INDEXER]
        keys = ["k0", "k1", "k2"]
        kv_pages, idx_pages = {}, {}
        for i, key in enumerate(keys):
            kv_pages[key] = torch.randint(0, 256, (4096,), dtype=torch.uint8)
            self.assertTrue(self.backend.set(key, kv_pages[key]))
            if key != "k1":
                idx_pages[key] = torch.randint(0, 256, (3000,), dtype=torch.uint8)
                self.assertTrue(self.backend.set(f"{key}.indexer", idx_pages[key]))
        slots = kv.alloc(3 * PAGE)
        transfers = [
            PoolTransfer(name=name, host_indices=slots, keys=keys)
            for name in (PoolName.KV, PoolName.INDEXER)
        ]
        results = self.backend.batch_get_to_staging(transfers)
        self.assertEqual(results[PoolName.KV], [True, True, True])
        self.assertEqual(results[PoolName.INDEXER], [True, False, True])
        kv_raw = kv.kv_buffer.view(torch.uint8).view(-1)
        idx_raw = idx.buffer.view(-1)
        for i, key in enumerate(keys):
            page = int(slots[i * PAGE]) // PAGE
            got = kv_raw[page * 4096 : (page + 1) * 4096]
            self.assertTrue(torch.equal(got, kv_pages[key]))
            if key in idx_pages:
                got = idx_raw[page * 4096 : page * 4096 + 3000]
                self.assertTrue(torch.equal(got, idx_pages[key]))

    def test_unregistered_pool_or_bad_indices_fail(self):
        slots = self.staging.kv_pool.alloc(PAGE)
        results = self.backend.batch_get_to_staging(
            [
                PoolTransfer(name=PoolName.MAMBA, host_indices=slots, keys=["a"]),
                PoolTransfer(name=PoolName.KV, host_indices=slots, keys=["a", "b"]),
            ]
        )
        self.assertEqual(results[PoolName.MAMBA], [False])
        self.assertEqual(results[PoolName.KV], [False, False])


def _bare_controller(staging):
    """A HybridCacheController shell wired to a staging set, no __init__."""
    ctrl = object.__new__(HybridCacheController)
    ctrl.gds_read = staging
    ctrl.page_size = PAGE
    ctrl.host_memory_mode = "buffer_only"
    kv_host = SimpleNamespace(name="kv host", free=mock.Mock())
    idx_host = SimpleNamespace(name="indexer host")
    mamba_host = SimpleNamespace(name="mamba host")
    anchor = SimpleNamespace(name=PoolName.KV, host_pool=kv_host)
    ctrl.mem_pool_host = SimpleNamespace(
        anchor_entry=anchor,
        entry_map={
            PoolName.KV: anchor,
            PoolName.INDEXER: SimpleNamespace(
                name=PoolName.INDEXER, host_pool=idx_host
            ),
            PoolName.MAMBA: SimpleNamespace(name=PoolName.MAMBA, host_pool=mamba_host),
        },
        free=kv_host.free,
    )
    ctrl.trailing_syncs = []
    ctrl._sync_prefetch_trailing_keys = lambda op, n: ctrl.trailing_syncs.append(n)
    return ctrl


def _operation(num_pages, pool_transfers=None):
    op = PrefetchOperation(
        CacheRequestHandle("req", 0),
        list(range(num_pages * PAGE)),
        pool_transfers=pool_transfers,
    )
    op.hash_value = [f"h{i}" for i in range(num_pages)]
    return op


class TestControllerRouting(unittest.TestCase):
    def setUp(self):
        self.staging = _staging()
        self.addCleanup(self.staging.close)
        self.ctrl = _bare_controller(self.staging)

    def test_bounce_allocation_uses_staging(self):
        ctrl, kv = self.ctrl, self.staging.kv_pool
        op = _operation(3)
        evict = mock.Mock()
        indices, tokens = ctrl.allocate_storage_hit(
            op, 3 * PAGE, allow_partial=False, min_tokens=PAGE, evict_host=evict
        )
        self.assertEqual(tokens, 3 * PAGE)
        self.assertEqual(len(indices), 3 * PAGE)
        self.assertEqual(kv.available_size(), kv.size - 3 * PAGE)
        self.assertEqual(ctrl.trailing_syncs, [3 * PAGE])
        # Full staging: no eviction attempt, no partial bounce.
        indices2, _ = ctrl.allocate_storage_hit(
            op, 6 * PAGE, allow_partial=False, min_tokens=PAGE, evict_host=evict
        )
        self.assertIsNone(indices2)
        evict.assert_not_called()
        self.assertIs(ctrl.prefetch_bounce_pool, kv)
        ctrl.free_prefetch_host_buffers(op, indices)
        self.assertEqual(kv.available_size(), kv.size)
        ctrl.mem_pool_host.free.assert_not_called()

    def test_capacity_gates_follow_staging(self):
        ctrl, kv = self.ctrl, self.staging.kv_pool
        self.assertTrue(ctrl.can_fit_prefetch_host_buffers(None, kv.size))
        self.assertFalse(ctrl.can_fit_prefetch_host_buffers(None, kv.size + PAGE))
        self.assertFalse(ctrl.prefetch_rate_limited())
        held = kv.alloc(6 * PAGE)  # 24 of 32 slots, under int(0.9 * 32) = 28
        self.assertFalse(ctrl.prefetch_rate_limited())
        held2 = kv.alloc(PAGE)
        self.assertTrue(ctrl.prefetch_rate_limited())
        kv.free(held)
        kv.free(held2)

    def test_load_sources_switch_to_staging(self):
        ctrl = self.ctrl
        entries = ctrl.mem_pool_host.entry_map
        idx = torch.arange(PAGE)

        def l2(host_pool):
            return L2Transfer(host_pool, "device", idx, idx)

        transfers = [
            l2(entries[PoolName.KV].host_pool),
            l2(entries[PoolName.INDEXER].host_pool),
            l2(entries[PoolName.MAMBA].host_pool),
        ]
        pool_transfers = [
            PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.KV),
            PoolTransfer(name=PoolName.MAMBA),
        ]
        out = ctrl._gds_load_sources(transfers, pool_transfers)
        self.assertIs(out[0].host_pool, self.staging.kv_pool)
        self.assertIs(out[1].host_pool, self.staging.sidecar_pools[PoolName.INDEXER])
        self.assertIs(out[2].host_pool, entries[PoolName.MAMBA].host_pool)
        with self.assertRaises(RuntimeError):
            ctrl._gds_load_sources(
                transfers,
                [PoolTransfer(name=PoolName.SWA, indices_from_pool=PoolName.KV)],
            )

    def _backend(self, failing_pages=()):
        failing = set(failing_pages)
        calls = []

        def batch_get_to_staging(transfers, extra_info=None):
            calls.append(transfers)
            return {
                t.name: [
                    not (t.name == PoolName.INDEXER and k in failing) for k in t.keys
                ]
                for t in transfers
            }

        return SimpleNamespace(batch_get_to_staging=batch_get_to_staging), calls

    def test_kv_batch_hit_is_leading_run_of_all_pools(self):
        ctrl = self.ctrl
        ctrl.storage_backend, calls = self._backend(failing_pages={"h2"})
        op = _operation(4)
        hits = ctrl._page_transfer_kv_batch(
            op,
            op.hash_value,
            torch.arange(4 * PAGE),
            HiCacheStorageExtraInfo(),
            [PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.KV)],
        )
        self.assertEqual(hits, 2)
        self.assertEqual([t.name for t in calls[0]], [PoolName.KV, PoolName.INDEXER])

    def test_ack_count_is_one_per_batch_despite_failures(self):
        ctrl = self.ctrl
        num_pages = 2 * STORAGE_BATCH_SIZE + 5
        ctrl.storage_backend, _ = self._backend(failing_pages={"h130"})
        ctrl.storage_stop_event = threading.Event()
        ctrl.prefetch_sync_queue = Queue()
        op = _operation(
            num_pages,
            [PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.KV)],
        )
        op.host_indices = torch.arange(num_pages * PAGE)
        completed = HiCacheController._page_transfer(ctrl, op)
        self.assertEqual(completed, 130)
        acks = list(ctrl.prefetch_sync_queue.queue)
        self.assertEqual(len(acks), 3)
        self.assertEqual(
            [a.completed_tokens for a in acks],
            [STORAGE_BATCH_SIZE * PAGE, 130 * PAGE, 130 * PAGE],
        )

    def test_read_bounce_frees_go_to_staging_and_writes_to_host(self):
        kv = self.staging.kv_pool
        cc = SimpleNamespace(
            prefetch_bounce_pool=kv,
            mem_pool_host=SimpleNamespace(free=mock.Mock(), entry_map={}),
        )
        pipeline = SimpleNamespace(_cache=SimpleNamespace(cache_controller=cc))
        bounce = kv.alloc(2 * PAGE)
        BufferModePipeline._free_staging_now(pipeline, bounce, [], read_bounce=True)
        self.assertEqual(kv.available_size(), kv.size)
        cc.mem_pool_host.free.assert_not_called()
        write = torch.arange(PAGE)
        BufferModePipeline._free_staging_now(pipeline, write, [])
        cc.mem_pool_host.free.assert_called_once_with(write)


class TestStartupDecision(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        with envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(self.dir):
            self.backend = HiCacheFile(_config())
        kv = _mla_source(
            page_size=64, kv_cache_dim=512, dtype=torch.uint8, layer_num=12
        )
        idx = _indexer_source(page_size=64, layer_num=12, stride=8448)
        mamba = object.__new__(MambaPoolHost)
        self.kv, self.idx = kv, idx
        anchor = SimpleNamespace(name=PoolName.KV, host_pool=kv)
        self.entries = [
            anchor,
            SimpleNamespace(name=PoolName.INDEXER, host_pool=idx),
            SimpleNamespace(name=PoolName.MAMBA, host_pool=mamba),
        ]
        ctrl = object.__new__(HybridCacheController)
        ctrl.gds_read = None
        ctrl.host_memory_mode = "buffer_only"
        ctrl.storage_backend_type = "file"
        ctrl.storage_backend = self.backend
        ctrl.storage_config = _config(extra_config={"gds_staging_mib": 1})
        ctrl.io_backend = "kernel"
        ctrl.device = "cuda:0"
        ctrl.pp_prefetch_command_group = None
        ctrl.mem_pool_host = SimpleNamespace(
            layout="page_first",
            anchor_entry=anchor,
            entries=self.entries,
            entry_map={e.name: e for e in self.entries},
        )
        self.ctrl = ctrl

    def test_config_reason(self):
        ctrl = self.ctrl
        self.assertIsNone(ctrl._gds_read_config_reason())
        ctrl.host_memory_mode = "cache"
        self.assertIn("buffer_only", ctrl._gds_read_config_reason())
        ctrl.host_memory_mode = "buffer_only"
        ctrl.pp_prefetch_command_group = object()
        self.assertIn("pipeline", ctrl._gds_read_config_reason())
        ctrl.pp_prefetch_command_group = None
        self.kv.kv_cache_dim = 500
        self.kv.layout_dim = 500 * 12
        self.assertIn("4 KiB", ctrl._gds_read_config_reason())
        self.kv.layout_dim = 512 * 12
        self.entries.append(SimpleNamespace(name=PoolName.SWA, host_pool=object()))
        self.assertIn("swa", ctrl._gds_read_config_reason())

    def _run(
        self, *, required=None, probe=None, agreed=True, create_error=None, lost=0
    ):
        staging = mock.Mock()
        staging.probe.return_value = probe
        staging.kv_pool.page_num = 10
        staging.reader.nbytes = 1 << 20
        staging.reader.num_workers = 32
        staging.sidecar_pools = {PoolName.INDEXER: "idx staging"}
        create = mock.Mock(return_value=staging, side_effect=create_error)
        agree = mock.Mock(side_effect=lambda ok: ok and agreed)
        attach = mock.Mock()
        self.ctrl._gds_read_agreed = agree
        self.backend.attach_gds_reader = attach
        with envs.SGLANG_HICACHE_GDS_READ.override(required), mock.patch.object(
            GdsReadStaging, "create", create
        ), mock.patch.object(
            gds_read, "end_staging_reserve", return_value=lost
        ) as release:
            self.ctrl._maybe_enable_gds_read()
        return SimpleNamespace(
            staging=staging, create=create, agree=agree, attach=attach, release=release
        )

    def test_enabled_when_every_rank_passes(self):
        r = self._run()
        self.assertIs(self.ctrl.gds_read, r.staging)
        r.agree.assert_called_once_with(True)
        kwargs = r.create.call_args.kwargs
        self.assertEqual(kwargs["staging_bytes"], 1 << 20)
        self.assertEqual(list(r.create.call_args.args[1]), [PoolName.INDEXER])
        pools = r.attach.call_args.args[1]
        self.assertEqual(set(pools), {PoolName.KV, PoolName.INDEXER})
        r.staging.probe.assert_called_once_with(self.dir, require_direct=True)
        r.release.assert_called_once()

    def test_env_off_skips_everything(self):
        r = self._run(required=False)
        self.assertIsNone(self.ctrl.gds_read)
        r.create.assert_not_called()
        r.agree.assert_not_called()
        r.release.assert_called_once()

    def test_config_mismatch_is_off_or_error(self):
        self.ctrl.storage_backend_type = "mooncake"
        r = self._run()
        self.assertIsNone(self.ctrl.gds_read)
        r.agree.assert_not_called()
        with self.assertRaises(RuntimeError):
            self._run(required=True)

    def test_forced_on_accepts_the_posix_fallback(self):
        r = self._run(required=True)
        self.assertIs(self.ctrl.gds_read, r.staging)
        r.staging.probe.assert_called_once_with(self.dir, require_direct=False)

    def test_probe_failure_votes_no(self):
        r = self._run(probe="cuFile read of the probe file failed")
        self.assertIsNone(self.ctrl.gds_read)
        r.agree.assert_called_once_with(False)
        r.staging.close.assert_called_once()
        r.release.assert_called_once()
        with self.assertRaises(RuntimeError):
            self._run(required=True, probe="no driver")

    def test_off_after_reservation_warns_lost_capacity(self):
        logger_name = "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller"
        with self.assertLogs(logger_name, level="WARNING") as logs:
            self._run(probe="cuFile read failed", lost=1024 << 20)
        self.assertIn("1024 MiB smaller", "\n".join(logs.output))

    def test_peer_failure_turns_off(self):
        r = self._run(agreed=False)
        self.assertIsNone(self.ctrl.gds_read)
        r.agree.assert_called_once_with(True)
        r.staging.close.assert_called_once()
        r.attach.assert_not_called()

    def test_setup_error_votes_no(self):
        r = self._run(create_error=ImportError("no cuda.bindings.cufile"))
        self.assertIsNone(self.ctrl.gds_read)
        r.agree.assert_called_once_with(False)

    def test_forced_mode_needs_matching_arguments(self):
        from sglang.srt.arg_groups.hicache_hook import validate_hicache_gds_read

        args = SimpleNamespace(
            hicache_host_memory_mode="buffer_only",
            hicache_storage_backend="file",
            hicache_mem_layout="page_first",
            hicache_io_backend="kernel",
            hicache_storage_key_scheme="legacy",
            pp_size=1,
        )
        with envs.SGLANG_HICACHE_GDS_READ.override(True):
            validate_hicache_gds_read(args)
            args.hicache_host_memory_mode = "cache"
            with self.assertRaises(ValueError):
                validate_hicache_gds_read(args)
        with envs.SGLANG_HICACHE_GDS_READ.override(None):
            validate_hicache_gds_read(args)


if __name__ == "__main__":
    unittest.main()
