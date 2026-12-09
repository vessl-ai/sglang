from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import sys

sys.modules["libtpu"] = None
import ctypes
import ctypes.util
import mmap
import os
import signal
import threading
import unittest
import unittest.mock
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.pool_host import common as host_common
from sglang.srt.mem_cache.pool_host.common import ShmHostTensorAllocator
from sglang.srt.mem_cache.storage.mmap import alloc_mmap, alloc_shm, mmap_allocator
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
    _mmap_prefaulted,
    _mmap_private_parallel_prefaulted,
)

_ALLOCATOR = "sglang.srt.mem_cache.storage.mmap.mmap_allocator"


class _NoPopulateMmap(mmap.mmap):
    """An mmap whose madvise only records its calls (no MADV_POPULATE_WRITE
    outside Linux)."""

    calls = []

    def madvise(self, *args):
        type(self).calls.append(args)


class _FakeLibc:
    """libc.madvise and libc.memset recorded per call."""

    def __init__(self):
        self.calls = []
        self.memsets = []
        self.lock = threading.Lock()

    def madvise(self, addr, length, advice):
        with self.lock:
            self.calls.append((addr, length, advice))
        return 0

    def memset(self, addr, value, length):
        with self.lock:
            self.memsets.append((addr, length))
        return addr


class TestMmapAllocator(unittest.TestCase):
    def test_alloc_mmap(self):
        dims = (10, 1024)
        dtype = torch.float32
        tensor = alloc_mmap(dims, dtype)
        self.assertEqual(tensor.shape, dims)
        self.assertEqual(tensor.dtype, dtype)
        # Verify it has mapped memory address
        self.assertGreater(tensor.data_ptr(), 0)

    def test_alloc_shm(self):
        dims = (10, 1024)
        dtype = torch.float32
        tensor, fd, mm = alloc_shm(dims, dtype)

        self.assertEqual(tensor.shape, dims)
        self.assertEqual(tensor.dtype, dtype)
        self.assertGreater(tensor.data_ptr(), 0)
        self.assertGreaterEqual(fd, 0)
        self.assertIsInstance(mm, mmap.mmap)

        # Check that we can write to the tensor
        tensor[0, 0] = 42.0
        self.assertEqual(tensor[0, 0].item(), 42.0)

        # Check that the FD is open and valid
        try:
            os.lseek(fd, 0, os.SEEK_SET)
        except OSError:
            self.fail("FD is not valid or closed")

        # Cleanup
        mm.close()
        os.close(fd)

    def _assert_resident(self, mm, alloc_bytes):
        # mincore() reports per-page residency, so the invariant is checked
        # rather than inferred from the flags that were passed.
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        npages = alloc_bytes // mmap.PAGESIZE
        vec = (ctypes.c_ubyte * npages)()
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        if libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(alloc_bytes), vec) != 0:
            self.skipTest("mincore unavailable")
        self.assertTrue(all(v & 1 for v in vec), "mapping was not fully pre-faulted")

    def test_mmap_prefaulted_leaves_no_lazy_page(self):
        """Both populate paths must return a mapping with every page resident.

        cudaHostRegister pins these buffers, so a page still unfaulted at
        registration lets the device read memory that is not backed yet.
        """
        alloc_bytes = 64 * mmap.PAGESIZE
        flags = mmap.MAP_SHARED | mmap.MAP_ANONYMOUS

        with self.subTest(path="madvise"):
            mm = _mmap_prefaulted(-1, alloc_bytes, flags)
            try:
                self._assert_resident(mm, alloc_bytes)
            finally:
                mm.close()

        # MAP_POPULATE is unreachable on a 5.14+ kernel, so CI never runs it;
        # force the branch or it ships untested.
        with (
            self.subTest(path="map_populate"),
            unittest.mock.patch(
                "sglang.srt.mem_cache.storage.mmap.mmap_allocator._has_madv_populate_write",
                return_value=False,
            ),
        ):
            mm = _mmap_prefaulted(-1, alloc_bytes, flags)
            try:
                self._assert_resident(mm, alloc_bytes)
            finally:
                mm.close()

    def test_private_parallel_prefaulted_is_resident_and_zeroed(self):
        """Fully resident and zeroed, including a ragged non-THP-aligned tail."""
        alloc_bytes = 9 * 2 * 1024 * 1024 + 3 * mmap.PAGESIZE
        for threads in (1, 4, 64):
            with self.subTest(threads=threads):
                mm = _mmap_private_parallel_prefaulted(alloc_bytes, threads)
                try:
                    self.assertEqual(len(mm), alloc_bytes)
                    self._assert_resident(mm, alloc_bytes)
                    self.assertEqual(mm[:].count(0), alloc_bytes)
                finally:
                    mm.close()

    def test_private_parallel_mapping_is_not_inherited_by_fork(self):
        """MADV_DONTFORK: a forked child touching the buffer must SIGSEGV."""
        alloc_bytes = 4 * mmap.PAGESIZE
        mm = _mmap_private_parallel_prefaulted(alloc_bytes, 2)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        try:
            pid = os.fork()
            if pid == 0:  # child: the mapping must not exist here
                ctypes.c_char.from_address(addr).value  # noqa: B018
                os._exit(0)
            _, status = os.waitpid(pid, 0)
            self.assertTrue(os.WIFSIGNALED(status), f"child exited with {status}")
            self.assertEqual(os.WTERMSIG(status), signal.SIGSEGV)
        finally:
            mm.close()

    def test_alloc_mmap_parallel_flag(self):
        from sglang.srt.environ import envs

        dims = (3, 1024 * 1024)
        with envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS.override(4):
            with unittest.mock.patch(
                "sglang.srt.mem_cache.storage.mmap.mmap_allocator._mmap_prefaulted",
                side_effect=AssertionError("shared path must not run"),
            ):
                tensor = alloc_mmap(dims, torch.uint8)
            self.assertEqual(tensor.shape, dims)
            self.assertTrue(bool(tensor.eq(0).all()))
            tensor[2, -1] = 7
            self.assertEqual(int(tensor[2, -1]), 7)

            # A failure on the new path falls back to the shared mapping.
            with unittest.mock.patch(
                "sglang.srt.mem_cache.storage.mmap.mmap_allocator._mmap_private_parallel_prefaulted",
                side_effect=OSError("boom"),
            ):
                tensor = alloc_mmap(dims, torch.uint8)
            self.assertEqual(tensor.shape, dims)

    def test_alloc_mmap_parallel_flag_off_by_default(self):
        """Default off: the shared prefaulted mapping is used unchanged."""
        with unittest.mock.patch(
            "sglang.srt.mem_cache.storage.mmap.mmap_allocator._mmap_private_parallel_prefaulted",
            side_effect=AssertionError("parallel path must not run by default"),
        ):
            tensor = alloc_mmap((2, 1024), torch.uint8)
        self.assertEqual(tensor.shape, (2, 1024))

    def test_timed_keeps_the_single_madvise_and_logs(self):
        from sglang.srt.environ import envs

        alloc_bytes = 8 * mmap.PAGESIZE
        flags = mmap.MAP_SHARED | mmap.MAP_ANONYMOUS
        _NoPopulateMmap.calls = []
        with (
            envs.SGLANG_CHECKPOINT_RELEASE_HOST_POOL.override(True),
            unittest.mock.patch.object(
                mmap_allocator, "_has_madv_populate_write", return_value=True
            ),
            unittest.mock.patch.object(mmap_allocator.mmap, "mmap", _NoPopulateMmap),
            self.assertLogs(_ALLOCATOR, level="INFO") as logs,
        ):
            mm = _mmap_prefaulted(-1, alloc_bytes, flags, timed=True)
        mm.close()
        self.assertEqual(
            _NoPopulateMmap.calls, [(mmap_allocator._MADV_POPULATE_WRITE,)]
        )
        self.assertEqual(len(logs.output), 2)
        self.assertIn("HOST_POOL_TIMING path=cold stage=map ", logs.output[0])
        self.assertIn("HOST_POOL_TIMING path=cold stage=populate ", logs.output[1])
        self.assertIn("threads=1 ", logs.output[1])

    def test_untimed_logs_nothing(self):
        from sglang.srt.environ import envs

        _NoPopulateMmap.calls = []
        with (
            envs.SGLANG_CHECKPOINT_RELEASE_HOST_POOL.override(True),
            unittest.mock.patch.object(
                mmap_allocator, "_has_madv_populate_write", return_value=True
            ),
            unittest.mock.patch.object(mmap_allocator.mmap, "mmap", _NoPopulateMmap),
            self.assertNoLogs(_ALLOCATOR, level="DEBUG"),
        ):
            mm = _mmap_prefaulted(
                -1, mmap.PAGESIZE, mmap.MAP_SHARED | mmap.MAP_ANONYMOUS
            )
        mm.close()
        self.assertEqual(len(_NoPopulateMmap.calls), 1)

    def test_timing_lines_are_debug_without_the_host_pool_release(self):
        """Only an engine that releases its host pool for a checkpoint logs the
        HOST_POOL_TIMING lines at INFO."""
        from sglang.srt.environ import envs

        _NoPopulateMmap.calls = []
        with (
            envs.SGLANG_CHECKPOINT_RELEASE_HOST_POOL.override(False),
            unittest.mock.patch.object(
                mmap_allocator, "_has_madv_populate_write", return_value=True
            ),
            unittest.mock.patch.object(mmap_allocator.mmap, "mmap", _NoPopulateMmap),
            self.assertNoLogs(_ALLOCATOR, level="INFO"),
            self.assertLogs(_ALLOCATOR, level="DEBUG") as logs,
        ):
            mm = _mmap_prefaulted(
                -1, mmap.PAGESIZE, mmap.MAP_SHARED | mmap.MAP_ANONYMOUS, timed=True
            )
        mm.close()
        self.assertEqual(len(logs.output), 2)
        self.assertTrue(all(l.startswith("DEBUG:") for l in logs.output))

    def test_host_tensor_allocator_times_its_buffers(self):
        with unittest.mock.patch.object(host_common, "alloc_mmap") as alloc:
            host_common.HostTensorAllocator().allocate((4,), torch.uint8, "cpu")
        alloc.assert_called_once_with((4,), torch.uint8, timed=True)

    def test_private_parallel_timed_logs_map_and_populate(self):
        """The private THP path logs the same HOST_POOL_TIMING stages, with its
        own thread count and mapping=private_thp; untimed it logs nothing."""
        from sglang.srt.environ import envs

        thp = mmap_allocator._THP_SIZE
        alloc_bytes = 4 * thp
        libc = _FakeLibc()
        with (
            unittest.mock.patch.object(mmap_allocator, "_libc", libc),
            self.assertNoLogs(_ALLOCATOR, level="INFO"),
        ):
            _mmap_private_parallel_prefaulted(alloc_bytes, 2).close()
        libc = _FakeLibc()
        with (
            envs.SGLANG_CHECKPOINT_RELEASE_HOST_POOL.override(True),
            unittest.mock.patch.object(mmap_allocator, "_libc", libc),
            self.assertLogs(_ALLOCATOR, level="INFO") as logs,
        ):
            mm = _mmap_private_parallel_prefaulted(alloc_bytes, 2, timed=True)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        mm.close()
        self.assertEqual(
            sorted(libc.memsets), [(addr, 2 * thp), (addr + 2 * thp, 2 * thp)]
        )
        self.assertEqual(len(logs.output), 2)
        self.assertIn("HOST_POOL_TIMING path=cold stage=map ", logs.output[0])
        self.assertIn("HOST_POOL_TIMING path=cold stage=populate ", logs.output[1])
        self.assertIn(f"addr={addr:#x}", logs.output[1])
        self.assertIn("threads=2 ", logs.output[1])
        self.assertTrue(all(l.endswith(" mapping=private_thp") for l in logs.output))

    def test_alloc_mmap_private_path_passes_timed(self):
        """SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS > 0 takes the private
        path with its own thread count, and a host pool buffer is timed there."""
        from sglang.srt.environ import envs

        mm = mmap.mmap(-1, mmap.PAGESIZE)
        with (
            envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS.override(4),
            unittest.mock.patch.object(
                mmap_allocator, "_mmap_private_parallel_prefaulted", return_value=mm
            ) as private,
            unittest.mock.patch.object(
                mmap_allocator,
                "_mmap_prefaulted",
                side_effect=AssertionError("shared path must not run"),
            ),
        ):
            alloc_mmap((mmap.PAGESIZE,), torch.uint8, timed=True)
        private.assert_called_once_with(mmap.PAGESIZE, 4, timed=True)

    def test_private_path_advises_dontfork_then_hugepage_before_faulting(self):
        """The mapping is MAP_PRIVATE and gets MADV_DONTFORK, then
        MADV_HUGEPAGE, over its whole length before any page is touched."""
        thp = mmap_allocator._THP_SIZE
        alloc_bytes = 3 * thp + mmap.PAGESIZE
        libc = _FakeLibc()
        real_mmap = mmap.mmap
        flags = []

        def recording_mmap(fileno, length, **kwargs):
            flags.append(kwargs["flags"])
            return real_mmap(fileno, length, **kwargs)

        with (
            unittest.mock.patch.object(mmap_allocator, "_libc", libc),
            unittest.mock.patch.object(mmap_allocator.mmap, "mmap", recording_mmap),
        ):
            mm = _mmap_private_parallel_prefaulted(alloc_bytes, 8)
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        mm.close()
        self.assertEqual(flags, [mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS])
        self.assertEqual(
            libc.calls,
            [
                (addr, alloc_bytes, mmap_allocator._MADV_DONTFORK),
                (addr, alloc_bytes, mmap_allocator._MADV_HUGEPAGE),
            ],
        )
        # THP-sized tasks from the start of the mapping cover it without a gap;
        # only the last one carries the tail that is not a THP multiple.
        memsets = sorted(libc.memsets)
        self.assertEqual(memsets[0][0], addr)
        self.assertEqual(sum(n for _, n in memsets), alloc_bytes)
        for (a, n), (b, _) in zip(memsets, memsets[1:]):
            self.assertEqual(a + n, b)
            self.assertEqual(n % thp, 0)

    def test_private_path_dontfork_failure_falls_back_to_the_shared_mapping(self):
        """Without MADV_DONTFORK the private mapping is not used: alloc_mmap
        logs the error and returns the shared prefaulted mapping."""
        from sglang.srt.environ import envs

        class _NoDontfork(_FakeLibc):
            def madvise(self, addr, length, advice):
                if advice == mmap_allocator._MADV_DONTFORK:
                    ctypes.set_errno(22)
                    return -1
                return super().madvise(addr, length, advice)

        shared = mmap.mmap(-1, mmap.PAGESIZE)
        with (
            envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS.override(4),
            unittest.mock.patch.object(mmap_allocator, "_libc", _NoDontfork()),
            unittest.mock.patch.object(
                mmap_allocator, "_mmap_prefaulted", return_value=shared
            ) as fallback,
            self.assertLogs(_ALLOCATOR, level="ERROR") as logs,
        ):
            alloc_mmap((mmap.PAGESIZE,), torch.uint8, timed=True)
        fallback.assert_called_once_with(
            -1, mmap.PAGESIZE, mmap.MAP_SHARED | mmap.MAP_ANONYMOUS, True
        )
        self.assertIn("MADV_DONTFORK", logs.output[0])

    def test_glm_host_pools_allocate_through_the_private_path(self):
        """The GLM-5.3-Flash prefill host pools (MLA KV, with the draft layers
        packed in or as a sidecar pool of the same class, the DSA indexer
        sidecar and the Mamba state buffers) all allocate through
        HostTensorAllocator -> alloc_mmap, so the variable moves every buffer
        of them to the private mapping and 0 keeps every one shared."""
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
        from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

        def mla():
            pool = MLATokenToKVPoolHost.__new__(MLATokenToKVPoolHost)
            pool.layout = "page_first"
            pool.size, pool.page_num, pool.page_size = 8, 4, 2
            pool.layer_num, pool.kv_cache_dim = 3, 5
            pool.dtype = torch.float16
            return pool, 1

        def mamba():
            pool = MambaPoolHost.__new__(MambaPoolHost)
            pool.layout = "page_first"
            pool.size, pool.num_mamba_layers = 4, 3
            pool.temporal_state_shape = (2, 5)
            pool.conv_state_shapes = [(7,), (3,)]
            pool.temporal_dtype = torch.float16
            pool.conv_dtype = torch.float32
            return pool, 3

        def dsa():
            pool = DSAIndexerPoolHost.__new__(DSAIndexerPoolHost)
            pool.layout = "page_first"
            pool.layer_num, pool.indexer_page_num = 3, 4
            pool.indexer_page_stride_size, pool.indexer_layout_dim = 6, 18
            pool.indexer_dtype = torch.uint8
            pool.mtp_draft_device_pools = ()
            return pool, 1

        # CUDA pools take this function; "cpu" resolves to it too, which keeps
        # the indexer pool's device-side pointer table off a GPU here.
        self.assertIs(
            host_common.ALLOC_MEMORY_FUNCS["cuda"], host_common.alloc_with_host_register
        )
        self.assertIs(
            host_common.ALLOC_MEMORY_FUNCS["cpu"], host_common.alloc_with_host_register
        )
        for name, build in (("mla", mla), ("mamba", mamba), ("dsa", dsa)):
            for threads, private_calls in ((0, 0), (8, 1)):
                with self.subTest(pool=name, threads=threads):
                    pool, buffers = build()
                    pool.device_pool = SimpleNamespace(
                        device="cpu", index_k_with_scale_buffer=[]
                    )
                    pool.device, pool.pin_memory = "cpu", True
                    pool.allocator = host_common.HostTensorAllocator()
                    made = []

                    def mapping(nbytes, *args, **kwargs):
                        made.append(mmap.mmap(-1, nbytes))
                        return made[-1]

                    with (
                        envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS.override(
                            threads
                        ),
                        unittest.mock.patch.object(
                            mmap_allocator,
                            "_mmap_private_parallel_prefaulted",
                            side_effect=mapping,
                        ) as private,
                        unittest.mock.patch.object(
                            mmap_allocator,
                            "_mmap_prefaulted",
                            side_effect=lambda fd, nbytes, *a, **k: mapping(nbytes),
                        ) as shared,
                        unittest.mock.patch.object(host_common, "_cuda_host_register"),
                    ):
                        pool.init_kv_buffer()
                    self.assertEqual(len(made), buffers)
                    self.assertEqual(private.call_count, buffers * private_calls)
                    self.assertEqual(shared.call_count, buffers * (1 - private_calls))
                    if private_calls:
                        for call in private.call_args_list:
                            self.assertEqual(call.args[1], 8)
                            self.assertEqual(call.kwargs, {"timed": True})

    def test_shm_host_tensor_allocator(self):
        allocator = ShmHostTensorAllocator()
        dims = (2, 512)
        dtype = torch.int32

        tensor = allocator.allocate(dims, dtype, "cpu")
        self.assertEqual(tensor.shape, dims)
        self.assertEqual(tensor.dtype, dtype)
        self.assertIsNotNone(allocator.fd)
        self.assertGreaterEqual(allocator.fd, 0)

        # Write data and check
        tensor[1, 1] = 99
        self.assertEqual(tensor[1, 1].item(), 99)

        # Test destructor cleans up fd
        fd = allocator.fd
        # Trigger GC / deletion
        del allocator

        # Verify fd is closed
        with self.assertRaises(OSError):
            os.fstat(fd)

    def test_alloc_shm_unlinked(self):
        dims = (4, 256)
        dtype = torch.float32
        tensor, fd, mm = alloc_shm(dims, dtype)

        # On Linux, the path of an unlinked fd shows up in /proc/self/fd/
        # with a ' (deleted)' suffix.
        fd_path = f"/proc/self/fd/{fd}"
        try:
            resolved_path = os.readlink(fd_path)
            self.assertIn("sglang_host_pool_", resolved_path)
            self.assertTrue(resolved_path.endswith(" (deleted)"))
        except OSError:
            # If procfs is not available or readlink fails, fallback to direct path existence check
            self.assertFalse(os.path.exists(f"/dev/shm/sglang_host_pool_"))

        # Cleanup
        mm.close()
        os.close(fd)

    def test_alloc_shm_hugepage_warning(self):
        from sglang.srt.environ import envs

        envs.SGLANG_HUGEPAGE_SIZE.override("2MB")
        try:
            # Should succeed by falling back to plain page size mapping
            dims = (2, 2)
            tensor, fd, mm = alloc_shm(dims, torch.float32)
            self.assertEqual(tensor.shape, dims)
            mm.close()
            os.close(fd)
        finally:
            envs.SGLANG_HUGEPAGE_SIZE.override(None)

    def test_shm_host_tensor_allocator_invalid_device(self):
        allocator = ShmHostTensorAllocator()
        with self.assertRaises(AssertionError) as ctx:
            allocator.allocate((2, 2), torch.float32, device="cuda")
        self.assertIn("only supports CPU allocations", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
