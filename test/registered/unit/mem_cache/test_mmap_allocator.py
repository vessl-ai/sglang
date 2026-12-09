from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import sys

sys.modules["libtpu"] = None
import ctypes
import ctypes.util
import mmap
import os
import unittest
import unittest.mock

import torch

from sglang.srt.mem_cache.pool_host import common as host_common
from sglang.srt.mem_cache.pool_host.common import ShmHostTensorAllocator
from sglang.srt.mem_cache.storage.mmap import alloc_mmap, alloc_shm, mmap_allocator
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import _mmap_prefaulted

_ALLOCATOR = "sglang.srt.mem_cache.storage.mmap.mmap_allocator"


class _NoPopulateMmap(mmap.mmap):
    """An mmap whose madvise only records its calls (no MADV_POPULATE_WRITE
    outside Linux)."""

    calls = []

    def madvise(self, *args):
        type(self).calls.append(args)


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
