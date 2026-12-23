"""SGLANG_HICACHE_FILE_READ_PROCESS: file-backend (L3) reads in a reader process.

Each HiCacheFile starts one helper process (file_read_helper.py, standard
library only) that reads page files with threads into a memfd shared with the
scheduler; the scheduler copies whole batches into the host pool. These tests
check, against the in-process serial path:
- byte-identical host pool contents and per-page results, for the KV path
  (through the controller) and the sidecar path (batch_get_v2), with a missing
  page in the middle, for a host pool with one page per row (one vectorized
  copy) and one laid out layer first (page-by-page copy),
- a file of another size (short or long) is a missing page with a warning
  on both paths (the in-process path's fstat check, the helper's own),
- a killed or hung helper, or a copy out of staging that raises: one
  warning, then in-process reads, no hang,
- a pool on a shared backing (pages move on compaction) never gets the
  single-copy view,
- off: no helper is started; close() and the parent's death end the helper,
- the read log line's new fields, written on storage rank 0 only.

Linux only (memfd_create, SOCK_SEQPACKET); no GPU.
"""

import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.hicache_storage import (
    FileReadStats,
    HiCacheFile,
    HiCacheStorageConfig,
    PoolTransfer,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

LINUX = sys.platform.startswith("linux") and hasattr(os, "memfd_create")
PS = 4  # tokens per page
LAYERS, DIM = 3, 8
NUM_PAGES = 24
MISSING = 9
SHORT = 15  # this page's KV file is truncated
LONG = 20  # this page's KV file has extra bytes


def _config(tp_rank=0) -> HiCacheStorageConfig:
    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=True,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="m",
        extra_config=None,
    )


class _PageFirstPool:
    """Rows of tokens; a page is PS consecutive rows: one contiguous block."""

    page_size = PS

    def __init__(self, pages=NUM_PAGES):
        self.size = pages * PS
        self.buf = torch.zeros((self.size, LAYERS, DIM), dtype=torch.bfloat16)

    def get_data_page(self, index, flat=True):
        page = self.buf[index : index + PS]
        return page.flatten() if flat else page

    def get_dummy_flat_data_page(self):
        return torch.zeros(PS * LAYERS * DIM, dtype=torch.bfloat16)

    def set_from_flat_data_page(self, index, data_page):
        self.buf[index : index + PS] = data_page.reshape(PS, LAYERS, DIM)


class _SharedBackingPool(_PageFirstPool):
    """Page-contiguous today, but on a shared backing whose compaction can
    move logical pages to other rows (as pool_host/unified.py)."""

    _shared_backing = object()


class _LayerFirstPool(_PageFirstPool):
    """Layer-major: a page is strided, get_data_page(flat) is a copy."""

    def __init__(self, pages=NUM_PAGES):
        self.size = pages * PS
        self.buf = torch.zeros((LAYERS, self.size, DIM), dtype=torch.bfloat16)

    def get_data_page(self, index, flat=True):
        page = self.buf[:, index : index + PS]
        return page.flatten() if flat else page

    def set_from_flat_data_page(self, index, data_page):
        self.buf[:, index : index + PS] = data_page.reshape(LAYERS, PS, DIM)


def _page(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(PS * LAYERS * DIM, generator=g).to(torch.bfloat16)


def _host_indices():
    # Reverse slot order, so a key-to-slot mix-up shows.
    slots = torch.arange(NUM_PAGES - 1, -1, -1)
    return (slots[:, None] * PS + torch.arange(PS)).reshape(-1)


@unittest.skipUnless(LINUX, "reader process needs Linux memfd_create")
class _Store(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="hicache-proc-")
        cls.keys = [f"k{i:03d}" for i in range(NUM_PAGES)]
        writer = cls._backend({})
        for i, key in enumerate(cls.keys):
            if i == MISSING:
                continue
            writer.set(key, _page(i))
            writer.set(f"{key}.indexer", _page(1000 + i))
        writer.close()
        name = writer._get_suffixed_key(cls.keys[SHORT])
        short = os.path.join(cls.dir, f"{name}.bin")
        with open(short, "r+b") as f:
            f.truncate(10)
        name = writer._get_suffixed_key(cls.keys[LONG])
        with open(os.path.join(cls.dir, f"{name}.bin"), "ab") as f:
            f.write(b"\0" * 8)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    @classmethod
    def _backend(cls, env, tp_rank=0) -> HiCacheFile:
        base = {
            "SGLANG_HICACHE_FILE_READ_PROCESS": "0",
            "SGLANG_HICACHE_FILE_READ_WORKERS": "0",
            "SGLANG_HICACHE_FILE_READ_LOG": "0",
        }
        with patch.dict(os.environ, {**base, **env}):
            return HiCacheFile(_config(tp_rank), file_path=cls.dir)

    def _on(self, **extra):
        env = {
            "SGLANG_HICACHE_FILE_READ_PROCESS": "1",
            "SGLANG_HICACHE_FILE_READ_WORKERS": "4",
        }
        env.update(extra)
        backend = self._backend(env)
        self.addCleanup(backend.close)
        self.assertIsNotNone(backend._read_process)
        return backend

    @staticmethod
    def _kv(backend, pool_cls, keys, terminated=lambda: False):
        ctl = HiCacheController.__new__(HiCacheController)
        ctl.storage_backend = backend
        ctl.storage_host_pool = pool_cls()
        ctl.page_size = PS
        op = SimpleNamespace(request_id="r", is_terminated=terminated)
        count = ctl._generic_page_get(op, keys, _host_indices()[: len(keys) * PS])
        return count, ctl.storage_host_pool.buf


class TestSameBytes(_Store):
    def test_kv_path(self):
        keys = self.keys[:SHORT]
        for pool_cls in (_PageFirstPool, _LayerFirstPool):
            with self.subTest(pool=pool_cls.__name__):
                serial = self._backend({})
                count0, buf0 = self._kv(serial, pool_cls, keys)
                self.assertEqual(count0, MISSING)
                backend = self._on()
                count1, buf1 = self._kv(backend, pool_cls, keys)
                self.assertEqual(count1, count0)
                self.assertTrue(torch.equal(buf1, buf0))
                self.assertGreater(int(buf1.ne(0).sum()), 0)

    def test_linear_view_only_for_page_contiguous_pools(self):
        backend = self._on()
        self.assertIsNotNone(backend._host_page(_PageFirstPool())[3])
        self.assertIsNone(backend._host_page(_LayerFirstPool())[3])

    def test_no_linear_view_on_a_shared_backing(self):
        backend = self._on()
        self.assertIsNone(backend._host_page(_SharedBackingPool())[3])
        keys = self.keys[:SHORT]
        count0, buf0 = self._kv(self._backend({}), _SharedBackingPool, keys)
        with patch.object(
            _SharedBackingPool,
            "set_from_flat_data_page",
            autospec=True,
            side_effect=_PageFirstPool.set_from_flat_data_page,
        ) as per_page:
            count1, buf1 = self._kv(backend, _SharedBackingPool, keys)
        self.assertEqual(count1, count0)
        self.assertTrue(torch.equal(buf1, buf0))
        # Every page went through the pool's own copy.
        self.assertEqual(per_page.call_count, MISSING)

    def test_kv_terminated_copies_nothing(self):
        backend = self._on()
        count, buf = self._kv(backend, _PageFirstPool, self.keys[:8], lambda: True)
        self.assertEqual(count, 0)
        self.assertEqual(int(buf.ne(0).sum()), 0)

    def _v2(self, backend, pool_cls, keys):
        pool = pool_cls()
        backend.register_mem_host_pool_v2(pool, "indexer")
        transfer = PoolTransfer(
            name="indexer", host_indices=_host_indices()[: len(keys) * PS], keys=keys
        )
        return backend.batch_get_v2([transfer]), pool.buf

    def test_sidecar_path(self):
        # The indexer files are all whole; MISSING has none.
        for pool_cls in (_PageFirstPool, _LayerFirstPool):
            with self.subTest(pool=pool_cls.__name__):
                res0, buf0 = self._v2(self._backend({}), pool_cls, self.keys)
                self.assertEqual(
                    res0["indexer"], [i != MISSING for i in range(NUM_PAGES)]
                )
                res1, buf1 = self._v2(self._on(), pool_cls, self.keys)
                self.assertEqual(res1, res0)
                self.assertTrue(torch.equal(buf1, buf0))

    def test_batch_get_into_targets(self):
        keys = self.keys[:SHORT]
        targets0 = [_PageFirstPool().get_dummy_flat_data_page() for _ in keys]
        targets1 = [_PageFirstPool().get_dummy_flat_data_page() for _ in keys]
        out0 = self._backend({}).batch_get(keys, targets0)
        out1 = self._on().batch_get(keys, targets1)
        self.assertEqual([o is None for o in out1], [o is None for o in out0])
        for a, b in zip(targets0, targets1):
            self.assertTrue(torch.equal(a, b))


class TestBadFiles(_Store):
    def test_wrong_size_file_is_a_missing_page(self):
        log = "sglang.srt.mem_cache.hicache_storage"
        for start, bad in ((MISSING + 1, SHORT), (SHORT + 1, LONG)):
            with self.subTest(page=bad):
                keys = self.keys[start : bad + 3]
                backend = self._on()
                with self.assertLogs(log, "WARNING") as logs:
                    count, buf = self._kv(backend, _PageFirstPool, keys)
                self.assertEqual(count, bad - start)
                self.assertTrue(
                    any("incorrect object size" in line for line in logs.output)
                )
                self.assertFalse(backend._read_process.broken)
                # The in-process path gives the same pages.
                count0, buf0 = self._kv(self._backend({}), _PageFirstPool, keys)
                self.assertEqual(count, count0)
                self.assertTrue(torch.equal(buf, buf0))

    def test_sidecar_and_batch_get_skip_wrong_size(self):
        keys = self.keys[SHORT : LONG + 1]
        targets0 = [_PageFirstPool().get_dummy_flat_data_page() for _ in keys]
        targets1 = [_PageFirstPool().get_dummy_flat_data_page() for _ in keys]
        out0 = self._backend({}).batch_get(keys, targets0)
        out1 = self._on().batch_get(keys, targets1)
        miss = [o is None for o in out0]
        self.assertEqual([o is None for o in out1], miss)
        self.assertTrue(miss[0] and miss[-1] and not any(miss[1:-1]))


class TestHelperFailure(_Store):
    def test_killed_helper_falls_back(self):
        keys = self.keys[:SHORT]
        count0, buf0 = self._kv(self._backend({}), _PageFirstPool, keys)
        backend = self._on()
        os.kill(backend._read_process.pid, signal.SIGKILL)
        time.sleep(0.2)
        log = "sglang.srt.mem_cache.storage.file.read_process"
        with self.assertLogs(log, "WARNING") as logs:
            count1, buf1 = self._kv(backend, _PageFirstPool, keys)
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(count1, count0)
        self.assertTrue(torch.equal(buf1, buf0))
        self.assertTrue(backend._read_process.broken)
        # Later reads stay in process, without another warning.
        with self.assertNoLogs(log, "WARNING"):
            res, _ = self._v2_once(backend)
        self.assertEqual(res["indexer"][MISSING], False)

    def _v2_once(self, backend):
        pool = _PageFirstPool()
        backend.register_mem_host_pool_v2(pool, "indexer")
        transfer = PoolTransfer(
            name="indexer", host_indices=_host_indices(), keys=self.keys
        )
        return backend.batch_get_v2([transfer]), pool.buf

    def test_copy_error_falls_back(self):
        """A copy out of staging that raises (a layout the copy does not
        handle) disables the helper with one warning; the in-process read
        then gives the serial result, rewriting the page the failed copy
        left half done."""
        keys = self.keys[:SHORT]
        count0, buf0 = self._kv(self._backend({}), _PageFirstPool, keys)
        backend = self._on()

        def half_copy(host_pool, result, first_tokens, rows):
            host_pool.set_from_flat_data_page(
                int(first_tokens[0]), torch.full((PS * LAYERS * DIM,), 7.0)
            )
            raise RuntimeError("unhandled layout")

        log = "sglang.srt.mem_cache.storage.file.read_process"
        with (
            patch.object(backend, "_copy_into_host", side_effect=half_copy),
            self.assertLogs(log, "WARNING") as logs,
        ):
            count1, buf1 = self._kv(backend, _PageFirstPool, keys)
        self.assertEqual(len(logs.output), 1)
        self.assertIn("copy failed", logs.output[0])
        self.assertTrue(backend._read_process.broken)
        self.assertEqual(count1, count0)
        self.assertTrue(torch.equal(buf1, buf0))
        # The next batch does not try the helper again.
        with self.assertNoLogs(log, "WARNING"):
            count2, buf2 = self._kv(backend, _PageFirstPool, keys)
        self.assertEqual(count2, count0)
        self.assertTrue(torch.equal(buf2, buf0))

    def test_hung_helper_times_out(self):
        backend = self._on(SGLANG_HICACHE_FILE_READ_PROCESS_TIMEOUT="1")
        pid = backend._read_process.pid
        os.kill(pid, signal.SIGSTOP)
        t0 = time.monotonic()
        count, _ = self._kv(backend, _PageFirstPool, self.keys[:4])
        self.assertLess(time.monotonic() - t0, 5)
        self.assertEqual(count, 4)
        self.assertTrue(backend._read_process.broken)
        self.assertFalse(_alive(pid))


def _alive(pid):
    # Reaped children are gone; a zombie counts as dead.
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().split(")")[-1].split()[0] != "Z"
    except FileNotFoundError:
        return False


class TestLifecycle(_Store):
    def test_off_starts_nothing(self):
        with patch("subprocess.Popen", side_effect=AssertionError("started")):
            backend = self._backend({"SGLANG_HICACHE_FILE_READ_WORKERS": "4"})
        self.assertIsNone(backend._read_process)
        self.assertIsNone(backend.read_pages_into_host(self.keys, None, None, None))
        backend.close()

    def test_close_ends_helper(self):
        backend = self._on()
        pid = backend._read_process.pid
        self.assertTrue(_alive(pid))
        backend.close()
        self.assertFalse(_alive(pid))

    def test_helper_ends_with_parent(self):
        code = textwrap.dedent(
            f"""
            import os, sys
            os.environ["SGLANG_HICACHE_FILE_READ_PROCESS"] = "1"
            sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
            from test_hicache_file_read_process import _config
            from sglang.srt.mem_cache.hicache_storage import HiCacheFile
            b = HiCacheFile(_config(), file_path={self.dir!r})
            print(b._read_process.pid, flush=True)
            os._exit(0)
            """
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        pid = int(out.stdout.split()[-1])
        deadline = time.monotonic() + 10
        while _alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        self.assertFalse(_alive(pid))


class TestReadLog(_Store):
    def test_new_fields(self):
        backend = self._on(SGLANG_HICACHE_FILE_READ_LOG="1")
        ctl = HiCacheController.__new__(HiCacheController)
        ctl.storage_backend = backend
        ctl.storage_host_pool = _PageFirstPool()
        ctl.page_size = PS
        ctl.storage_config = SimpleNamespace(tp_rank=0)
        op = SimpleNamespace(
            request_id="r1",
            hash_value=self.keys[:8],
            is_terminated=lambda: False,
            start_time=time.monotonic(),
        )
        before = ctl._storage_read_snapshot()
        start = time.monotonic()
        ctl._generic_page_get(op, self.keys[:8], _host_indices()[: 8 * PS])
        with self.assertLogs("sglang.srt.managers.cache_controller", "INFO") as logs:
            ctl._log_storage_read(op, start, before)
        line = logs.output[0]
        self.assertIn("files=8 ", line)
        self.assertRegex(
            line,
            r"workers=4 proc=1 proc_read_s=\d+\.\d{3} proc_copy_s=\d+\.\d{3}$",
        )
        # Field order of the earlier fields is unchanged.
        fields = line.split("HiCache storage read ")[1].split()
        names = [w.split("=")[0] for w in fields]
        self.assertEqual(
            names,
            "req pages terminated files bytes read_s GBps query_s wait_s workers "
            "proc proc_read_s proc_copy_s".split(),
        )

    def test_only_storage_rank_0_logs(self):
        backend = self._on(SGLANG_HICACHE_FILE_READ_LOG="1")
        op = SimpleNamespace(
            request_id="r2",
            hash_value=self.keys[:2],
            is_terminated=lambda: False,
            start_time=time.monotonic(),
        )
        log = "sglang.srt.managers.cache_controller"
        for rank, logs in ((1, False), (0, True)):
            with self.subTest(tp_rank=rank):
                ctl = HiCacheController.__new__(HiCacheController)
                ctl.storage_backend = backend
                ctl.storage_config = SimpleNamespace(tp_rank=rank)
                before = ctl._storage_read_snapshot()
                if logs:
                    with self.assertLogs(log, "INFO"):
                        ctl._log_storage_read(op, time.monotonic(), before)
                else:
                    with self.assertNoLogs(log, "INFO"):
                        ctl._log_storage_read(op, time.monotonic(), before)


class TestReviewFollowUps(_Store):
    def test_copy_runs_under_the_read_lock(self):
        backend = self._on()
        process = backend._read_process
        held = []
        out = process.read(
            [(os.path.join(self.dir, "nothing.bin"), 8)],
            lambda result: held.append(process._lock.locked()) or "copied",
        )
        self.assertEqual(out, ("copied",))
        self.assertEqual(held, [True])

    def test_helper_threads_default_to_8_and_are_logged(self):
        backend = self._on(SGLANG_HICACHE_FILE_READ_WORKERS="0")
        self.assertEqual(backend._read_process.threads, 8)
        backend.read_stats = FileReadStats()  # as SGLANG_HICACHE_FILE_READ_LOG=1
        ctl = HiCacheController.__new__(HiCacheController)
        ctl.storage_backend = backend
        ctl.storage_config = SimpleNamespace(tp_rank=0)
        before = ctl._storage_read_snapshot()
        ctl.storage_host_pool = _PageFirstPool()
        ctl.page_size = PS
        op = SimpleNamespace(
            request_id="r",
            hash_value=self.keys[:2],
            is_terminated=lambda: False,
            start_time=time.monotonic(),
        )
        ctl._generic_page_get(op, self.keys[:2], _host_indices()[: 2 * PS])
        with self.assertLogs("sglang.srt.managers.cache_controller", "INFO") as logs:
            ctl._log_storage_read(op, time.monotonic(), before)
        self.assertIn("workers=8 proc=1", logs.output[0])

    def test_stop_does_not_wait_forever_for_a_killed_helper(self):
        from sglang.srt.mem_cache.storage.file import read_process

        class Stuck:
            pid = 12345
            killed = False

            def poll(self):
                return None

            def wait(self, timeout=None):
                assert timeout is not None, "unbounded wait"
                raise subprocess.TimeoutExpired("helper", timeout)

            def kill(self):
                self.killed = True

        stuck = Stuck()
        with (
            patch.object(read_process, "KILL_WAIT_S", 0.01),
            self.assertLogs(
                "sglang.srt.mem_cache.storage.file.read_process", "WARNING"
            ) as logs,
        ):
            read_process._stop(stuck, None)
        self.assertTrue(stuck.killed)
        self.assertIn("not waiting", logs.output[0])


if __name__ == "__main__":
    unittest.main()
