"""SGLANG_HICACHE_FILE_IO_LOG_INTERVAL: the file backend counts files and
bytes written, skipped as already present, and read, per kind of file (kv,
indexer, mamba, ...), and TP rank 0 logs the cumulative totals periodically.
"""

import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.hicache_storage import (
    FileIoStats,
    HiCacheFile,
    HiCacheStorageConfig,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

IO_LOG_ON = {"SGLANG_HICACHE_FILE_IO_LOG_INTERVAL": "60"}


def _row(**counts):
    return {**dict.fromkeys(FileIoStats.FIELDS, 0), **counts}


def _config(tp_rank):
    return HiCacheStorageConfig(
        tp_rank=tp_rank,
        tp_size=4,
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


class TestFileIoCounters(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="hicache-io-")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_kind_from_the_storage_key(self):
        self.assertEqual(FileIoStats.kind_of("abc123"), "kv")
        self.assertEqual(FileIoStats.kind_of("abc123.indexer"), "indexer")
        self.assertEqual(FileIoStats.kind_of("abc123.mamba"), "mamba")
        self.assertEqual(FileIoStats.kind_of("abc.def"), "kv")

    def test_writes_skips_and_reads_per_kind(self):
        with patch.dict(os.environ, IO_LOG_ON):
            backend = HiCacheFile(_config(0), file_path=self.dir)
        page = torch.ones(100, dtype=torch.uint8)
        backend.set("k1", page)
        backend.set("k1", page)  # already there
        backend.set("k1.indexer", page[:40])
        backend.get("k1", torch.zeros(100, dtype=torch.uint8))
        backend.get("k1.indexer", torch.zeros(40, dtype=torch.uint8))
        backend.get("missing", torch.zeros(100, dtype=torch.uint8))
        self.assertEqual(
            backend.io_stats.snapshot(),
            {
                "kv": _row(w_files=1, w_bytes=100, w_skipped=1, r_files=1, r_bytes=100),
                "indexer": _row(w_files=1, w_bytes=40, r_files=1, r_bytes=40),
            },
        )

    def test_off_no_counters(self):
        with patch.dict(os.environ, {"SGLANG_HICACHE_FILE_IO_LOG_INTERVAL": "0"}):
            backend = HiCacheFile(_config(0), file_path=self.dir)
        self.assertIsNone(backend.io_stats)

    def test_periodic_line(self):
        stats = FileIoStats()
        stats.add("k", "w", 2, 200)
        stats.add("k.mamba", "w", 1, 50)
        stats.add("k", "r", 1, 100)
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.tp_group = None
        cache.cache_controller = SimpleNamespace(
            storage_backend=SimpleNamespace(io_stats=stats)
        )
        log = "sglang.srt.mem_cache.unified_radix_cache"
        with patch.dict(os.environ, {"SGLANG_HICACHE_FILE_IO_LOG_INTERVAL": "0.01"}):
            with self.assertNoLogs(log, "INFO"):
                cache._maybe_log_file_io()  # first call only arms the timer
            cache._file_io_log_next = 0
            with self.assertLogs(log, "INFO") as logs:
                cache._maybe_log_file_io()
        self.assertEqual(
            logs.output[0].split("HiCache file io ")[1],
            "kv_w_files=2 kv_w_bytes=200 kv_w_skipped=0 kv_r_files=1 kv_r_bytes=100 "
            "mamba_w_files=1 mamba_w_bytes=50 mamba_w_skipped=0 mamba_r_files=0 "
            "mamba_r_bytes=0",
        )
        # Off: never logs, and a rank other than 0 stays silent.
        off = UnifiedRadixCache.__new__(UnifiedRadixCache)
        with patch.dict(os.environ, {"SGLANG_HICACHE_FILE_IO_LOG_INTERVAL": "0"}):
            with self.assertNoLogs(log, "INFO"):
                off._maybe_log_file_io()
        cache._tp_leader = False
        cache._file_io_log_next = 0
        with self.assertNoLogs(log, "INFO"):
            cache._maybe_log_file_io()


if __name__ == "__main__":
    unittest.main()
