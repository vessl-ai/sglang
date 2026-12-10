"""
GPU test for HiCache direct storage -> GPU reads (cuFile / GDS).

Writes MLA KV and DSA indexer pages to the file backend through the host pools,
then loads the same files into the GPU KV pool twice: through the host path
(file -> host pool -> GPU) and through the direct path (file -> GPU staging ->
GPU), and compares the bytes. The direct path's load runs on a side stream
after the synchronous cuFile reads return, which is the visibility the engine
relies on.

Needs CUDA and ``cuda.bindings.cufile``. Set SGLANG_TEST_GDS_DIR to a directory
on the storage under test (O_DIRECT must work there); otherwise a temporary
directory is used and the test skips if the cuFile probe fails there. The
bytes are checked whichever way cuFile reads (straight into GPU memory or its
POSIX fallback through a host bounce buffer); the probe's ``read_path`` says
which, and SGLANG_TEST_GDS_EXPECT_DIRECT=1 makes anything but direct a failure.
"""

import os
import shutil
import tempfile
import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.storage.file.gds_read import GdsReadStaging
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-small")

PAGE = 64
LAYERS = 2


def _cufile_available() -> bool:
    try:
        from cuda.bindings import cufile  # noqa: F401
    except ImportError:
        return False
    return True


def _make_indexer_host(pool, anchor):
    from sglang.srt.mem_cache.hybrid_cache.host_pool_config import (
        prepare_host_pool_config,
    )

    config = prepare_host_pool_config(
        root=pool,
        full_layer_mapping={i: i for i in range(pool.layer_num)},
        transfer_layer_id_max=pool.layer_num,
        transfer_page_size=anchor.page_size,
        packed_draft_device_pools=(),
    ).sidecars[0]
    return DSAIndexerPoolHost(
        config.buffer_info,
        layer_mapping=config.device_to_host_layer,
        target_device_layer_num=pool.layer_num,
        num_host_pages=anchor.page_num,
        transfer_page_size=anchor.page_size,
        layout="page_first",
        buffer_device=pool.device,
        dtype=pool.store_dtype,
        layer_sharded=pool.layer_shard_enabled,
        pin_memory=True,
        device="cpu",
    )


def _tokens(pages, device="cuda"):
    return torch.cat(
        [torch.arange(p * PAGE, (p + 1) * PAGE, dtype=torch.int64) for p in pages]
    ).to(device)


@unittest.skipUnless(
    torch.cuda.is_available() and is_cuda() and _cufile_available(),
    "needs CUDA and cuda.bindings.cufile",
)
class TestGdsReadMatchesHostPath(unittest.TestCase):
    def setUp(self):
        cm = get_parallel().override(attn_dcp_size=1)
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)
        base = os.environ.get("SGLANG_TEST_GDS_DIR")
        self.dir = tempfile.mkdtemp(dir=base)
        self.addCleanup(shutil.rmtree, self.dir, True)

        self.device_pool = DSATokenToKVPool(
            size=PAGE * 16,
            page_size=PAGE,
            kv_lora_rank=512,
            dtype=torch.bfloat16,
            qk_rope_head_dim=64,
            layer_num=LAYERS,
            device="cuda",
            enable_memory_saver=False,
            kv_cache_dim=576,
            index_head_dim=128,
        )
        pool = self.device_pool
        self.kv_host = MLATokenToKVPoolHost(
            buffer_info=pool.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=PAGE,
            layout="page_first",
            pin_memory=True,
            device="cpu",
            override_kv_cache_dim=pool.kv_cache_dim,
            device_capacity_tokens=pool.size,
            start_layer=pool.start_layer,
            end_layer=pool.end_layer,
            target_layer_num=pool.layer_num,
        )
        self.idx_host = _make_indexer_host(pool, self.kv_host)
        self.addCleanup(self.kv_host.destroy)
        self.addCleanup(self.idx_host.destroy)

        config = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=True,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="gds-gpu-test",
        )
        with envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(self.dir):
            self.backend = HiCacheFile(config)
        self.backend.register_mem_pool_host(self.kv_host)
        self.backend.register_mem_host_pool_v2(self.kv_host, PoolName.KV)
        self.backend.register_mem_host_pool_v2(self.idx_host, PoolName.INDEXER)

    def _device_pages(self, pages):
        kv = [buf[_tokens(pages)].clone() for buf in self.device_pool.kv_buffer]
        idx = [
            buf[torch.tensor(pages, device="cuda")].clone()
            for buf in self.device_pool.index_k_with_scale_buffer
        ]
        return kv, idx

    def _assert_same(self, a, b):
        for x, y in zip(a[0] + a[1], b[0] + b[1], strict=True):
            self.assertTrue(
                torch.equal(x.view(torch.uint8), y.view(torch.uint8)),
                "page bytes differ",
            )

    def test_direct_read_matches_host_read(self):
        pool = self.device_pool
        for layer in range(LAYERS):
            kv = pool.kv_buffer[layer]
            kv.copy_(torch.randn(kv.shape, device="cuda").to(kv.dtype))
            idx = pool.index_k_with_scale_buffer[layer]
            idx.copy_(
                torch.randint(0, 256, idx.shape, device="cuda", dtype=torch.uint8)
            )
        src_pages = [1, 2, 3]
        original = self._device_pages(src_pages)

        # Write: device -> host pages 0..2 -> files, as the backup path does.
        keys = ["p0", "p1", "p2"]
        host_slots = _tokens([0, 1, 2])
        for host in (self.kv_host, self.idx_host):
            # The staged write-back kernel takes CPU host indices, as the
            # controller's _move_write_operation passes them.
            slots = host_slots.cpu() if host.can_use_write_back_jit else host_slots
            host.backup_from_device_all_layer(
                pool, slots, _tokens(src_pages), "kernel"
            )
        torch.cuda.synchronize()
        written = self.backend.batch_set_v2(
            [
                PoolTransfer(name=name, host_indices=host_slots.cpu(), keys=keys)
                for name in (PoolName.KV, PoolName.INDEXER)
            ]
        )
        all_ok = {PoolName.KV: [True] * 3, PoolName.INDEXER: [True] * 3}
        self.assertEqual(written, all_ok)

        # Host path: files -> host pages 5..7 -> device pages 8..10.
        host_read_slots = _tokens([5, 6, 7], device="cpu")
        read = self.backend.batch_get_v2(
            [
                PoolTransfer(name=name, host_indices=host_read_slots, keys=keys)
                for name in (PoolName.KV, PoolName.INDEXER)
            ]
        )
        self.assertEqual(read, all_ok)
        for layer in range(LAYERS):
            for host in (self.kv_host, self.idx_host):
                host.load_to_device_per_layer(
                    pool, host_read_slots.cuda(), _tokens([8, 9, 10]), layer, "kernel"
                )
        torch.cuda.synchronize()
        via_host = self._device_pages([8, 9, 10])
        self._assert_same(via_host, original)

        # Direct path: files -> GPU staging -> device pages 12..14.
        staging = GdsReadStaging.create(
            self.kv_host,
            {PoolName.INDEXER: self.idx_host},
            staging_bytes=8 << 20,
            num_workers=4,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        self.addCleanup(staging.close)
        reason = staging.probe(self.dir, tag="gpu-test", require_direct=False)
        if reason is not None:
            self.skipTest(f"cuFile probe failed in {self.dir}: {reason}")
        print(f"cuFile read path: {staging.read_path}")
        if os.environ.get("SGLANG_TEST_GDS_EXPECT_DIRECT") == "1":
            self.assertEqual(staging.read_path, "direct")
        self.backend.attach_gds_reader(
            staging.reader, {PoolName.KV: staging.kv_pool, **staging.sidecar_pools}
        )
        slots = staging.kv_pool.alloc(3 * PAGE)
        got = self.backend.batch_get_to_staging(
            [
                PoolTransfer(name=name, host_indices=slots, keys=keys)
                for name in (PoolName.KV, PoolName.INDEXER)
            ]
        )
        self.assertEqual(got, all_ok)
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for layer in range(LAYERS):
                for staged in (staging.kv_pool, *staging.sidecar_pools.values()):
                    staged.load_to_device_per_layer_physical(
                        pool, slots.cuda(), _tokens([12, 13, 14]), layer, "kernel"
                    )
        stream.synchronize()
        direct = self._device_pages([12, 13, 14])
        self._assert_same(direct, via_host)
        self._assert_same(direct, original)
        staging.kv_pool.free(slots)
        self.assertEqual(staging.kv_pool.available_size(), staging.kv_pool.size)


if __name__ == "__main__":
    unittest.main()
