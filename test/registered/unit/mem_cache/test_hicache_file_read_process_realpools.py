"""SGLANG_HICACHE_FILE_READ_PROCESS on the host pool classes a DSA + Mamba
hybrid prefill cell (GLM-5.3-Flash) builds: MLATokenToKVPoolHost (KV),
DSAIndexerPoolHost (indexer) and MambaPoolHost (Mamba state), on CPU, with
the file L3 backend.

The prefetch IO read of one hybrid operation (KV and indexer pages, then the
trailing state; and a read cut after some KV pages) runs in process and
again with the reader process on, and must leave the same bytes, per-page
results and acks. A cut read is made by removing the KV files from the cut
on (the reader process does not go through batch_get, which the in-process
version wraps).

The KV and indexer device pools are real DSATokenToKVPool objects on CPU;
the Mamba host pool copies from CPU conv and temporal buffers
(MambaPoolHost itself is the real class).

Two more KV layouts on the real MLA page_first host pool: logical-page KV
sharding (PageInterleaveHostPool, the controller's _kv_sharded_page_get) and
DCP (dcp_size 2, a key is one physical page per rank), each against the
in-process read.

Linux only for the reader process (memfd_create, SOCK_SEQPACKET); no GPU.
"""

import os
import shutil
import sys
import tempfile
import threading
import unittest
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

LINUX = sys.platform.startswith("linux") and hasattr(os, "memfd_create")
_ON = {
    "SGLANG_HICACHE_FILE_READ_PROCESS": "1",
    "SGLANG_HICACHE_FILE_READ_WORKERS": "4",
}

PAGE = 64
PAGES = 12
STATE_PAGES = (3, 6, PAGES)  # prefix lengths (pages) that end on a stored state


def setUpModule():
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))


def _config():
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
        model_name="glm",
        extra_config=None,
    )


def _dsa_device_pool():
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

    return DSATokenToKVPool(
        size=PAGE * 8,
        page_size=PAGE,
        kv_lora_rank=512,
        dtype=torch.float8_e4m3fn,
        qk_rope_head_dim=64,
        layer_num=2,
        device="cpu",
        enable_memory_saver=False,
        kv_cache_dim=656,
        index_head_dim=128,
    )


def _mla_host(device_pool, dcp_size=1):
    from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

    return MLATokenToKVPoolHost(
        buffer_info=device_pool.get_device_pool_infos()[0].buffer_info,
        host_to_device_ratio=(PAGES + 4) * PAGE / device_pool.size,
        host_size=0,
        # Under DCP the host pool takes the widened page (one physical page
        # per rank).
        page_size=PAGE * dcp_size,
        dcp_size=dcp_size,
        dcp_rank=0,
        layout="page_first",
        pin_memory=False,
        device="cpu",
        allocator_type="default",
        override_kv_cache_dim=device_pool.kv_cache_dim,
        device_capacity_tokens=device_pool.size,
        start_layer=device_pool.start_layer,
        end_layer=device_pool.end_layer,
        target_layer_num=device_pool.layer_num,
        layer_shard_enabled=device_pool.layer_shard_enabled,
    )


def _indexer_host(device_pool, anchor):
    from sglang.srt.mem_cache.hybrid_cache.host_pool_config import (
        prepare_host_pool_config,
    )
    from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost

    config = prepare_host_pool_config(
        root=device_pool,
        full_layer_mapping={i: i for i in range(device_pool.layer_num)},
        transfer_layer_id_max=device_pool.layer_num,
        transfer_page_size=anchor.page_size,
        packed_draft_device_pools=(),
    ).sidecars[0]
    return DSAIndexerPoolHost(
        config.buffer_info,
        layer_mapping=config.device_to_host_layer,
        target_device_layer_num=device_pool.layer_num,
        num_host_pages=anchor.page_num,
        transfer_page_size=anchor.page_size,
        layout=anchor.layout,
        buffer_device=device_pool.device,
        dtype=device_pool.store_dtype,
        layer_sharded=device_pool.layer_shard_enabled,
        pin_memory=False,
        device="cpu",
        allocator_type="default",
    )


def _mamba_device_pool():
    # The device-side buffers MambaPoolHost copies from (CPU tensors here).
    from sglang.srt.mem_cache.device_pool_info import MambaStateBufferInfo

    layers, slots = 2, 32
    return MambaStateBufferInfo(
        temporal=torch.zeros(layers, slots, 4, 16, 16, dtype=torch.float32),
        conv=(torch.zeros(layers, slots, 96, 3, dtype=torch.bfloat16),),
    )


def _mamba_host(buffer_info):
    from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost

    return MambaPoolHost(
        buffer_info,
        host_to_device_ratio=2.0,
        host_size=0,
        device_capacity=buffer_info.temporal.shape[1],
        layout="page_first",
        pin_memory=False,
    )


def _fill(pool, offset, seed):
    g = torch.Generator().manual_seed(seed)
    dummy = pool.get_dummy_flat_data_page()
    nbytes = dummy.numel() * dummy.element_size()
    raw = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=g)
    pool.set_from_flat_data_page(offset, raw.view(dummy.dtype))


def _page_bytes(pool, off):
    return pool.get_data_page(off, flat=True).contiguous().view(torch.uint8).clone()


class _Pools:
    """A source and a destination set of the three host pools."""

    def __init__(self):
        self.dev = _dsa_device_pool()
        self.mdev = _mamba_device_pool()
        self.kv = _mla_host(self.dev)
        self.idx = _indexer_host(self.dev, self.kv)
        self.mamba = _mamba_host(self.mdev)


class TestPrefetchReadOrder(unittest.TestCase):
    """The prefetch IO read of one hybrid operation on real host pools, in
    process."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="read-process-")
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.keys = [f"h{i:03d}" for i in range(PAGES)]
        src = _Pools()
        self.src = src
        # Source: KV + indexer on host pages 1..PAGES, states in slots 1..3.
        self.kv_off = [(i + 1) * PAGE for i in range(PAGES)]
        for i, off in enumerate(self.kv_off):
            _fill(src.kv, off, seed=100 + i)
            _fill(src.idx, off, seed=200 + i)
        self.state_slot = {}
        for j, p in enumerate(STATE_PAGES):
            slot = j + 1
            _fill(src.mamba, slot, seed=300 + p)
            self.state_slot[p] = slot
        writer = HiCacheFile(_config(), file_path=self.dir)
        writer.register_mem_host_pool_v2(src.kv, PoolName.KV.value)
        writer.register_mem_host_pool_v2(src.idx, PoolName.INDEXER.value)
        writer.register_mem_host_pool_v2(src.mamba, PoolName.MAMBA.value)
        idx = torch.tensor(
            [o + t for o in self.kv_off for t in range(PAGE)], dtype=torch.int64
        )
        res = writer.batch_set_v2(
            [
                PoolTransfer(name=PoolName.KV, host_indices=idx, keys=self.keys),
                PoolTransfer(name=PoolName.INDEXER, host_indices=idx, keys=self.keys),
                PoolTransfer(
                    name=PoolName.MAMBA,
                    host_indices=torch.tensor(
                        [self.state_slot[p] for p in STATE_PAGES], dtype=torch.int64
                    ),
                    keys=[self.keys[p - 1] for p in STATE_PAGES],
                ),
            ]
        )
        self.assertTrue(all(all(v) for v in res.values()))

    def _controller_in_process(self, dst, *, fail_from_page=None):
        backend = HiCacheFile(_config(), file_path=self.dir)
        backend.register_mem_host_pool_v2(dst.kv, PoolName.KV.value)
        backend.register_mem_host_pool_v2(dst.idx, PoolName.INDEXER.value)
        backend.register_mem_host_pool_v2(dst.mamba, PoolName.MAMBA.value)
        if fail_from_page is not None:
            # A read cut after this many KV pages (a deadline or an IO stall).
            orig = backend.batch_get
            bad = set(self.keys[fail_from_page:])

            def batch_get(keys, targets=None, *a, **k):
                out = orig(keys, targets, *a, **k)
                return [None if key in bad else o for key, o in zip(keys, out)]

            backend.batch_get = batch_get
            # With SGLANG_HICACHE_FILE_READ_PROCESS the KV read skips batch_get.
            orig_into_host = backend.read_pages_into_host

            def read_pages_into_host(keys, *a, **k):
                count = orig_into_host(keys, *a, **k)
                if count is None:
                    return None
                first_bad = next(
                    (i for i, key in enumerate(keys) if key in bad), len(keys)
                )
                return min(count, first_bad)

            backend.read_pages_into_host = read_pages_into_host
        ctl = HybridCacheController.__new__(HybridCacheController)
        ctl.storage_backend = backend
        ctl.storage_host_pool = dst.kv
        ctl.page_size = PAGE
        ctl.prefetch_sync_queue = Queue()
        ctl.storage_stop_event = threading.Event()
        ctl.page_get_func = ctl._generic_page_get
        ctl.mem_pool_host = SimpleNamespace(
            entry_map={
                PoolName.MAMBA: SimpleNamespace(host_pool=dst.mamba),
                PoolName.INDEXER: SimpleNamespace(host_pool=dst.idx),
            }
        )
        return ctl

    def _operation(self, dst_kv_off, mamba_slot):
        op = PrefetchOperation(
            CacheRequestHandle("r", 0),
            list(range(PAGES * PAGE)),
            pool_transfers=[
                PoolTransfer(name=PoolName.INDEXER, indices_from_pool=PoolName.KV),
                PoolTransfer(
                    name=PoolName.MAMBA,
                    host_indices=torch.tensor([mamba_slot], dtype=torch.int64),
                    keys=["__placeholder__"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                ),
            ],
        )
        op.hash_value = list(self.keys)
        op.host_indices = torch.tensor(
            [o + t for o in dst_kv_off for t in range(PAGE)], dtype=torch.int64
        )
        op.storage_hit_count = PAGES * PAGE
        return op

    def _controller(self, dst, *, fail_from_page=None):
        return self._controller_in_process(dst, fail_from_page=fail_from_page)

    def _acks(self, ctl):
        out = []
        while not ctl.prefetch_sync_queue.empty():
            out.append(ctl.prefetch_sync_queue.get())
        return out

    def _check_pages(self, dst, dst_kv_off, pages):
        for i in range(pages):
            self.assertTrue(
                torch.equal(
                    _page_bytes(dst.kv, dst_kv_off[i]),
                    _page_bytes(self.src.kv, self.kv_off[i]),
                ),
                f"kv page {i}",
            )
            self.assertTrue(
                torch.equal(
                    _page_bytes(dst.idx, dst_kv_off[i]),
                    _page_bytes(self.src.idx, self.kv_off[i]),
                ),
                f"indexer page {i}",
            )

    def _check_state(self, dst, dst_slot, page):
        self.assertTrue(
            torch.equal(
                _page_bytes(dst.mamba, dst_slot),
                _page_bytes(self.src.mamba, self.state_slot[page]),
            ),
            f"state at page {page} in slot {dst_slot}",
        )

    def _run(self, *, fail_from=None):
        dst = _Pools()
        # Destination pages in reverse order, so a key-to-slot mix-up shows.
        dst_kv_off = [(PAGES - i + 2) * PAGE for i in range(PAGES)]
        ctl = self._controller(dst, fail_from_page=fail_from)
        op = self._operation(dst_kv_off, mamba_slot=10)
        ctl._page_transfer_with_stable_layout(op)
        return dst, dst_kv_off, op, self._acks(ctl)

    def test_default_order(self):
        dst, off, op, acks = self._run()
        kinds = ["pool" if a.pool_hits is not None else "kv" for a in acks]
        self.assertEqual(kinds[-1], "pool")
        self.assertTrue(all(k == "kv" for k in kinds[:-1]))
        self.assertEqual(acks[-2].completed_tokens, PAGES * PAGE)
        self.assertEqual(acks[-1].pool_hits, {PoolName.MAMBA: 1})
        self._check_pages(dst, off, PAGES)
        self._check_state(dst, 10, PAGES)

    def test_cut_read(self):
        dst, off, op, acks = self._run(fail_from=8)
        kv_acks = [a for a in acks if a.pool_hits is None]
        self.assertEqual(kv_acks[-1].completed_tokens, 8 * PAGE)
        # A cut KV read skips the trailing state read.
        self.assertFalse(acks[-1].pool_hits.get(PoolName.MAMBA, 0))
        self._check_pages(dst, off, 8)


@unittest.skipUnless(LINUX, "reader process needs Linux memfd_create")
class TestPrefetchReadOrderProcess(TestPrefetchReadOrder):
    def _controller(self, dst, *, fail_from_page=None):
        if fail_from_page is not None:
            probe = HiCacheFile(_config(), file_path=self.dir)
            for key in self.keys[fail_from_page:]:
                path = os.path.join(self.dir, f"{probe._get_suffixed_key(key)}.bin")
                if os.path.exists(path):
                    os.remove(path)
        with patch.dict(os.environ, _ON):
            ctl = self._controller_in_process(dst)
        backend = ctl.storage_backend
        self.addCleanup(backend.close)
        self.assertIsNotNone(backend._read_process)
        # Count the calls that went through the helper.
        self.calls = []
        orig = backend._process_read

        def counting(keys, sizes, consume):
            self.calls.append(len(keys))
            return orig(keys, sizes, consume)

        backend._process_read = counting
        return ctl

    def _run(self, **kwargs):
        out = super()._run(**kwargs)
        self.assertTrue(self.calls, "no read went through the reader process")
        return out


@unittest.skipUnless(LINUX, "reader process needs Linux memfd_create")
class TestHostPageViews(unittest.TestCase):
    """The single index_copy_ path covers the KV pool (page_first); every
    pool's copy is byte-exact either way."""

    def test_views_and_copies(self):
        pools = _Pools()
        with patch.dict(os.environ, _ON):
            backend = HiCacheFile(_config(), file_path="/tmp/unused-inf1099")
        self.addCleanup(backend.close)
        self.assertIsNotNone(backend._host_page(pools.kv)[3])
        for name, pool in (
            ("kv", pools.kv),
            ("indexer", pools.idx),
            ("mamba", pools.mamba),
        ):
            with self.subTest(pool=name):
                _, page_bytes, _, _ = backend._host_page(pool)
                span = getattr(pool, "page_size", 1) or 1
                # Two pages staged out of order into rows 5 and 2.
                src = [
                    torch.randint(0, 256, (page_bytes,), dtype=torch.uint8)
                    for _ in range(2)
                ]
                staging = torch.cat(src)
                result = type(
                    "R",
                    (),
                    {"status": [1, 1], "staging": staging, "offsets": [0, page_bytes]},
                )()
                firsts = torch.tensor([5 * span, 2 * span])
                backend._copy_into_host(pool, result, firsts, [0, 1])
                for row, want in zip((5, 2), src):
                    got = (
                        pool.get_data_page(row * span, flat=True)
                        .contiguous()
                        .view(torch.uint8)
                    )
                    self.assertTrue(torch.equal(got, want))


@unittest.skipUnless(LINUX, "reader process needs Linux memfd_create")
class TestV2SameAsInProcess(unittest.TestCase):
    """batch_get_v2 over all three pools, with a missing indexer page and a
    missing state: per-page results and host bytes equal the in-process
    path's."""

    setUp = TestPrefetchReadOrder.setUp

    def test_v2(self):
        probe = HiCacheFile(_config(), file_path=self.dir)
        for key in (
            probe._log_key(PoolName.INDEXER, self.keys[4]),
            probe._log_key(PoolName.MAMBA, self.keys[STATE_PAGES[1] - 1]),
        ):
            path = os.path.join(self.dir, f"{probe._get_suffixed_key(key)}.bin")
            if os.path.exists(path):
                os.remove(path)
        outs = []
        for env in ({}, _ON):
            dst = _Pools()
            with patch.dict(os.environ, env):
                backend = HiCacheFile(_config(), file_path=self.dir)
            self.addCleanup(backend.close)
            backend.register_mem_host_pool_v2(dst.kv, PoolName.KV.value)
            backend.register_mem_host_pool_v2(dst.idx, PoolName.INDEXER.value)
            backend.register_mem_host_pool_v2(dst.mamba, PoolName.MAMBA.value)
            idx = torch.tensor(
                [o + t for o in reversed(self.kv_off) for t in range(PAGE)],
                dtype=torch.int64,
            )
            res = backend.batch_get_v2(
                [
                    PoolTransfer(name=PoolName.KV, host_indices=idx, keys=self.keys),
                    PoolTransfer(
                        name=PoolName.INDEXER, host_indices=idx, keys=self.keys
                    ),
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=torch.tensor([7, 8, 9], dtype=torch.int64),
                        keys=[self.keys[p - 1] for p in STATE_PAGES],
                    ),
                ]
            )
            outs.append((res, dst))
        (res0, d0), (res1, d1) = outs
        self.assertEqual(res1, res0)
        self.assertFalse(res0[PoolName.INDEXER][4])
        self.assertEqual(res0[PoolName.MAMBA], [True, False, True])
        for off in self.kv_off:
            self.assertTrue(
                torch.equal(_page_bytes(d0.kv, off), _page_bytes(d1.kv, off))
            )
            self.assertTrue(
                torch.equal(_page_bytes(d0.idx, off), _page_bytes(d1.idx, off))
            )
        for slot in (7, 8, 9):
            self.assertTrue(
                torch.equal(_page_bytes(d0.mamba, slot), _page_bytes(d1.mamba, slot))
            )


def _write_kv_files(directory, src, keys, offsets, span):
    """Store src's KV pages at the given logical offsets under keys."""
    writer = HiCacheFile(_config(), file_path=directory)
    writer.register_mem_host_pool_v2(src, PoolName.KV.value)
    idx = torch.tensor([o + t for o in offsets for t in range(span)])
    res = writer.batch_set_v2(
        [PoolTransfer(name=PoolName.KV, host_indices=idx, keys=keys)]
    )
    assert all(all(v) for v in res.values()), res
    return writer


def _remove_file(writer, directory, key):
    name = writer._get_suffixed_key(writer._log_key(PoolName.KV, key))
    os.remove(os.path.join(directory, f"{name}.bin"))


def _kv_controller(backend, host_pool, page_size):
    from sglang.srt.managers.cache_controller import HiCacheController

    ctl = HiCacheController.__new__(HiCacheController)
    ctl.storage_backend = backend
    ctl.storage_host_pool = host_pool
    ctl.page_size = page_size
    return ctl


_OP = SimpleNamespace(request_id="r", is_terminated=lambda: False)


@unittest.skipUnless(LINUX, "reader process needs Linux memfd_create")
class TestKvShardedPageGet(unittest.TestCase):
    """Logical-page KV sharding, 2 shards, this rank 1: a batch's pages
    alternate owners, the rank reads only its own (as local whole-page rows
    of a page_first MLA pool, through the single-copy view), and a missing
    owned page limits the prefix at its batch position, as in process."""

    def test_same_as_in_process(self):
        from sglang.srt.mem_cache.page_interleave import (
            PageInterleavePlacement,
            PageShardSpec,
        )
        from sglang.srt.mem_cache.pool_host.page_interleave import (
            PageInterleaveHostPool,
        )

        directory = tempfile.mkdtemp(prefix="read-process-shard-")
        self.addCleanup(shutil.rmtree, directory, True)
        dev = _dsa_device_pool()
        keys = [f"s{i:03d}" for i in range(8)]
        src = _mla_host(dev)
        src_off = [(i + 1) * PAGE for i in range(len(keys))]
        for i, off in enumerate(src_off):
            _fill(src, off, seed=500 + i)
        writer = _write_kv_files(directory, src, keys, src_off, PAGE)
        _remove_file(writer, directory, keys[5])  # owned by rank 1

        spec = PageShardSpec(
            shard_rank=1,
            shard_size=2,
            page_size=PAGE,
            max_prefix_tokens=0,
            chunk_tokens=0,
        )
        # Batch position i is logical page 2 + i: owner i % 2, local page
        # 1 + i // 2.
        logical = torch.tensor(
            [(2 + i) * PAGE + t for i in range(len(keys)) for t in range(PAGE)]
        )
        outs = []
        for env in ({}, _ON):
            with patch.dict(os.environ, env):
                backend = HiCacheFile(_config(), file_path=directory)
            self.addCleanup(backend.close)
            dst = PageInterleaveHostPool(_mla_host(dev), PageInterleavePlacement(spec))
            calls = []
            if env:
                self.assertIsNotNone(backend._read_process)
                self.assertIsNotNone(backend._host_page(dst)[3])
                orig = backend._process_read

                def counting(k, sizes, consume, orig=orig):
                    calls.append(list(k))
                    return orig(k, sizes, consume)

                backend._process_read = counting
            ctl = _kv_controller(backend, dst, PAGE)
            outs.append((ctl._kv_sharded_page_get(_OP, keys, logical), dst))
            if env:
                # Only the owned keys went to the reader process.
                self.assertEqual(calls, [[keys[i] for i in (1, 3, 5, 7)]])
                self.assertFalse(backend._read_process.broken)
        (count0, dst0), (count1, dst1) = outs
        self.assertEqual(count0, 5)
        self.assertEqual(count1, count0)
        for local_page, i in ((1, 1), (2, 3), (3, 5), (4, 7)):
            off = local_page * PAGE
            self.assertTrue(
                torch.equal(_page_bytes(dst1, off), _page_bytes(dst0, off)),
                f"local page {local_page}",
            )
            if i < 5:
                self.assertTrue(
                    torch.equal(_page_bytes(dst1, off), _page_bytes(src, src_off[i]))
                )


@unittest.skipUnless(LINUX, "reader process needs Linux memfd_create")
class TestDcpPool(unittest.TestCase):
    """DCP, dcp_size 2: a key covers a widened (logical) page backed by one
    physical page on this rank. The single-copy view is refused (logical
    pages are not one page apart in memory) and the page-by-page copy
    addresses the logical indices; bytes and counts equal in process."""

    def test_same_as_in_process(self):
        directory = tempfile.mkdtemp(prefix="read-process-dcp-")
        self.addCleanup(shutil.rmtree, directory, True)
        dev = _dsa_device_pool()
        wide = 2 * PAGE
        keys = [f"d{i:03d}" for i in range(6)]
        src = _mla_host(dev, dcp_size=2)
        src_off = [(i + 1) * wide for i in range(len(keys))]
        for i, off in enumerate(src_off):
            _fill(src, off, seed=700 + i)
        writer = _write_kv_files(directory, src, keys, src_off, wide)
        _remove_file(writer, directory, keys[4])
        # Destination logical pages in reverse order.
        dst_off = [(len(keys) - i + 1) * wide for i in range(len(keys))]
        host_indices = torch.tensor([o + t for o in dst_off for t in range(wide)])
        outs = []
        for env in ({}, _ON):
            with patch.dict(os.environ, env):
                backend = HiCacheFile(_config(), file_path=directory)
            self.addCleanup(backend.close)
            dst = _mla_host(dev, dcp_size=2)
            if env:
                self.assertIsNotNone(backend._read_process)
                self.assertIsNone(backend._host_page(dst)[3])
            ctl = _kv_controller(backend, dst, wide)
            outs.append((ctl._generic_page_get(_OP, keys, host_indices), dst))
            if env:
                self.assertFalse(backend._read_process.broken)
        (count0, dst0), (count1, dst1) = outs
        self.assertEqual(count0, 4)
        self.assertEqual(count1, count0)
        for i, off in enumerate(dst_off):
            self.assertTrue(
                torch.equal(_page_bytes(dst1, off), _page_bytes(dst0, off)),
                f"page {i}",
            )
            if i < 4:
                self.assertTrue(
                    torch.equal(_page_bytes(dst1, off), _page_bytes(src, src_off[i]))
                )


if __name__ == "__main__":
    unittest.main()
