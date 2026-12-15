"""CPU tests for the HiCache L2 round-trip digest (``mem_cache/l2_digest.py``).

The device buffers are CPU tensors here and the copies are emulated, so the
tests cover everything except the CUDA kernel and the streams: the reference
digest, the segment layout the kernel reads, page ids, sampling, the buffer
catalog, the backup and load bookkeeping, fault injection and the controller
hooks.
"""

import os
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache import l2_digest as d
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.l2_transfer import TransferCompletion
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _rand(shape, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen)


def _completion(timing=False):
    return TransferCompletion(d._DoneEvent(), d._DoneEvent(), timing)


class TestReferenceDigest(CustomTestCase):
    def test_segments_match_zlib_over_concatenated_items(self):
        buf = _rand((10000,), 1)
        base = buf.data_ptr()
        raw = buf.numpy().tobytes()
        groups = [
            d.BufferGroup("a", d.PAGE, (base + 1, base + 3001), (3000, 3000), (33, 7)),
            d.BufferGroup(
                "b",
                d.PAGE,
                (base + 6000, base + 7000, base + 8003),
                (1000,) * 3,
                (0, 50, 9),
            ),
        ]
        ids = torch.tensor([0, 4, 2], dtype=torch.int64)
        # Splitting items into short entries must not change the digest.
        for chunk in (1 << 20, 16, 5):
            tables = d.segment_tables(d.columns_for(groups, chunk), "cpu")
            got = d.digest_ids(d.HostAdlerEngine(), tables, ids)
            self.assertEqual(tuple(got.shape), (3, 2))
            for r, x in enumerate(ids.tolist()):
                for g, group in enumerate(groups):
                    concat = b"".join(
                        raw[p - base + x * n : p - base + (x + 1) * n]
                        for p, n in zip(group.ptrs, group.item_lens)
                    )
                    self.assertEqual(int(got[r, g]), zlib.adler32(concat), chunk)

    def test_segment_layout_is_id_major_and_padded(self):
        groups = [
            d.BufferGroup("a", d.PAGE, (1000, 2000), (99, 99), (10, 20)),
            d.BufferGroup("b", d.SLOT, (5000,), (99,), (3,)),
        ]
        tables = d.segment_tables(d.columns_for(groups, 8), "cpu")
        seg_ptrs, seg_lens, n = d.build_segments(tables, torch.tensor([2, 5]))
        self.assertEqual(n, 4)
        self.assertEqual(seg_ptrs.numel(), 4 * d.SEGMENT_ITEMS)
        view_p = seg_ptrs.view(2, 2, d.SEGMENT_ITEMS)
        view_l = seg_lens.view(2, 2, d.SEGMENT_ITEMS)
        # Item stride stays the item length; entries are at most 8 bytes long.
        self.assertEqual(
            view_p[1, 0, :5].tolist(),
            [1000 + 50, 1008 + 50, 2000 + 100, 2008 + 100, 2016 + 100],
        )
        self.assertEqual(view_l[1, 0, :6].tolist(), [8, 2, 8, 8, 4, 0])
        self.assertEqual(view_p[0, 1, 0].item(), 5000 + 2 * 3)
        self.assertTrue(bool((view_l[:, :, 5:] == 0).all()))
        self.assertEqual(seg_lens.dtype, torch.int32)

    def test_empty_segment_is_adler_identity(self):
        group = d.BufferGroup("z", d.PAGE, (1234,), (0,), (0,))
        tables = d.segment_tables(d.columns_for([group], 16), "cpu")
        got = d.digest_ids(d.HostAdlerEngine(), tables, torch.tensor([3]))
        self.assertEqual(int(got[0, 0]), 1)

    def test_self_test_passes_on_cpu(self):
        self.assertIsNone(d._self_test(d.HostAdlerEngine(), torch.device("cpu")))


class TestPageIds(CustomTestCase):
    def test_aligned_runs_and_bad_runs(self):
        p = 4
        tokens = torch.cat(
            [
                torch.arange(8, 12),  # page 2
                torch.arange(0, 4),  # page 0
                torch.tensor([13, 14, 15, 16]),  # misaligned
                torch.tensor([20, 21, 23, 22]),  # not one run
            ]
        )
        ids, ok = d.page_ids_from_tokens(tokens, p)
        self.assertEqual(ids[:2].tolist(), [2, 0])
        self.assertEqual(ok.tolist(), [True, True, False, False])


class TestSampling(CustomTestCase):
    def test_rates_and_determinism(self):
        self.assertFalse(any(d.node_sampled(i, 0.0) for i in range(100)))
        self.assertTrue(all(d.node_sampled(i, 1.0) for i in range(100)))
        picks = [d.node_sampled(i, 0.3, seed=5) for i in range(20000)]
        self.assertAlmostEqual(sum(picks) / len(picks), 0.3, delta=0.02)
        self.assertEqual(picks, [d.node_sampled(i, 0.3, seed=5) for i in range(20000)])
        self.assertNotEqual(
            picks, [d.node_sampled(i, 0.3, seed=6) for i in range(20000)]
        )

    def test_parse_inject(self):
        spec = d.parse_inject("index_k:flip:0.5")
        self.assertEqual((spec.group, spec.mode, spec.rate), ("index_k", "flip", 0.5))
        self.assertTrue(spec.matches("index_k"))
        self.assertTrue(spec.matches("index_k#1"))
        self.assertFalse(spec.matches("draft_index_k"))
        self.assertTrue(d.parse_inject("mamba:zero:1").matches("mamba:conv"))
        self.assertIsNone(d.parse_inject(""))
        for bad in ("kv:flip", "kv:melt:0.5", "kv:flip:0", "kv:flip:2"):
            with self.assertRaises(ValueError):
                d.parse_inject(bad)


class TestCatalog(CustomTestCase):
    def test_large_groups_span_several_columns(self):
        n = d.SEGMENT_ITEMS + 10
        group = d.BufferGroup("kv", d.PAGE, tuple(range(n)), (1,) * n, (1,) * n)
        columns = d.columns_for([group], 16)
        self.assertEqual([c.name for c in columns], ["kv#0", "kv#1"])
        self.assertEqual({c.group for c in columns}, {"kv"})
        self.assertEqual(len(columns[1].bases), 10)
        # A 100-byte item in 16-byte entries: 7 entries, the last 4 bytes.
        big = d.BufferGroup("m", d.SLOT, (0,), (1000,), (100,))
        (column,) = d.columns_for([big], 16)
        self.assertEqual(column.lengths, (16,) * 6 + (4,))
        self.assertEqual(set(column.strides), {100})

    def test_split_by_item_names_layers(self):
        group = d.BufferGroup("index_k", d.PAGE, (1, 2, 3), (9, 9, 9), (4, 0, 4))
        self.assertEqual(
            [g.name for g in d.split_by_item([group])], ["index_k@0", "index_k@2"]
        )

    def test_minimax_sparse_pool(self):
        from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool

        dense, sparse = [0, 1, 2], [3, 4, 5, 6]
        pool = MiniMaxSparseKVPool(
            size=8,
            page_size=4,
            dtype=torch.float32,
            head_num=2,
            head_dim=8,
            idx_head_dim=16,
            dense_layer_ids=dense,
            sparse_layer_ids=sparse,
            disable_value_sparse_layer_ids=sparse,
            device="cpu",
            start_layer=0,
            end_layer=7,
        )
        groups, excluded = d.build_catalog(pool)
        by_name = {g.name: g for g in groups}
        self.assertEqual(set(by_name), {"kv", "index_k", "dense_kv"})
        self.assertEqual(by_name["kv"].ptrs, tuple(pool.get_sparse_kv_buf_infos()[0]))
        self.assertEqual(
            by_name["index_k"].ptrs, tuple(pool.get_index_k_state_buf_infos()[0])
        )
        self.assertEqual(
            by_name["dense_kv"].ptrs, tuple(pool.get_dense_kv_state_buf_infos()[0])
        )
        self.assertTrue(all(g.index == d.PAGE for g in groups))
        self.assertEqual(excluded, [])

    def test_dsa_pool_lists_index_k_beside_kv(self):
        from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
        from sglang.srt.runtime_context import get_parallel

        try:
            with get_parallel().override(attn_dcp_size=1):
                pool = DSATokenToKVPool(
                    size=64 * 4,
                    page_size=64,
                    kv_lora_rank=128,
                    dtype=torch.bfloat16,
                    qk_rope_head_dim=32,
                    layer_num=2,
                    device="cpu",
                    enable_memory_saver=False,
                    kv_cache_dim=576,
                    index_head_dim=128,
                )
        except Exception as error:  # the pool may need a GPU platform
            self.skipTest(f"DSATokenToKVPool cannot be built on CPU: {error!r}")
        groups, _ = d.build_catalog(pool, draft_pools=(pool,))
        names = [g.name for g in groups]
        self.assertEqual(names, ["kv", "index_k", "draft_kv", "draft_index_k"])
        kv, index_k = groups[0], groups[1]
        self.assertEqual(kv.ptrs, tuple(b.data_ptr() for b in pool.kv_buffer))
        self.assertEqual(kv.item_lens[0], pool.kv_buffer[0][0].nbytes * 64)
        self.assertEqual(index_k.ptrs, tuple(pool.get_state_buf_infos()[0]))


class _FakeHostPool:
    """Hands out page-aligned host slots in order; ``alloc`` is what the
    tracker wraps to forget digests of reused slots."""

    def __init__(self, size, page):
        self.next = 0
        self.size = size
        self.page = page

    def alloc(self, n):
        if self.next + n > self.size:
            self.next = 0
        out = torch.arange(self.next, self.next + n, dtype=torch.int64)
        self.next += n
        return out


class _Rig:
    """CPU stand-ins for device buffers (KV token rows, index-K page rows,
    two recurrent-state fields) and their host copies."""

    P, L, KV_ROW, IDX_PAGE = 4, 3, 24, 40
    DEV_PAGES, HOST_PAGES, SLOTS, HOST_SLOTS = 16, 32, 8, 16

    def __init__(self, sample=1.0, inject=None):
        P, L = self.P, self.L
        self.kv = [_rand((self.DEV_PAGES * P, self.KV_ROW), 10 + i) for i in range(L)]
        self.idx = [_rand((self.DEV_PAGES, self.IDX_PAGE), 20 + i) for i in range(L)]
        self.conv = [_rand((self.SLOTS, 20), 30 + i) for i in range(L)]
        self.temporal = [_rand((self.SLOTS, 36), 40 + i) for i in range(L)]
        self.host_kv = [
            torch.zeros(self.HOST_PAGES * P, self.KV_ROW, dtype=torch.uint8)
            for _ in range(L)
        ]
        self.host_idx = [
            torch.zeros(self.HOST_PAGES, self.IDX_PAGE, dtype=torch.uint8)
            for _ in range(L)
        ]
        self.host_conv = [
            torch.zeros(self.HOST_SLOTS, 20, dtype=torch.uint8) for _ in range(L)
        ]
        self.host_temporal = [
            torch.zeros(self.HOST_SLOTS, 36, dtype=torch.uint8) for _ in range(L)
        ]

        def group(name, index, tensors, item_len):
            return d.BufferGroup(
                name,
                index,
                tuple(t.data_ptr() for t in tensors),
                tuple(t.nbytes for t in tensors),
                (item_len,) * len(tensors),
            )

        page_groups = [
            group("kv", d.PAGE, self.kv, P * self.KV_ROW),
            group("index_k", d.PAGE, self.idx, self.IDX_PAGE),
        ]
        slot_groups = [
            group("mamba:conv", d.SLOT, self.conv, 20),
            group("mamba:temporal", d.SLOT, self.temporal, 36),
        ]
        config = d.DigestConfig(sample=sample, inject=inject, log_interval=1e9)
        self.tracker = d.L2DigestTracker(
            page_groups=page_groups,
            slot_groups=slot_groups,
            page_size=P,
            device="cpu",
            config=config,
        )
        self.host_pool = _FakeHostPool(self.HOST_PAGES * P, P)
        self.mamba_host = _FakeHostPool(self.HOST_SLOTS, 1)
        self.tracker.watch_host_pool(self.host_pool, d.PAGE)
        self.tracker.watch_host_pool(self.mamba_host, d.SLOT)

    def tokens(self, pages):
        return torch.cat([torch.arange(p * self.P, (p + 1) * self.P) for p in pages])

    def backup(self, node, dev_pages, dev_slot=None):
        P = self.P
        host = self.host_pool.alloc(len(dev_pages) * P)
        transfers = []
        host_slot = None
        if dev_slot is not None:
            host_slot = self.mamba_host.alloc(1)
            transfers.append(
                PoolTransfer(
                    name=PoolName.MAMBA,
                    host_indices=host_slot,
                    device_indices=torch.tensor([dev_slot]),
                )
            )
        op = SimpleNamespace(
            node_ids=[node],
            host_indices=host,
            device_indices=self.tokens(dev_pages),
            pool_transfers=transfers,
        )
        plan = self.tracker.plan_backup([op])
        # The D2H copy of every buffer the host side stores.
        for layer in range(self.L):
            self.host_kv[layer][host] = self.kv[layer][self.tokens(dev_pages)]
            hp = host.view(-1, P)[:, 0] // P
            self.host_idx[layer][hp] = self.idx[layer][torch.tensor(dev_pages)]
            if dev_slot is not None:
                self.host_conv[layer][host_slot] = self.conv[layer][dev_slot]
                self.host_temporal[layer][host_slot] = self.temporal[layer][dev_slot]
        completion = _completion()
        if plan is not None:
            completion = self.tracker.submit_backup(plan, completion, None)
        self.tracker.poll()
        return host, host_slot

    def load(
        self,
        node,
        host,
        new_pages,
        *,
        skip=(),
        host_slot=None,
        new_slot=None,
        cow_slot=None,
        new_tokens=None,
    ):
        P = self.P
        tokens = self.tokens(new_pages) if new_tokens is None else new_tokens
        hp = host.view(-1, P)[:, 0] // P
        for layer in range(self.L):
            if "kv" not in skip:
                self.kv[layer][tokens] = self.host_kv[layer][host]
            if "index_k" not in skip:
                self.idx[layer][torch.tensor(new_pages)] = self.host_idx[layer][hp]
            for slot in (new_slot, cow_slot):
                if slot is not None and "mamba" not in skip:
                    self.conv[layer][slot] = self.host_conv[layer][host_slot]
                    self.temporal[layer][slot] = self.host_temporal[layer][host_slot]
        transfers = []
        if new_slot is not None:
            transfers.append(
                PoolTransfer(
                    name=PoolName.MAMBA,
                    host_indices=host_slot,
                    device_indices=torch.tensor([new_slot]),
                    nodes_to_load=[node],
                )
            )
        if cow_slot is not None:
            transfers.append(
                PoolTransfer(
                    name=PoolName.MAMBA,
                    host_indices=host_slot,
                    device_indices=torch.tensor([cow_slot]),
                )
            )
        op = SimpleNamespace(
            node_ids=[node],
            host_indices=host,
            device_indices=tokens,
            pool_transfers=transfers,
        )
        plan = self.tracker.plan_load([op])
        completion = _completion(timing=True)
        if plan is not None:
            completion = self.tracker.submit_load(plan, completion, None)
        self.tracker.poll()
        return completion

    @property
    def stats(self):
        return self.tracker.stats


class TestTracker(CustomTestCase):
    def test_clean_round_trip_matches(self):
        rig = _Rig()
        host, host_slot = rig.backup(node=1, dev_pages=[3, 5], dev_slot=2)
        completion = rig.load(
            node=1, host=host, new_pages=[9, 10], host_slot=host_slot, new_slot=6
        )
        self.assertTrue(completion.timing_enabled)
        self.assertEqual(rig.stats["backup_pages"], 2)
        self.assertEqual(rig.stats["load_pages_checked"], 2)
        self.assertEqual(rig.stats["load_slots_checked"], 1)
        self.assertEqual(rig.stats["load_pages_mismatch"], 0)
        self.assertEqual(rig.stats["load_slots_mismatch"], 0)

    def test_missing_index_k_restore_is_caught(self):
        # The #40915 class: the host side does not restore index-K, so the
        # loaded page keeps another request's index-K.
        rig = _Rig()
        host, _ = rig.backup(node=1, dev_pages=[3, 5])
        rig.load(node=1, host=host, new_pages=[9, 10], skip=("index_k",))
        self.assertEqual(rig.stats["load_pages_checked"], 2)
        self.assertEqual(rig.stats["load_pages_mismatch"], 2)
        self.assertEqual(dict(rig.tracker.mismatch_by_group), {"index_k": 2})

    def test_wrong_host_page_is_caught_in_every_group(self):
        rig = _Rig()
        host_a, _ = rig.backup(node=1, dev_pages=[3])
        host_b, _ = rig.backup(node=2, dev_pages=[4])
        # Load node 1's page from node 2's host page.
        P = rig.P
        hp_b = host_b.view(-1, P)[:, 0] // P
        hp_a = host_a.view(-1, P)[:, 0] // P
        for layer in range(rig.L):
            rig.kv[layer][rig.tokens([11])] = rig.host_kv[layer][host_b]
            rig.idx[layer][torch.tensor([11])] = rig.host_idx[layer][hp_b]
        op = SimpleNamespace(
            node_ids=[1],
            host_indices=host_a,
            device_indices=rig.tokens([11]),
            pool_transfers=[],
        )
        plan = rig.tracker.plan_load([op])
        rig.tracker.submit_load(plan, _completion(), None)
        rig.tracker.poll()
        self.assertNotEqual(hp_a.tolist(), hp_b.tolist())
        self.assertEqual(rig.stats["load_pages_mismatch"], 1)
        self.assertEqual(dict(rig.tracker.mismatch_by_group), {"kv": 1, "index_k": 1})

    def test_sampling_checks_only_sampled_nodes(self):
        rig = _Rig(sample=0.5)
        nodes = list(range(100, 140))
        sampled = [n for n in nodes if d.node_sampled(n, 0.5)]
        self.assertTrue(0 < len(sampled) < len(nodes))
        hosts = {n: rig.backup(node=n, dev_pages=[n % 8])[0] for n in nodes[:12]}
        for n, host in hosts.items():
            rig.load(node=n, host=host, new_pages=[8 + n % 8])
        expect = sum(1 for n in hosts if n in sampled)
        self.assertEqual(rig.stats["backup_nodes_sampled"], expect)
        self.assertEqual(rig.stats["load_pages_checked"], expect)
        self.assertEqual(rig.stats["load_pages_unsampled"], len(hosts) - expect)
        self.assertEqual(rig.stats["load_pages_mismatch"], 0)

    def test_reallocated_host_page_has_no_expected_digest(self):
        # A host page freed and handed out again (an L3 prefetch fills it with
        # other bytes) must not be compared against the old backup.
        rig = _Rig()
        host, _ = rig.backup(node=1, dev_pages=[3])
        rig.host_pool.next = int(host[0])
        again = rig.host_pool.alloc(rig.P)
        self.assertEqual(again.tolist(), host.tolist())
        for layer in range(rig.L):
            rig.host_kv[layer][again] = _rand((rig.P, rig.KV_ROW), 99)
        rig.load(node=7, host=again, new_pages=[12])
        self.assertEqual(rig.stats["load_pages_checked"], 0)
        self.assertEqual(rig.stats["load_pages_unsampled"], 1)
        self.assertEqual(rig.stats["load_pages_mismatch"], 0)

    def test_unsampled_backup_of_a_reused_page_forgets_the_old_digest(self):
        rig = _Rig(sample=0.5)
        sampled = next(n for n in range(1000) if d.node_sampled(n, 0.5))
        unsampled = next(n for n in range(1000) if not d.node_sampled(n, 0.5))
        host, _ = rig.backup(node=sampled, dev_pages=[3])
        rig.host_pool.next = int(host[0])
        host2, _ = rig.backup(node=unsampled, dev_pages=[4])
        self.assertEqual(host2.tolist(), host.tolist())
        rig.load(node=unsampled, host=host2, new_pages=[12])
        self.assertEqual(rig.stats["load_pages_checked"], 0)
        self.assertEqual(rig.stats["load_pages_mismatch"], 0)

    def test_noncontiguous_load_rows_are_unverifiable(self):
        rig = _Rig()
        host, _ = rig.backup(node=1, dev_pages=[3])
        tokens = torch.tensor([36, 37, 39, 38])
        rig.load(node=1, host=host, new_pages=[9], new_tokens=tokens)
        self.assertEqual(rig.stats["load_pages_load_unverifiable"], 1)
        self.assertEqual(rig.stats["load_pages_checked"], 0)
        self.assertEqual(rig.stats["load_pages_mismatch"], 0)

    def test_mamba_restore_slot_is_checked_and_cow_slot_is_not(self):
        rig = _Rig()
        host, host_slot = rig.backup(node=1, dev_pages=[3], dev_slot=2)
        # The request's copy-on-write slot is advanced by the forward right
        # away; only the node's restored slot is digested.
        rig.load(
            node=1,
            host=host,
            new_pages=[9],
            host_slot=host_slot,
            new_slot=5,
            cow_slot=6,
        )
        self.assertEqual(rig.stats["load_slots_checked"], 1)
        self.assertEqual(rig.stats["load_slots_cow_only"], 1)
        self.assertEqual(rig.stats["load_slots_mismatch"], 0)
        host, host_slot = rig.backup(node=2, dev_pages=[4], dev_slot=3)
        rig.load(
            node=2,
            host=host,
            new_pages=[10],
            host_slot=host_slot,
            new_slot=7,
            skip=("mamba",),
        )
        self.assertEqual(rig.stats["load_slots_mismatch"], 1)
        self.assertEqual(
            dict(rig.tracker.mismatch_by_group), {"mamba:conv": 1, "mamba:temporal": 1}
        )

    def test_injected_flip_is_always_detected(self):
        spec = d.parse_inject("index_k:flip:1")
        rig = _Rig(inject=spec)
        for n in range(5):
            host, _ = rig.backup(node=n, dev_pages=[n, n + 5])
            rig.load(node=n, host=host, new_pages=[10 + n % 3, 13 + n % 3])
        self.assertEqual(rig.stats["injected_detected"], 10)
        self.assertEqual(rig.stats["injected_undetected"], 0)
        self.assertEqual(rig.stats["load_pages_mismatch"], 0)
        self.assertEqual(dict(rig.tracker.injected_by_group), {"index_k": 10})

    def test_injected_zero_and_partial_rate(self):
        rig = _Rig(inject=d.parse_inject("kv:zero:0.5"))
        for n in range(20):
            host, _ = rig.backup(node=n, dev_pages=[n % 8])
            rig.load(node=n, host=host, new_pages=[8 + n % 8])
        injected = rig.tracker.injected_by_group["kv"]
        self.assertTrue(0 < injected < 20)
        self.assertEqual(rig.stats["injected_detected"], injected)
        self.assertEqual(rig.stats["load_pages_checked"], 20)
        self.assertEqual(rig.stats["load_pages_mismatch"], 0)

    def test_injected_state_damage(self):
        rig = _Rig(inject=d.parse_inject("mamba:flip:1"))
        host, host_slot = rig.backup(node=1, dev_pages=[3], dev_slot=2)
        rig.load(node=1, host=host, new_pages=[9], host_slot=host_slot, new_slot=5)
        self.assertEqual(rig.stats["injected_detected"], 1)
        self.assertEqual(rig.stats["load_slots_mismatch"], 0)
        self.assertEqual(
            dict(rig.tracker.injected_by_group), {"mamba:conv": 1, "mamba:temporal": 1}
        )

    def test_mismatch_callback_and_summary(self):
        rig = _Rig()
        seen = []
        rig.tracker.on_mismatch.append(seen.append)
        host, _ = rig.backup(node=4, dev_pages=[3])
        rig.load(node=9, host=host, new_pages=[11], skip=("kv",))
        self.assertEqual(len(seen), 1)
        detail = seen[0]
        self.assertEqual(detail["groups"], ["kv"])
        self.assertEqual((detail["load_node"], detail["backup_node"]), (9, 4))
        self.assertEqual(detail["device"], 11)
        self.assertEqual(detail["host"], int(host[0]) // rig.P)
        self.assertIn("mismatch=1", rig.tracker.summary())

    def test_backup_digests_are_logged_for_rank_comparison(self):
        rig = _Rig()
        rig.tracker.config.log_backups = 2
        with self.assertLogs(d.logger, level="INFO") as logs:
            rig.backup(node=3, dev_pages=[1, 2, 5])
        lines = [m for m in logs.output if "L2DIGEST backup" in m]
        self.assertEqual(len(lines), 2)
        self.assertIn("node=3", lines[0])
        self.assertIn("'kv':", lines[0])

    def test_watch_host_pool_detach(self):
        rig = _Rig()
        self.assertIn("alloc", rig.host_pool.__dict__)
        rig.tracker.detach()
        self.assertNotIn("alloc", rig.host_pool.__dict__)


class TestControllerHooks(CustomTestCase):
    """Drive ``HiCacheController.start_writing`` / ``start_loading`` with fakes."""

    def _controller(self, tracker):
        from sglang.srt.managers import cache_controller as cc

        ctrl = object.__new__(cc.HiCacheController)
        submitted = []

        def submit(transfers, **kwargs):
            submitted.append(transfers)
            return _completion(timing=True)

        ctrl.write_queue, ctrl.load_queue = [], []
        ctrl.ack_write_queue, ctrl.ack_load_queue = [], []
        ctrl.write_fence_stream = ctrl.load_fence_stream = None
        ctrl.kv_storage = None
        ctrl.mem_pool_host = SimpleNamespace(size_per_token=8)
        ctrl.mem_pool_device = object()
        ctrl.transfer_layer_id_max = 2
        ctrl.layer_done_counter = SimpleNamespace(
            update_producer=lambda: 0,
            events=[
                SimpleNamespace(start_event=d._DoneEvent(), complete=lambda i: None)
            ],
        )
        ctrl._move_write_operation = lambda op: (
            op.host_indices,
            op.device_indices,
            None,
        )
        ctrl._move_op_indices = lambda op: (op.host_indices, op.device_indices, None)
        ctrl.l2_transfer_engine = SimpleNamespace(
            submit_device_to_host=submit,
            submit_host_to_device=submit,
            device_to_host_stream=None,
            host_to_device_stream=None,
        )
        ctrl._l2_digest_tracker = tracker
        return ctrl, cc

    def test_off_leaves_the_ack_event_alone(self):
        ctrl, cc = self._controller(tracker=None)
        op = cc.CacheOperation(torch.arange(4), torch.arange(4), node_id=1)
        ctrl.write_queue.append(op)
        ctrl.start_writing()
        ack = ctrl.ack_write_queue[0]
        self.assertIsInstance(ack.finish_event, d._DoneEvent)
        self.assertEqual(ack.node_ids, [1])

    def test_hooks_digest_backup_and_load(self):
        rig = _Rig()
        ctrl, cc = self._controller(tracker=rig.tracker)
        host = rig.host_pool.alloc(rig.P)
        ctrl.write_queue.append(cc.CacheOperation(host, rig.tokens([3]), node_id=1))
        for layer in range(rig.L):
            rig.host_kv[layer][host] = rig.kv[layer][rig.tokens([3])]
            rig.host_idx[layer][host[0] // rig.P] = rig.idx[layer][3]
        ctrl.start_writing()
        self.assertEqual(rig.stats["backup_pages"], 1)
        self.assertTrue(ctrl.ack_write_queue[0].timing_enabled)
        for layer in range(rig.L):
            rig.kv[layer][rig.tokens([9])] = rig.host_kv[layer][host]
            rig.idx[layer][9] = rig.host_idx[layer][host[0] // rig.P]
        ctrl.load_queue.append(cc.CacheOperation(host, rig.tokens([9]), node_id=1))
        self.assertEqual(ctrl.start_loading(), 0)
        rig.tracker.poll()
        self.assertEqual(rig.stats["load_pages_checked"], 1)
        self.assertEqual(rig.stats["load_pages_mismatch"], 0)
        self.assertEqual(len(ctrl.ack_load_queue), 1)

    def test_tracker_for_is_off_without_the_env(self):
        ctrl = SimpleNamespace()
        with patch.dict(os.environ, {d.ENV_SAMPLE: "0"}):
            self.assertIsNone(d.tracker_for(ctrl))
        self.assertIsNone(ctrl._l2_digest_tracker)
        self.assertIsNone(d.plan_backup(ctrl, []))

    def test_disabled_reasons(self):
        from sglang.srt.mem_cache.pool_host.base import HostKVCache

        def ctrl(**kwargs):
            base = dict(
                kv_storage=None,
                host_memory_mode="cache",
                is_kv_sharded=False,
                mem_pool_host=SimpleNamespace(entry_map={}),
                device=torch.device("cuda"),
            )
            base.update(kwargs)
            return SimpleNamespace(**base)

        self.assertIsNone(d._disabled_reason(ctrl()))
        self.assertIn("unified", d._disabled_reason(ctrl(kv_storage=object())))
        self.assertIn(
            "buffer", d._disabled_reason(ctrl(host_memory_mode="buffer_only"))
        )
        self.assertIn("CUDA", d._disabled_reason(ctrl(device=torch.device("cpu"))))
        # The real controller passes a string, not a torch.device.
        self.assertIsNone(d._disabled_reason(ctrl(device="cuda")))
        self.assertIsNone(d._disabled_reason(ctrl(device="cuda:3")))
        self.assertIn("CUDA", d._disabled_reason(ctrl(device="cpu")))
        dcp = SimpleNamespace(name="kv", host_pool=SimpleNamespace(dcp_size=2))
        self.assertIn(
            "decode context parallel",
            d._disabled_reason(
                ctrl(mem_pool_host=SimpleNamespace(entry_map={"kv": dcp}))
            ),
        )
        shared_type = type("SharedHostPool", (HostKVCache,), {})
        shared_type.__abstractmethods__ = frozenset()
        shared = object.__new__(shared_type)
        shared.shared_allocation_domain = object()
        entry = SimpleNamespace(name="kv", host_pool=shared)
        self.assertIn(
            "shared host layout",
            d._disabled_reason(
                ctrl(mem_pool_host=SimpleNamespace(entry_map={"kv": entry}))
            ),
        )


if __name__ == "__main__":
    unittest.main()
