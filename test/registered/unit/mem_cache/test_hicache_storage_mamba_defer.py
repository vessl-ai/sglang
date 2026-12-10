"""SGLANG_HICACHE_STORAGE_MAMBA_DEFER_RATIO.

Every node written to storage (L3) carries its own Mamba snapshot, but a
restore reads only the deepest one at or below its KV hit, so on a
conversation that grows turn by turn all but the last are never read. With
the ratio set, a node's snapshot is not written with its KV pages but kept
pending. It is written when it has no pending descendant and either enough
newer snapshots have been backed up or its device copy is gone with no later
snapshot of the branch on the device; it is dropped when a descendant's
snapshot write has been acked (unless the node is a fork); and if a pending
snapshot is lost, the deepest pending ancestor it covered is written instead.

Three layers:
- the rule on a bare UnifiedRadixCache with a small tree and a recording
  controller,
- the same on a real UnifiedRadixCache with the Mamba component (real nodes,
  host locks, device and host eviction, and the real storage ack drain),
  writing into a real file store, with the real storage hit query showing
  what a restore gets at each step,
- the Mamba-only storage write through the real controller backup, and the
  deferral counters on the file IO line.
"""

import os
import random
import shutil
import sys
import tempfile
import unittest
from collections import defaultdict
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.hicache_storage import (
    FileIoStats,
    HiCacheFile,
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

RATIO = "SGLANG_HICACHE_STORAGE_MAMBA_DEFER_RATIO"
IO_LOG_ON = {"SGLANG_HICACHE_FILE_IO_LOG_INTERVAL": "60"}
MAMBA = ComponentType.MAMBA


def _row(**counts):
    return {**dict.fromkeys(FileIoStats.FIELDS, 0), **counts}


class _Node:
    def __init__(self, nid, parent, mamba=True):
        self.id = nid
        self.parent = parent
        self.children = {}
        self.evicted = False  # Full KV off the device
        slot = torch.tensor([nid]) if mamba else None
        self.component_data = {MAMBA: SimpleNamespace(host_value=slot, value=slot)}
        self.hash_value = [f"h{nid}-0", f"h{nid}-1"]
        if parent is not None:
            parent.children[nid] = self


class _Tree:
    """The part of the tree core the deferral uses."""

    enable_storage = True

    def __init__(self):
        self.root_node = _Node(0, None, mamba=False)
        self._node_arena = {0: self.root_node}

    def add(self, nid, parent_id, mamba=True):
        node = _Node(nid, self._node_arena[parent_id], mamba)
        self._node_arena[nid] = node
        return node

    def split(self, nid, new_id):
        """Split a node as the radix tree does: a new parent without a
        snapshot takes its place and the node keeps its id below it."""
        child = self._node_arena[nid]
        del child.parent.children[nid]
        new = _Node(new_id, child.parent, mamba=False)
        new.children[nid] = child
        child.parent = new
        self._node_arena[new_id] = new
        return new

    def lose_host_snapshot(self, nid):
        self._node_arena[nid].component_data[MAMBA].host_value = None

    def _mamba_transfers(self, node):
        host = node.component_data[MAMBA].host_value
        if host is None:
            return None
        return [
            PoolTransfer(
                name=PoolName.MAMBA,
                host_indices=host,
                keys=[node.hash_value[-1]],
                hit_policy=PoolHitPolicy.TRAILING_PAGES,
            )
        ]

    def build_storage_backup_spec(self, node_id, pass_prefix_keys):
        node = self._node_arena[node_id]
        comp = {}
        transfers = self._mamba_transfers(node)
        if transfers:
            comp[MAMBA] = transfers
        return SimpleNamespace(
            host_value=torch.arange(2),
            token_ids=[1, 2],
            hash_value=node.hash_value,
            prefix_keys=None,
            comp_xfers=comp,
        )

    def build_hicache_transfers(self, component_type, node_id, phase):
        assert component_type == MAMBA
        return self._mamba_transfers(self._node_arena[node_id])


class _Controller:
    """Records storage writes: (KV page keys, [(pool name, keys)])."""

    # Deferral needs the file backend; the writes never reach it here.
    storage_backend = HiCacheFile.__new__(HiCacheFile)

    def __init__(self):
        self.writes = []

    def write_storage(
        self, host_indices, token_ids, hash_value, prefix_keys, extra_pools=None
    ):
        self.writes.append(
            (
                list(hash_value),
                [(str(x.name.value), list(x.keys)) for x in extra_pools or []],
            )
        )
        return len(self.writes) - 1  # ids start at 0, like StorageOperation


def _cache(tree, host_slots=8):
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache.tree_core = tree
    cache.cache_controller = _Controller()
    cache.hicache_storage_pass_prefix_keys = False
    cache.sidecar_pool_specs = []
    cache.ongoing_backup = {}
    cache.components = {
        MAMBA: SimpleNamespace(_mamba_pool_host=SimpleNamespace(size=host_slots))
    }
    cache.inc_host_lock_ref = lambda node_id: SimpleNamespace(
        to_dec_params=lambda: ("lock", node_id)
    )
    return cache


def _snapshots_written(cache):
    """Node of every Mamba-only storage write issued, in order."""
    return [
        int(pools[0][1][0].split("-")[0][1:])
        for hashes, pools in cache.cache_controller.writes
        if not hashes
    ]


def _ack_all(cache):
    defer = cache._mamba_storage_defer()
    for op_id in list(defer["writing"]):
        cache._mamba_storage_write_acked(defer, op_id)


def _counts(cache, *names):
    defer = cache._mamba_storage_defer()
    return tuple(defer[name] for name in names)


class TestOff(unittest.TestCase):
    def test_snapshot_written_with_its_kv(self):
        with patch.dict(os.environ, {RATIO: "0"}):
            tree = _Tree()
            tree.add(1, 0)
            tree.add(2, 1)
            cache = _cache(tree)
            cache.write_backup_storage(1)
            cache.write_backup_storage(2)
            self.assertEqual(
                cache.cache_controller.writes,
                [
                    (["h1-0", "h1-1"], [("mamba", ["h1-1"])]),
                    (["h2-0", "h2-1"], [("mamba", ["h2-1"])]),
                ],
            )
            self.assertIsNone(cache._mamba_storage_defer())
            self.assertEqual(len(cache.ongoing_backup), 2)


class TestDeferral(unittest.TestCase):
    """after = 0.5 x 8 host slots = 4 newer snapshots, unless said otherwise."""

    def setUp(self):
        env = patch.dict(os.environ, {RATIO: "0.5"})
        env.start()
        self.addCleanup(env.stop)

    def _conversation(self, turns=3, others=()):
        tree = _Tree()
        for nid in range(1, turns + 1):
            tree.add(nid, nid - 1)
        for nid in others:
            tree.add(nid, 0)
        return tree, _cache(tree)

    def test_growing_conversation_writes_only_the_last_snapshot(self):
        tree, cache = self._conversation(others=(10, 11, 12, 13))
        for nid in (1, 2, 3, 10, 11, 12):
            cache.write_backup_storage(nid)
        # KV of every node went out at once, never with the snapshot; no
        # snapshot is written or dropped yet: 1 and 2 wait on 3.
        self.assertTrue(all(w[0] and not w[1] for w in cache.cache_controller.writes))
        defer = cache._mamba_storage_defer()
        self.assertEqual(list(defer["pending"]), [1, 2, 3, 10, 11, 12])
        self.assertEqual(list(defer["uncovered"]), [3, 10, 11, 12])
        # 13 is the 4th snapshot after 3: 3's is written. 1 and 2 are still
        # pending until that write is acked, then dropped.
        cache.write_backup_storage(13)
        self.assertEqual(_snapshots_written(cache), [3])
        self.assertEqual(_counts(cache, "superseded", "written", "w_aged"), (0, 0, 1))
        self.assertEqual(list(defer["pending"]), [1, 2, 10, 11, 12, 13])
        _ack_all(cache)
        self.assertEqual(_counts(cache, "superseded", "written", "lost"), (2, 1, 0))
        self.assertEqual(list(defer["pending"]), [10, 11, 12, 13])
        # The Mamba-only write holds the node's host lock like any backup.
        self.assertIn(("lock", 3), [v[1] for v in cache.ongoing_backup.values()])

    def test_child_lost_before_its_write_rescues_the_ancestor(self):
        """P pending, C backed up, C's snapshot gone before it is written:
        P's is written instead."""
        tree, cache = self._conversation(turns=3)
        for nid in (1, 2, 3):
            cache.write_backup_storage(nid)
        tree.lose_host_snapshot(3)
        cache._mamba_defer_tick(cache._mamba_storage_defer())
        self.assertEqual(_snapshots_written(cache), [2])
        self.assertEqual(_counts(cache, "lost", "w_rescued"), (1, 1))
        _ack_all(cache)  # 2 written: 1 dropped
        self.assertEqual(_counts(cache, "superseded", "written"), (1, 1))
        self.assertEqual(cache._mamba_storage_defer()["pending"], {})

    def test_rescue_skips_ancestors_that_are_gone_too(self):
        tree, cache = self._conversation(turns=3)
        for nid in (1, 2, 3):
            cache.write_backup_storage(nid)
        tree.lose_host_snapshot(3)
        tree.lose_host_snapshot(2)
        cache._mamba_defer_tick(cache._mamba_storage_defer())
        self.assertEqual(_snapshots_written(cache), [1])
        self.assertEqual(_counts(cache, "lost", "w_rescued"), (2, 1))

    def test_evicted_while_pending_is_lost_not_written(self):
        tree, cache = self._conversation(turns=0, others=(1, 2))
        cache.write_backup_storage(1)
        cache.write_backup_storage(2)
        tree.lose_host_snapshot(1)  # host snapshot evicted
        del tree._node_arena[2]  # whole node evicted from host
        cache._mamba_defer_tick(cache._mamba_storage_defer())
        self.assertEqual(_snapshots_written(cache), [])
        self.assertEqual(_counts(cache, "written", "lost"), (0, 2))
        self.assertEqual(cache._mamba_storage_defer()["pending"], {})

    def test_exposed_entry_waits_for_a_later_snapshot_on_the_device(self):
        """--mamba-max-states-per-path frees the device snapshots above a
        newly inserted tail, possibly before the snapshot after them is
        backed up. The earlier snapshot must not be written in between."""
        tree, cache = self._conversation(turns=1)
        cache.write_backup_storage(1)
        defer = cache._mamba_storage_defer()
        tree.add(2, 1)  # next turn inserted: on the device, not backed up
        tree._node_arena[1].component_data[MAMBA].value = None
        cache._mamba_defer_tick(defer)
        self.assertEqual(_snapshots_written(cache), [])
        cache.write_backup_storage(2)  # its host backup acked
        self.assertEqual(list(defer["uncovered"]), [2])
        self.assertEqual(_snapshots_written(cache), [])

    def test_exposed_entry_is_written_when_the_later_snapshot_never_comes(self):
        tree, cache = self._conversation(turns=1)
        cache.write_backup_storage(1)
        defer = cache._mamba_storage_defer()
        tree.add(2, 1)
        tree.add(3, 2, mamba=False)  # a node without a snapshot in between
        tree.add(4, 3)
        tree._node_arena[1].component_data[MAMBA].value = None
        tree._node_arena[2].component_data[MAMBA].value = None
        cache._mamba_defer_tick(defer)
        self.assertEqual(_snapshots_written(cache), [])  # 4 is on the device
        # 4 leaves the device without a host backup (the backup failed).
        tree._node_arena[4].component_data[MAMBA].value = None
        cache._mamba_defer_tick(defer)
        self.assertEqual(_snapshots_written(cache), [1])
        self.assertEqual(_counts(cache, "w_exposed"), (1,))

    def test_exposed_entry_does_not_wait_past_a_fork(self):
        tree, cache = self._conversation(turns=1)
        cache.write_backup_storage(1)
        tree.add(2, 1)
        tree.add(3, 1)  # two branches, both on the device
        tree._node_arena[1].component_data[MAMBA].value = None
        cache._mamba_defer_tick(cache._mamba_storage_defer())
        self.assertEqual(_snapshots_written(cache), [1])

    def test_waiting_entry_is_still_written_when_aged(self):
        tree, cache = self._conversation(turns=1, others=(10, 11, 12, 13))
        cache.write_backup_storage(1)
        tree.add(2, 1)  # stays on the device, never backed up
        tree._node_arena[1].component_data[MAMBA].value = None
        for nid in (10, 11, 12):
            cache.write_backup_storage(nid)
        self.assertEqual(_snapshots_written(cache), [])
        cache.write_backup_storage(13)
        self.assertEqual(_snapshots_written(cache), [1])
        self.assertEqual(_counts(cache, "w_aged", "w_exposed"), (1, 0))

    def test_node_leaving_the_device_is_written_at_once(self):
        """A host snapshot can be evicted once its device copy is gone, so
        that is when a pending snapshot with nothing after it goes out."""
        for how in ("kv", "mamba"):
            with self.subTest(how=how):
                tree, cache = self._conversation(turns=2)
                cache.write_backup_storage(1)
                cache.write_backup_storage(2)
                defer = cache._mamba_storage_defer()
                cache._mamba_defer_tick(defer)
                self.assertEqual(_snapshots_written(cache), [])
                node = tree._node_arena[2]
                if how == "kv":
                    node.evicted = True
                else:
                    node.component_data[MAMBA].value = None
                cache._mamba_defer_tick(defer)
                self.assertEqual(_snapshots_written(cache), [2])
                self.assertEqual(_counts(cache, "w_exposed", "w_aged"), (1, 0))

    def test_entry_with_a_pending_descendant_is_neither_written_nor_dropped(self):
        tree, cache = self._conversation(turns=2, others=range(10, 20))
        cache.write_backup_storage(1)
        cache.write_backup_storage(2)
        tree._node_arena[1].evicted = True  # exposed and, below, aged
        for nid in (10, 11, 12):
            cache.write_backup_storage(nid)
        defer = cache._mamba_storage_defer()
        self.assertIn(1, defer["pending"])
        self.assertEqual(_snapshots_written(cache), [])
        cache.write_backup_storage(13)  # 2 is aged now
        self.assertEqual(_snapshots_written(cache), [2])
        self.assertIn(1, defer["pending"])
        _ack_all(cache)
        self.assertNotIn(1, defer["pending"])
        self.assertEqual(_counts(cache, "superseded"), (1,))

    def test_fork_keeps_its_snapshot(self):
        tree = _Tree()
        tree.add(1, 0)
        tree.add(2, 1)
        tree.add(3, 1)  # 1 is a fork before its children are backed up
        cache = _cache(tree)
        for nid in (1, 2, 3):
            cache.write_backup_storage(nid)
        defer = cache._mamba_storage_defer()
        self.assertEqual(list(defer["uncovered"]), [1, 2, 3])

    def test_fork_that_appears_before_the_ack_is_not_dropped(self):
        tree, cache = self._conversation(turns=2)
        cache.write_backup_storage(1)
        cache.write_backup_storage(2)
        defer = cache._mamba_storage_defer()
        self.assertEqual(defer["pending"][1]["below"], 2)
        tree._node_arena[2].evicted = True
        cache._mamba_defer_tick(defer)  # 2's write issued
        tree.add(9, 1)  # another branch from 1 before 2's ack
        _ack_all(cache)
        self.assertEqual(_counts(cache, "superseded", "written"), (0, 1))
        # 1 is on its own again and goes out by the usual rule.
        self.assertEqual(list(defer["uncovered"]), [1])
        tree._node_arena[1].component_data[MAMBA].value = None
        cache._mamba_defer_tick(defer)
        self.assertEqual(_snapshots_written(cache), [2, 1])

    def test_fork_that_appears_while_waiting_releases_the_entry(self):
        """1 waits on 2; then a second branch from 1 gets a snapshot. 1
        serves both branches now and is written by the usual rule, however
        long the first branch goes on."""
        tree, cache = self._conversation(turns=2)
        cache.write_backup_storage(1)
        cache.write_backup_storage(2)
        defer = cache._mamba_storage_defer()
        tree.add(9, 1)
        cache._mamba_defer_tick(defer)
        self.assertEqual(defer["pending"][1]["below"], 2)  # 9 not backed up yet
        cache.write_backup_storage(9)
        self.assertIsNone(defer["pending"][1]["below"])
        self.assertIsNone(defer["pending"][2]["above"])
        self.assertEqual(set(defer["uncovered"]), {1, 2, 9})
        self.assertEqual(_snapshots_written(cache), [])
        # The first branch goes on; 1 is written when its device copy goes.
        tree.add(3, 2)
        cache.write_backup_storage(3)
        tree._node_arena[1].component_data[MAMBA].value = None
        cache._mamba_defer_tick(defer)
        self.assertEqual(_snapshots_written(cache), [1])
        _ack_all(cache)
        tree._node_arena[3].evicted = True
        cache._mamba_defer_tick(defer)
        _ack_all(cache)  # 3 written: 2 dropped, nothing above the fork
        self.assertEqual(_snapshots_written(cache), [1, 3])
        self.assertEqual(_counts(cache, "written", "superseded", "lost"), (2, 1, 0))
        self._check_bookkeeping(defer, "fork")

    def test_released_entry_keeps_its_age(self):
        """1 has waited past its count when the fork appears: it is written
        as soon as it is released, not counted from then."""
        tree, cache = self._conversation(turns=2)
        tree.add(10, 0)  # another conversation, three turns
        tree.add(11, 10)
        tree.add(12, 11)
        for nid in (1, 10, 11, 2, 12):
            cache.write_backup_storage(nid)
        defer = cache._mamba_storage_defer()
        self.assertGreaterEqual(defer["seq"] - defer["pending"][1]["seq"], 4)
        self.assertEqual(_snapshots_written(cache), [])  # 1 waits on 2
        tree.add(9, 1)
        cache.write_backup_storage(9)
        self.assertEqual(_snapshots_written(cache), [1])
        self.assertEqual(_counts(cache, "w_aged", "w_exposed"), (1, 0))

    def test_split_below_a_waiting_entry_releases_it(self):
        """A request that leaves the conversation inside node 2 splits it:
        the fork is the new parent, between 1 and the snapshot it waits on."""
        tree, cache = self._conversation(turns=2)
        cache.write_backup_storage(1)
        cache.write_backup_storage(2)
        defer = cache._mamba_storage_defer()
        tree.split(2, 5)
        tree.add(6, 5)
        cache.write_backup_storage(5)  # no snapshot of its own
        self.assertEqual(defer["pending"][1]["below"], 2)
        cache.write_backup_storage(6)
        self.assertIsNone(defer["pending"][1]["below"])
        self.assertEqual(set(defer["uncovered"]), {1, 2, 6})

    def test_split_of_a_waiting_node_releases_only_what_is_above_it(self):
        tree, cache = self._conversation(turns=3)
        for nid in (1, 2, 3):
            cache.write_backup_storage(nid)
        defer = cache._mamba_storage_defer()
        tree.split(2, 5)  # the other branch leaves before 2's snapshot
        tree.add(6, 5)
        cache.write_backup_storage(6)
        self.assertIsNone(defer["pending"][1]["below"])
        self.assertEqual(defer["pending"][2]["below"], 3)
        self.assertEqual(set(defer["uncovered"]), {1, 3, 6})

    def test_entry_waiting_on_a_write_above_the_fork_keeps_waiting(self):
        tree, cache = self._conversation(turns=2)
        cache.write_backup_storage(1)
        cache.write_backup_storage(2)
        defer = cache._mamba_storage_defer()
        tree._node_arena[2].evicted = True
        cache._mamba_defer_tick(defer)  # 2's write issued
        tree.add(3, 2)
        tree.add(4, 2)  # 2 is a fork; 1 is still above it in one line
        cache.write_backup_storage(3)
        self.assertEqual(defer["pending"][1]["below"], 2)
        _ack_all(cache)
        self.assertEqual(_counts(cache, "written", "superseded"), (1, 1))

    def test_supersession_stops_at_a_fork(self):
        tree = _Tree()
        tree.add(1, 0)
        tree.add(2, 1)
        tree.add(3, 2)
        tree.add(9, 1)  # makes 1 a fork before 3 is backed up
        cache = _cache(tree)
        for nid in (1, 2, 3):
            cache.write_backup_storage(nid)
        defer = cache._mamba_storage_defer()
        tree._node_arena[3].evicted = True
        cache._mamba_defer_tick(defer)
        _ack_all(cache)
        self.assertEqual(list(defer["pending"]), [1])  # 2 dropped, 1 kept

    def test_nodes_without_a_snapshot_do_not_age_the_pending_ones(self):
        tree = _Tree()
        tree.add(1, 0)
        for nid in range(2, 12):
            tree.add(nid, 0, mamba=False)
        cache = _cache(tree)
        for nid in range(1, 12):
            cache.write_backup_storage(nid)
        self.assertEqual(_snapshots_written(cache), [])
        self.assertEqual(list(cache._mamba_storage_defer()["pending"]), [1])

    def test_same_tree_and_events_give_the_same_writes(self):
        """The decisions use the tree, the backup count and the ack order
        only, which is what keeps the TP ranks' Mamba files in step."""

        def run():
            tree, cache = self._conversation(others=range(10, 20))
            for nid in (1, 2, 3, 10, 11):
                cache.write_backup_storage(nid)
            tree._node_arena[10].evicted = True
            tree.lose_host_snapshot(3)
            for nid in range(12, 20):
                cache.write_backup_storage(nid)
                _ack_all(cache)
            return cache.cache_controller.writes, cache._mamba_storage_defer()

        (writes_a, defer_a), (writes_b, defer_b) = run(), run()
        self.assertEqual(writes_a, writes_b)
        self.assertEqual(defer_a, defer_b)

    def test_scheduler_pass_runs_the_check(self):
        """check_hicache_events, once per scheduler pass, writes what is due
        even when no backup arrives."""
        tree, cache = self._conversation(turns=1)
        cache.write_backup_storage(1)
        tree._node_arena[1].evicted = True
        cache.linker = cache.buffer_pipeline = None
        cache.enable_storage_metrics = False
        cache._drain_async_work = lambda: None
        cache._sync_hicache_ready_counts = lambda: (0, 0, None, [])
        cache.writing_check = cache.loading_check = lambda finish_count: None
        cache.check_hicache_events()
        self.assertEqual(_snapshots_written(cache), [1])
        self.assertEqual(_counts(cache, "w_exposed"), (1,))

    def test_backed_up_again_while_waiting_keeps_its_place(self):
        tree, cache = self._conversation(turns=2)
        cache.write_backup_storage(1)
        cache.write_backup_storage(2)
        defer = cache._mamba_storage_defer()
        before = {nid: dict(entry) for nid, entry in defer["pending"].items()}
        cache.write_backup_storage(1)
        self.assertEqual(defer["pending"], before)
        self.assertEqual(_counts(cache, "deferred", "seq"), (2, 2))

    def test_bookkeeping_holds_under_random_events(self):
        """Every deferred snapshot is accounted for, no entry waits on a
        snapshot that is neither pending nor being written, and the entries
        that wait on nothing stay within the configured count."""
        for seed in range(150):
            rng = random.Random(seed)
            tree = _Tree()
            cache = _cache(tree, host_slots=rng.choice((2, 8, 40)))
            defer, backed, next_id = None, {0}, 1
            for step in range(80):
                arena = tree._node_arena
                kind = rng.random()
                if kind < 0.35:  # a request inserts a node
                    parent = rng.choice(list(arena))
                    tree.add(next_id, parent, mamba=rng.random() < 0.9)
                    next_id += 1
                elif kind < 0.65:  # a host backup is acked (parents first)
                    ready = [
                        nid
                        for nid, node in arena.items()
                        if nid not in backed and node.parent.id in backed
                    ]
                    if ready:
                        nid = rng.choice(ready)
                        backed.add(nid)
                        cache.write_backup_storage(nid)
                elif kind < 0.75:  # device eviction of a snapshot or a node
                    node = arena[rng.choice(list(arena))]
                    node.component_data[MAMBA].value = None
                    node.evicted = rng.random() < 0.5
                elif kind < 0.85:  # host eviction of a snapshot or a leaf
                    node = arena[rng.choice(list(arena))]
                    if node.id and not node.children and rng.random() < 0.5:
                        del arena[node.id]
                        del node.parent.children[node.id]
                    else:
                        node.component_data[MAMBA].host_value = None
                elif kind < 0.95:  # the oldest storage write is acked
                    defer = cache._mamba_storage_defer()
                    if defer["writing"]:
                        cache._mamba_storage_write_acked(
                            defer, next(iter(defer["writing"]))
                        )
                defer = cache._mamba_storage_defer()
                cache._mamba_defer_tick(defer)
                self._check_bookkeeping(defer, (seed, step))

    def _check_bookkeeping(self, defer, where):
        pending, writing = defer["pending"], defer["writing"]
        self.assertEqual(
            defer["deferred"],
            len(pending)
            + len(writing)
            + defer["written"]
            + defer["superseded"]
            + defer["lost"],
            where,
        )
        self.assertEqual(
            defer["w_aged"] + defer["w_exposed"] + defer["w_rescued"],
            len(writing) + defer["written"],
            where,
        )
        self.assertEqual(
            set(defer["uncovered"]),
            {nid for nid, entry in pending.items() if entry["below"] is None},
            where,
        )
        # What waits on nothing is written within ``after`` newer snapshots.
        self.assertLessEqual(len(defer["uncovered"]), defer["after"], where)
        in_flight = {node_id for node_id, _ in writing.values()}
        for nid, entry in pending.items():
            below = entry["below"]
            if below is not None:
                self.assertTrue(below in pending or below in in_flight, (where, nid))
                if below in pending:
                    self.assertEqual(pending[below]["above"], nid, (where, nid))

    def test_reset_forgets_pending_and_in_flight_entries(self):
        tree, cache = self._conversation(turns=3)
        for nid in (1, 2, 3):
            cache.write_backup_storage(nid)
        defer = cache._mamba_storage_defer()
        tree._node_arena[3].evicted = True
        cache._mamba_defer_tick(defer)  # 3's write is in flight
        in_flight = list(defer["writing"])
        tree._node_arena = {0: tree.root_node}
        tree.root_node.children.clear()
        cache._mamba_defer_forget_all()  # what a cache reset does
        self.assertEqual(
            (defer["pending"], defer["uncovered"], defer["writing"]), ({}, {}, {})
        )
        # An ack that still arrives, and later passes, change nothing.
        cache._mamba_storage_write_acked(defer, in_flight[0])
        cache._mamba_defer_tick(defer)
        self.assertEqual(
            _counts(cache, "deferred", "written", "superseded", "lost"), (3, 0, 0, 3)
        )


class TestRatio(unittest.TestCase):
    def test_wait_from_the_host_pool_size_and_the_cap(self):
        log = "sglang.srt.mem_cache.unified_radix_cache"
        cases = (("0.1", 5700, 570, False), ("0.001", 100, 1, False))
        cases += (("0.5", 40, 20, False), ("0.9", 40, 20, True), ("3", 40, 20, True))
        for ratio, slots, after, clamped in cases:
            with self.subTest(ratio=ratio), patch.dict(os.environ, {RATIO: ratio}):
                cache = _cache(_Tree(), host_slots=slots)
                with self.assertLogs(log, "INFO") as logs:
                    self.assertEqual(cache._mamba_storage_defer()["after"], after)
                self.assertEqual(
                    any("WARNING" in line for line in logs.output), clamped
                )
                self.assertIn(f"after {after} newer ones", logs.output[-1])
                self.assertIn(f"of {slots} Mamba host slots", logs.output[-1])

    def test_off_for_other_storage_backends(self):
        log = "sglang.srt.mem_cache.unified_radix_cache"
        with patch.dict(os.environ, {RATIO: "0.1"}):
            tree = _Tree()
            tree.add(1, 0)
            cache = _cache(tree)
            cache.cache_controller.storage_backend = object()
            with self.assertLogs(log, "WARNING") as logs:
                cache.write_backup_storage(1)
            self.assertIsNone(cache._mamba_storage_defer())
        self.assertIn("object storage backend is not supported", logs.output[0])
        # Written with its KV, as without the env.
        self.assertEqual(
            cache.cache_controller.writes, [(["h1-0", "h1-1"], [("mamba", ["h1-1"])])]
        )


@unittest.skipUnless(sys.platform.startswith("linux"), "native page hash")
class TestOnTheRealTree(unittest.TestCase):
    """The rule on a real UnifiedRadixCache with the Mamba component (the P/D
    prefill cell of test_kpool_branch_safe) and a real file store.

    Real: nodes, parents, storage hashes, transfer specs, host locks, device
    and host eviction of a node, the storage ack drain, the file backend and
    the storage hit query. Stood in for: the GPU-to-host copy (each new node
    is given host values, as its backup ack would leave it) and the backup
    thread (the controller writes the files itself, then queues the ack).
    """

    def setUp(self):
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import test_kpool_branch_safe as kp

        self.kp = kp
        env = patch.dict(os.environ, {RATIO: "0.5"})
        env.start()
        self.addCleanup(env.stop)
        self.cell = kp._PrefillCell(branch_safe=False, storage_hashes=True)
        self.addCleanup(self.cell.close)
        self.store = kp._FileStore(self, group_pages=0)
        self.cache = self.cell.cache
        self.tree = self.cache.tree_core
        self.arena = self.tree._node_arena
        self.acks = Queue()
        test = self

        class Controller:
            """Writes what a storage operation carries, then queues its ack."""

            ack_backup_queue = self.acks
            prefetch_hit_queue = Queue()
            ack_prefetch_queue = Queue()
            host_mem_release_queue = Queue()
            extra_host_mem_release_queues = {}
            mem_pool_host = SimpleNamespace(clear=lambda: None)
            storage_backend = self.store.backend
            enable_storage = True
            next_id = 0

            def reset(self):
                test.acks.queue.clear()

            def write_storage(
                self, host_indices, token_ids, hash_value, prefix_keys, extra_pools=None
            ):
                for key in hash_value:
                    test.store.backend.set(key, torch.zeros(8, dtype=torch.int64))
                for transfer in extra_pools or []:
                    for key in transfer.keys:
                        test.store.backend.set(
                            f"{key}.{transfer.name.value}",
                            torch.zeros(8, dtype=torch.int64),
                        )
                op = SimpleNamespace(id=Controller.next_id, completed_tokens=0)
                Controller.next_id += 1
                test.acks.put(op)
                return op.id

        self.cache.cache_controller = Controller()
        mamba = self.cache.components[MAMBA]
        mamba._mamba_pool_host = SimpleNamespace(size=8)  # after = 4
        self.tokens = []

    # ---- steps ----

    def _drain_acks(self):
        """The real storage-queue drain: releases host locks, reports acks."""
        self.cache._drain_storage_control_queues_impl(
            n_storage_hit=0,
            n_ack_prefetch=0,
            n_backup=None,
            n_release=0,
            extra_release_counts=None,
            log_metrics=False,
        )

    def _insert(self, tokens):
        """Prefill a prompt; returns the ids of the nodes it created."""
        before = set(self.arena)
        self.cell.run(tokens + [7])
        return sorted(set(self.arena) - before)

    def _backed_up(self, node_ids):
        """Stand in for the host backup ack of new nodes (parents first):
        host values, then the storage backup. Returns the node holding the
        prompt's snapshot."""
        holder = None
        for nid in node_ids:
            data = self.arena[nid].component_data
            data[ComponentType.FULL].host_value = data[ComponentType.FULL].value.clone()
            if data[MAMBA].value is not None:
                data[MAMBA].host_value = torch.tensor([nid])
                holder = self.arena[nid]
            self.cache.write_backup_storage(nid)
        return holder

    def _turn(self, tokens):
        return self._backed_up(self._insert(tokens))

    def _prompt(self, seed, pages):
        g = torch.Generator().manual_seed(seed)
        return torch.randint(10, 5000, (pages * self.kp.PAGE,), generator=g).tolist()

    def _evict(self, node, layer):
        """Evict the node from the device (its values stay on the host), or,
        once it is a host leaf, from the host, with the tree's own eviction."""
        if layer == "device":
            result = self.tree.evict_device_leaf(node.id, is_write_back=False)
            # The freed slots are not handed back to the pools here.
            result.device_frees.clear()
            result.host_frees.clear()
        else:
            self.tree._evict_host_leaf(
                node, defaultdict(int), defaultdict(list), defaultdict(list)
            )

    def _evict_mamba(self, node, layer):
        """Free the node's Mamba device copy (as the path cap or device
        pressure does), or drive the Mamba host eviction for one slot."""
        from sglang.srt.mem_cache.unified_cache.components.tree_component import (
            EvictLayer,
        )

        mamba = self.tree.components_by_type[MAMBA]
        tracker, frees = defaultdict(int), defaultdict(list)
        if layer == "device":
            self.tree._evict_component_and_detach_lru(
                node, mamba, frees, frees, EvictLayer.DEVICE, tracker
            )
        else:
            mamba.drive_host_eviction(1, tracker, frees, frees)

    def _restorable(self, tokens):
        """Tokens of the prompt a restore from storage gets (real hit query:
        KV pages present and a snapshot at the end of the hit)."""
        return self.store.query(tokens)[1]

    def _host_locks(self, node):
        return [cd.host_lock_ref for cd in node.component_data]

    def _counts(self, *names):
        defer = self.cache._mamba_storage_defer()
        return tuple(defer[name] for name in names)

    def _conversation(self, turns):
        """Turns of one conversation; returns (prompt, snapshot node) each."""
        out = []
        prompt = self._prompt(1, 4)
        for i in range(turns):
            out.append((list(prompt), self._turn(prompt)))
            prompt = prompt + self._prompt(100 + i, 2)
        return out

    # ---- cases ----

    def test_deferred_write_then_restore(self):
        """The restore path after a deferred write."""
        (p1, n1), (p2, n2), (p3, n3) = self._conversation(3)
        self._drain_acks()
        defer = self.cache._mamba_storage_defer()
        self.assertEqual(list(defer["pending"]), [n1.id, n2.id, n3.id])
        self.assertEqual(list(defer["uncovered"]), [n3.id])
        # All KV pages are in storage and no snapshot: nothing to restore
        # yet (the conversation is still on the device and the host).
        self.assertEqual(self._restorable(p3), 0)
        # The tail leaves the device: its snapshot is written, under the
        # node's host lock until the ack.
        self._evict(n3, "device")
        self.assertTrue(n3.evicted)
        self.cache._mamba_defer_tick(defer)
        self.assertEqual(self._counts("w_exposed"), (1,))
        self.assertTrue(any(self._host_locks(n3)))
        self.assertIn(n1.id, defer["pending"])
        self._drain_acks()
        self.assertFalse(any(self._host_locks(n3)))
        self.assertEqual(self._counts("written", "superseded", "lost"), (1, 2, 0))
        self.assertEqual(defer["pending"], {})
        # The whole prompt restores, from the last snapshot alone.
        self.assertEqual(self._restorable(p3), len(p3))
        # The dropped snapshots are not there: a request that stops at an
        # earlier turn's end restores nothing from storage.
        self.assertEqual(self._restorable(p2), 0)

    def test_turns_inserted_before_the_previous_backup_ack(self):
        """The cell keeps one Mamba state per path, as a GLM-5.3-Flash prefill does.
        Turn 3 is inserted before turn 2's host backup is acked: the insert
        frees turn 1's device snapshot (turn 2's is locked by the request
        that extends it). Turn 1's snapshot waits for the later ones."""
        p1 = self._prompt(1, 4)
        p2 = p1 + self._prompt(100, 2)
        p3 = p2 + self._prompt(101, 2)
        n1 = self._turn(p1)
        defer = self.cache._mamba_storage_defer()
        new2 = self._insert(p2)
        self.assertIsNotNone(n1.component_data[MAMBA].value)
        new3 = self._insert(p3)
        self.assertIsNone(n1.component_data[MAMBA].value)
        self.assertIsNotNone(n1.component_data[MAMBA].host_value)
        self.assertFalse(n1.evicted)
        self.cache._mamba_defer_tick(defer)
        self.assertEqual(self._counts("w_exposed", "w_aged", "lost"), (0, 0, 0))
        self._backed_up(new2)
        n3 = self._backed_up(new3)
        self.assertEqual(list(defer["uncovered"]), [n3.id])
        self.assertEqual(defer["pending"][n1.id]["below"], new2[-1])
        self.assertEqual(defer["pending"][new2[-1]]["below"], n3.id)
        self._drain_acks()  # KV writes only
        self.assertEqual(self._counts("written", "superseded"), (0, 0))
        self.assertEqual(self._restorable(p3), 0)

    def test_child_lost_before_its_write(self):
        """Sequence 1: the child's node is evicted from the host
        before its snapshot is written; the parent's is written instead."""
        (p1, n1), (p2, n2), (p3, n3) = self._conversation(3)
        self._drain_acks()
        defer = self.cache._mamba_storage_defer()
        # Between two ticks the tail leaves the device and then the host.
        self._evict(n3, "device")
        self._evict(n3, "host")
        self.assertNotIn(n3.id, self.arena)
        self.cache._mamba_defer_tick(defer)
        self.assertEqual(self._counts("lost", "w_rescued"), (1, 1))
        self._drain_acks()
        self.assertEqual(self._counts("written", "superseded"), (1, 1))
        self.assertEqual(defer["pending"], {})
        # Storage restores up to the surviving ancestor's turn.
        self.assertEqual(self._restorable(p3), len(p2))
        self.assertEqual(self._restorable(p2), len(p2))

    def test_node_evicted_from_host_while_pending(self):
        """Sequence 2: a node is on its way out of the host. Its
        snapshot is written when it leaves the device, and from then until
        the ack the host lock keeps the node from being evicted."""
        ((p1, n1),) = self._conversation(1)
        self._drain_acks()
        defer = self.cache._mamba_storage_defer()
        self._evict(n1, "device")
        self.assertIn(n1, self.tree.evictable_host_leaves)
        self.cache._mamba_defer_tick(defer)
        # Locked: not a host leaf, so host eviction cannot pick it.
        self.assertNotIn(n1, self.tree.evictable_host_leaves)
        self._drain_acks()
        self.assertIn(n1, self.tree.evictable_host_leaves)
        self._evict(n1, "host")
        self.assertEqual(self._counts("written", "lost"), (1, 0))
        self.assertEqual(self._restorable(p1), len(p1))

    def test_fork_while_waiting_then_host_copy_leaves(self):
        """Turn 1 waits on turn 2 of the same conversation; then a second
        request branches from turn 1. Turn 1's snapshot must reach storage
        before its host copy can leave, so that a third request branching
        there restores up to turn 1, as it did before deferral. (Without
        the release at the fork, turn 1 stays bound to the first branch,
        its host copy leaves unwritten and it ends up lost.)"""
        p1 = self._prompt(1, 4)
        first, second = p1 + self._prompt(100, 2), p1 + self._prompt(200, 2)
        third = p1 + self._prompt(300, 2)
        n1 = self._turn(p1)
        c1 = self._turn(first)
        defer = self.cache._mamba_storage_defer()
        self.assertEqual(defer["pending"][n1.id]["below"], c1.id)
        self._turn(second)
        self.assertEqual(len(n1.children), 2)
        seen = {"released": defer["pending"][n1.id]["below"] is None}
        self._drain_acks()
        # Turn 1's device snapshot is freed: its host copy can be evicted.
        self._evict_mamba(n1, "device")
        self.cache._mamba_defer_tick(defer)
        seen["w_exposed"] = defer["w_exposed"]
        self._evict_mamba(n1, "host")  # locked by the write: stays
        seen["kept_while_writing"] = n1.component_data[MAMBA].host_value is not None
        self._drain_acks()
        self._evict_mamba(n1, "host")
        self.assertIsNone(n1.component_data[MAMBA].host_value)
        # The first branch ends: its snapshot is written.
        self._evict(c1, "device")
        self.cache._mamba_defer_tick(defer)
        self._drain_acks()
        self.cache._mamba_defer_tick(defer)
        seen.update(written=defer["written"], lost=defer["lost"])
        seen["third_restores"] = self._restorable(third)
        self.assertEqual(
            seen,
            {
                "released": True,
                "w_exposed": 1,
                "kept_while_writing": True,
                "written": 2,
                "lost": 0,
                "third_restores": len(p1),
            },
        )
        self.assertEqual(self._restorable(first), len(first))

    def test_split_while_waiting(self):
        """The second request leaves the conversation inside turn 2's node,
        which splits: the fork is the new parent below turn 1, and it has
        no snapshot (the branch point is off the Mamba checkpoint grid, the
        usual case with a large grid). Turn 1's snapshot serves both
        branches."""
        self.tree.components_by_type[MAMBA].mamba_checkpoint_grid = 4 * self.kp.PAGE
        p1 = self._prompt(1, 4)
        extra = self._prompt(100, 2)
        n1 = self._turn(p1)
        c1 = self._turn(p1 + extra)
        defer = self.cache._mamba_storage_defer()
        self.assertEqual(defer["pending"][n1.id]["below"], c1.id)
        shared = p1 + extra[: self.kp.PAGE]
        self._turn(shared + self._prompt(200, 2))
        (split_parent,) = n1.children.values()
        self.assertIs(c1.parent, split_parent)
        self.assertEqual(len(split_parent.children), 2)
        self.assertIsNone(split_parent.component_data[MAMBA].value)
        self.assertIsNone(defer["pending"][n1.id]["below"])
        self.assertIn(c1.id, defer["uncovered"])
        self._drain_acks()
        third = shared + self._prompt(300, 2)
        self.assertEqual(self._restorable(third), 0)
        self._evict_mamba(n1, "device")
        self.cache._mamba_defer_tick(defer)
        self._drain_acks()
        self.assertEqual(self._counts("w_exposed", "written", "lost"), (1, 1, 0))
        # The split parent has no snapshot: restore stops at turn 1's.
        self.assertEqual(self._restorable(third), len(p1))

    def test_split_on_the_checkpoint_grid(self):
        """When the branch point is on the grid, the request saves a
        snapshot on the split parent itself. That one is pending on its own
        and, once written, supersedes turn 1's for both branches."""
        p1 = self._prompt(1, 4)
        extra = self._prompt(100, 2)
        n1 = self._turn(p1)
        c1 = self._turn(p1 + extra)
        defer = self.cache._mamba_storage_defer()
        shared = p1 + extra[: self.kp.PAGE]
        other = shared + self._prompt(200, 2)
        fork = self._turn(other)  # saves the branch point's snapshot
        self.assertIs(c1.parent, fork)
        self.assertIs(fork.parent, n1)
        self.assertIn(fork.id, defer["uncovered"])
        self._turn(other)  # the rest of the prompt, below the fork
        self.assertEqual(len(fork.children), 2)
        self.assertIn(fork.id, defer["uncovered"])
        self._drain_acks()
        self._evict_mamba(fork, "device")
        self.cache._mamba_defer_tick(defer)
        self._drain_acks()
        self.assertEqual(
            self._counts("w_exposed", "written", "superseded", "lost"), (1, 1, 1, 0)
        )
        self.assertNotIn(n1.id, defer["pending"])
        third = shared + self._prompt(300, 2)
        self.assertEqual(self._restorable(third), len(shared))

    def test_cache_reset_forgets_what_was_pending(self):
        self._conversation(2)
        defer = self.cache._mamba_storage_defer()
        self.assertEqual(len(defer["pending"]), 2)
        self.cache.reset()
        self.assertEqual((defer["pending"], defer["uncovered"]), ({}, {}))
        self.assertEqual(self._counts("deferred", "lost"), (2, 2))
        self.cache._mamba_defer_tick(defer)
        self._drain_acks()
        self.assertEqual(self._counts("written", "w_aged", "w_exposed"), (0, 0, 0))

    def test_aged_write_and_other_conversations(self):
        conv = self._conversation(3)
        last_prompt, last = conv[-1]
        for seed in (11, 12, 13):
            self._turn(self._prompt(seed, 3))
        self._drain_acks()
        self.assertEqual(self._counts("w_aged", "written"), (0, 0))
        self._turn(self._prompt(14, 3))  # the 4th snapshot after the tail
        self.assertEqual(self._counts("w_aged"), (1,))
        self._drain_acks()
        self.assertEqual(self._counts("written", "superseded", "lost"), (1, 2, 0))
        self.assertEqual(self._restorable(last_prompt), len(last_prompt))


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


class _StatePool:
    """A Mamba-like host pool: one state per slot."""

    page_size = 1

    def __init__(self):
        self.buf = torch.arange(8 * 32, dtype=torch.uint8).reshape(8, 32)

    def get_data_page(self, index, flat=True):
        return self.buf[int(index)].clone()


class TestMambaOnlyStorageWrite(unittest.TestCase):
    """The deferred write is a StorageOperation with no KV pages; run it
    through the real controller backup and file backend, on TP rank 0 and on
    a rank that skips the shared MLA KV."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="hicache-defer-")
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_writes_just_the_snapshot_file(self):
        for tp_rank in (0, 2):
            with self.subTest(tp_rank=tp_rank):
                with patch.dict(os.environ, IO_LOG_ON):
                    backend = HiCacheFile(_config(tp_rank), file_path=self.dir)
                backend.register_mem_host_pool_v2(_StatePool(), PoolName.MAMBA)
                ctl = HybridCacheController.__new__(HybridCacheController)
                ctl.storage_backend = backend
                ctl.backup_skip = tp_rank != 0
                ctl.page_size = 64
                ctl.page_set_func = lambda *a, **k: self.fail("KV write")
                op = SimpleNamespace(
                    hash_value=[],
                    host_indices=torch.empty(0, dtype=torch.int64),
                    prefix_keys=None,
                    completed_tokens=0,
                    pool_transfers=[
                        PoolTransfer(
                            name=PoolName.MAMBA,
                            host_indices=torch.tensor([3]),
                            keys=["hx"],
                            hit_policy=PoolHitPolicy.TRAILING_PAGES,
                        )
                    ],
                    pool_storage_result=SimpleNamespace(
                        update_extra_pool_hit_pages=lambda hits: None
                    ),
                )
                ctl._page_backup(op)
                name = f"hx.mamba_m_{tp_rank}_4.bin"
                self.assertIn(name, os.listdir(self.dir))
                with open(os.path.join(self.dir, name), "rb") as f:
                    self.assertEqual(f.read(), bytes(range(96, 128)))
                self.assertEqual(
                    backend.io_stats.snapshot(),
                    {"mamba": _row(w_files=1, w_bytes=32)},
                )


class TestFileIoLineDeferralCounters(unittest.TestCase):
    """The deferral counters on the per-kind file IO line."""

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
        cache._mamba_defer_state = dict(
            deferred=5,
            superseded=3,
            written=1,
            lost=0,
            pending={7: {}, 8: {}, 9: {}},
            uncovered={9: None},
            writing={4: (6, None)},
            w_aged=1,
            w_exposed=1,
            w_rescued=0,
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
            "mamba_r_bytes=0 mamba_deferred=5 mamba_superseded=3 mamba_written=1 "
            "mamba_lost=0 mamba_pending=3 mamba_covered=2 mamba_writing=1 "
            "mamba_w_aged=1 mamba_w_exposed=1 mamba_w_rescued=0",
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
