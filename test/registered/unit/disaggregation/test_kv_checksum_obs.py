"""SGLANG_KV_CHECKSUM_OBS_DIR records, per checked request, the CPU time of
building the state indices and reaching the digest; its `paths` mode also
builds the DSA tail slot ids the other way and compares. Checked on CPU buffers."""

import json
import os
import tempfile
import unittest
from itertools import count
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from test_kv_checksum import _FakePrefillScheduler, _FakeScheduler, _make_req
from test_kv_checksum_h2d import _STATE_TYPES, _Cell, _ref_items_adler32

import sglang.srt.disaggregation.checksum as checksum
from sglang.srt.disaggregation.checksum import KvChecksumComputer, KvChecksumObs
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_CPU = torch.device("cpu")


class _CpuComputer(KvChecksumComputer):
    """compute() without its CUDA assertions, through the reference digest."""

    def _compute(self, kv_page_indices_gpu, state_indices_gpu=None):
        items = self._per_state_items(kv_page_indices_gpu, state_indices_gpu)
        return _ref_items_adler32(
            [i[1] for i in items], [i[2] for i in items], [i[3] for i in items]
        )


def _req(rid, room, row=1):
    return SimpleNamespace(
        rid=rid,
        bootstrap_room=room,
        kv=SimpleNamespace(req_pool_idx=row, cache_protected_len=0),
    )


def _read(directory, name):
    with open(os.path.join(directory, name)) as f:
        return [json.loads(line) for line in f]


class _ObsCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        patcher = patch.object(checksum, "adler32_strided_checksum", _ref_items_adler32)
        patcher.start()
        self.addCleanup(patcher.stop)

    def computer(
        self,
        cell,
        *,
        mode="time",
        async_tail=False,
        role="decode",
        rank=0,
        corrupt=None,
        clock=None,
    ):
        computer = cell.computer(async_tail=async_tail)
        computer.__class__ = _CpuComputer
        computer.obs = KvChecksumObs(
            self.dir.name, mode, role, rank, 4, _CPU, async_tail, corrupt
        )
        if clock is not None:
            computer.obs.clock = clock
        return computer

    def check(self, computer, cell, req, seq_len, start_idx=0, kv_sum=None):
        """One request through the observed calls; returns its line."""
        kv_pages = torch.tensor([2, 0])
        states = computer.state_indices_for_request(
            cell.scheduler, req, seq_len, start_idx
        )
        digest = (
            computer.compute_with_kv_sum(kv_sum, states)
            if kv_sum
            else computer.compute(kv_pages, states)
        )
        row = computer.obs.snapshot(
            computer, cell.scheduler, req, seq_len, start_idx, kv_pages, states, kv_sum
        )
        computer.obs.write(row)
        return row, digest


class TestTimeMode(_ObsCase):
    def test_clock_readings_become_the_three_durations(self):
        cell = _Cell()
        computer = self.computer(cell, clock=iter([0, 5, 12]).__next__)  # t0, t1, t2
        row, digest = self.check(computer, cell, _req("a", 7), 257)
        self.assertEqual(
            (row["prep_ns"], row["digest_ns"], row["total_ns"], row["t0_mono_ns"]),
            (5, 7, 12, 0),
        )
        lines = _read(self.dir.name, "decode-tp0.jsonl")
        self.assertEqual([l["kind"] for l in lines], ["meta", "req"])
        self.assertEqual(lines[1]["rid"], "a")
        self.assertEqual(lines[1]["bootstrap_room"], 7)
        self.assertEqual(lines[1]["seq_len"], 257)
        self.assertEqual(lines[1]["tail_slots"], 1)
        self.assertEqual(lines[1]["tail_ring"], 4)
        self.assertEqual(lines[1]["kv_pages"], 2)
        self.assertEqual(
            lines[1]["state_bytes"], 32 + 2 * 48 + 2 * 8
        )  # mamba, two dsa pages, two tail buffers
        self.assertIsNone(lines[1]["verdict"])
        self.assertNotIn("paths", lines[1])

    def test_meta_line(self):
        computer = self.computer(_Cell(), async_tail=True, rank=2)
        meta = _read(self.dir.name, "decode-tp2.jsonl")[0]
        self.assertEqual(
            (meta["kind"], meta["role"], meta["tp_rank"], meta["tp_size"]),
            ("meta", "decode", 2, 4),
        )
        self.assertEqual((meta["mode"], meta["async_tail_h2d"]), ("time", True))
        self.assertEqual(meta["clock"], "CLOCK_MONOTONIC")
        self.assertIsInstance(meta["mono_ns"], int)
        self.assertIsNotNone(computer.obs)

    def test_path_and_pinned(self):
        cell = _Cell()
        for async_tail, pin, want in [
            (False, False, ("sync", None)),
            (False, True, ("sync", None)),
            (True, False, ("async", False)),
            (True, True, ("async", True)),
        ]:
            with self.subTest(async_tail=async_tail, pin=pin):
                computer = self.computer(cell, async_tail=async_tail)
                with (
                    patch.object(
                        checksum.device_utils,
                        "is_pin_memory_available",
                        return_value=pin,
                    ),
                    patch.object(
                        checksum,
                        "async_h2d",
                        lambda ids, *, dtype, device: torch.tensor(
                            ids, dtype=dtype, device=device
                        ),
                    ),
                ):
                    row, _ = self.check(computer, cell, _req("a", 7), 257)
                self.assertEqual((row["path"], row["pinned"]), want)

    def test_adds_no_device_synchronization(self):
        calls = []

        def counted(name):
            original = getattr(torch.Tensor, name)

            def wrapper(self, *args, **kwargs):
                calls.append(name)
                return original(self, *args, **kwargs)

            return wrapper

        def run(observe):
            calls.clear()
            cell = _Cell()
            computer = cell.computer()
            computer.__class__ = _CpuComputer
            if observe:
                computer.obs = KvChecksumObs(
                    self.dir.name, "time", "prefill", 0, 4, _CPU, False
                )
            for name in ("item", "cpu"):
                patcher = patch.object(torch.Tensor, name, counted(name))
                patcher.start()
                self.addCleanup(patcher.stop)
            with patch("torch.cuda.synchronize") as sync:
                states = computer.state_indices_for_request(
                    cell.scheduler, _req("a", 1), 257, 0
                )
                computer.compute(torch.tensor([2, 0]), states)
                if observe:
                    computer.obs.write(
                        computer.obs.snapshot(
                            computer,
                            cell.scheduler,
                            _req("a", 1),
                            257,
                            0,
                            torch.tensor([2, 0]),
                            states,
                        )
                    )
            patch.stopall()
            return list(calls), sync.call_count

        self.assertEqual(run(False), run(True))


class TestPathsMode(_ObsCase):
    # (name, seq_len, start_idx, ring extra slots, case)
    CASES = [
        ("empty", 256, 0, 0, "tail_empty"),
        ("partial", 257, 0, 0, "tail_partial"),
        ("last partial page", 515, 256, 0, "last_partial_page"),
        ("wrap", 19, 0, 2, "tail_wrap"),
    ]

    def test_cases_and_both_paths_agree(self):
        for async_tail in (False, True):
            for name, seq_len, start_idx, extra, case in self.CASES:
                with self.subTest(name, async_tail=async_tail):
                    cell = _Cell(extra)
                    computer = self.computer(cell, mode="paths", async_tail=async_tail)
                    row, digest = self.check(
                        computer, cell, _req(name, 1), seq_len, start_idx
                    )
                    paths = row["paths"]
                    self.assertEqual(row["case"], case)
                    self.assertFalse(row["slot_reused"])
                    self.assertTrue(paths["equal_indices"])
                    self.assertTrue(paths["equal_digest"])
                    self.assertEqual(paths["digest_main"], digest)
                    self.assertEqual(paths["dtype"], ["torch.int64", "torch.int64"])
                    kinds = {k["kind"]: k for k in paths["kinds"]}
                    self.assertEqual(
                        list(kinds), ["kv", "mamba", "dsa_page", "dsa_tail"]
                    )
                    self.assertEqual(kinds["dsa_tail"]["n"], row["tail_slots"] * 2)

    def test_both_paths_hash_the_same_indices(self):
        cell = _Cell(2)
        computer = self.computer(cell, mode="paths")
        kv = torch.tensor([2, 0])
        main = cell.states(19, 0, async_tail=False)
        other = cell.states(19, 0, async_tail=True)
        self.assertEqual(
            checksum._items_summary(computer._per_state_items(kv, main)),
            checksum._items_summary(computer._per_state_items(kv, other)),
        )

    def test_a_shorter_request_reusing_slots_is_flagged(self):
        cell = _Cell()
        computer = self.computer(cell, mode="paths")
        first, _ = self.check(computer, cell, _req("long", 1), 258)  # slots 0, 1
        same_again, _ = self.check(computer, cell, _req("long", 1), 258)
        reused, _ = self.check(computer, cell, _req("short", 2), 257)  # slot 0
        elsewhere, _ = self.check(computer, cell, _req("none", 3), 256, 0)
        self.assertEqual(
            [
                first["slot_reused"],
                same_again["slot_reused"],
                reused["slot_reused"],
                elsewhere["slot_reused"],
            ],
            [False, False, True, False],
        )

    def test_kv_sum_digest_is_compared_with_the_same_function(self):
        cell = _Cell()
        computer = self.computer(cell, mode="paths")
        row, _ = self.check(computer, cell, _req("a", 1), 257, kv_sum=(0x1234, 128))
        self.assertTrue(row["kv_sum"])
        self.assertTrue(row["paths"]["equal_digest"])


class TestDecodeVerdicts(_ObsCase):
    """Three ranks verify the same batch; rank 1 flips a tail byte of its second
    request that has tail slots, and the (stand-in) all_reduce tells every rank
    that request mismatched somewhere."""

    SEQ_LENS = [256, 257, 258]  # no tail slots, then two requests with some

    def run_rank(self, rank, corrupt):
        cell = _Cell()
        computer = self.computer(cell, mode="paths", rank=rank, corrupt=corrupt)
        clean = cell.computer()
        clean.__class__ = _CpuComputer
        reqs = []
        for i, seq_len in enumerate(self.SEQ_LENS):
            expected = clean.compute(
                torch.tensor([2, 0]),
                clean.state_indices_for_request(cell.scheduler, _req("x", 0), seq_len),
            )
            req = _make_req(expected, seq_len, rid=f"r{i}")
            req.bootstrap_room = 100 + i
            req.kv.req_pool_idx = 1
            reqs.append(req)
        sched = _FakeScheduler(computer, cell.scheduler.req_to_token_pool.req_to_token)
        sched.token_to_kv_pool_allocator = cell.scheduler.token_to_kv_pool_allocator
        sched.req_to_token_pool = cell.scheduler.req_to_token_pool
        with (
            envs.SGLANG_IS_IN_CI.override(False),
            patch("sglang.srt.disaggregation.decode.prepare_abort"),
            patch(
                "sglang.srt.disaggregation.decode.all_reduce_flags",
                lambda flags, group, op: [0, 0, 1],
            ),
            patch(
                "sglang.srt.disaggregation.checksum.page_indices_for_request",
                create=True,
            ),
            patch(
                "sglang.srt.disaggregation.decode.page_indices_for_request",
                lambda sched, req, seq_len, start_idx=0: torch.tensor([2, 0]),
            ),
        ):
            sched._verify_kv_checksums(Mock(reqs=reqs))
        return [
            l
            for l in _read(self.dir.name, f"decode-tp{rank}.jsonl")
            if l["kind"] == "req"
        ]

    def test_only_the_corrupted_rank_sees_a_local_mismatch(self):
        by_rank = [self.run_rank(r, (1, 2)) for r in range(3)]
        for rank, lines in enumerate(by_rank):
            with self.subTest(rank=rank):
                self.assertEqual([l["rid"] for l in lines], ["r0", "r1", "r2"])
                if rank == 1:
                    want = ["matched", "matched", "mismatch_local"]
                else:
                    want = ["matched", "matched", "dropped"]
                self.assertEqual([l["verdict"] for l in lines], want)
                self.assertEqual(
                    [("injected" in l) for l in lines],
                    [False, False, rank == 1],
                )
        injected = by_rank[1][2]["injected"]
        self.assertEqual(injected["kind"], "dsa_tail")
        self.assertEqual((injected["slot"], injected["byte_offset"]), (4, 32))

    def test_without_the_variable_nothing_is_flipped(self):
        for line in self.run_rank(1, None):
            self.assertNotIn("injected", line)


class TestPrefill(_ObsCase):
    def test_last_chunk_writes_a_line_without_a_verdict(self):
        cell = _Cell()
        computer = self.computer(cell, role="prefill")
        sched = _FakePrefillScheduler(computer)
        sched.token_to_kv_pool_allocator = cell.scheduler.token_to_kv_pool_allocator
        sched.req_to_token_pool = cell.scheduler.req_to_token_pool
        req = _make_req(0, 257)
        req.kv.req_pool_idx = 1
        req.bootstrap_room = 9
        with (
            patch.object(type(sched), "_send_kv_chunk", lambda *args, **kwargs: None),
            patch(
                "sglang.srt.disaggregation.prefill.page_indices_for_request",
                lambda *a, **k: torch.tensor([2, 0]),
            ),
        ):
            sched.send_kv_chunk(req, last_chunk=True)
        lines = _read(self.dir.name, "prefill-tp0.jsonl")
        self.assertEqual([l["kind"] for l in lines], ["meta", "req"])
        self.assertIsNone(lines[1]["verdict"])
        self.assertEqual(lines[1]["bootstrap_room"], 9)
        sched.disagg_metadata_buffers.set_kv_checksum.assert_called_once()


class TestSwitches(_ObsCase):
    def _computer(self, per_state=True):
        with envs.SGLANG_KV_CHECKSUM_PER_STATE_INDICES.override(per_state):
            return _Cell().computer(per_state=per_state)

    def test_off_writes_nothing(self):
        with envs.SGLANG_KV_CHECKSUM_OBS_DIR.override(""):
            self.assertIsNone(KvChecksumObs.from_env(self._computer(), "decode", 0, 4))
        self.assertEqual(os.listdir(self.dir.name), [])

    def test_needs_per_state_indices(self):
        with (
            envs.SGLANG_KV_CHECKSUM_OBS_DIR.override(self.dir.name),
            self.assertLogs(checksum.logger, "INFO") as logs,
        ):
            obs = KvChecksumObs.from_env(self._computer(False), "decode", 0, 4)
        self.assertIsNone(obs)
        self.assertEqual(
            [r.getMessage() for r in logs.records],
            ["kv checksum obs: needs per-state indices"],
        )
        self.assertEqual(os.listdir(self.dir.name), [])

    def test_start_log_and_corrupt_outside_paths_mode(self):
        with (
            envs.SGLANG_KV_CHECKSUM_OBS_DIR.override(self.dir.name),
            envs.SGLANG_KV_CHECKSUM_OBS_CORRUPT.override("1:2"),
            self.assertLogs(checksum.logger, "INFO") as logs,
        ):
            obs = KvChecksumObs.from_env(self._computer(), "decode", 0, 4)
        self.assertIsNotNone(obs)
        messages = [r.getMessage() for r in logs.records]
        self.assertEqual(
            messages[-2:],
            [
                "kv checksum obs: corrupt ignored outside paths mode",
                f"kv checksum obs: dir={self.dir.name} mode=time pin_available=False",
            ],
        )

    def test_unwritable_directory_warns_once_and_serving_goes_on(self):
        blocker = os.path.join(self.dir.name, "file")
        open(blocker, "w").close()
        cell = _Cell()
        with self.assertLogs(checksum.logger, "WARNING") as logs:
            obs = KvChecksumObs(
                os.path.join(blocker, "sub"), "time", "decode", 0, 4, _CPU, False
            )
            computer = cell.computer()
            computer.__class__ = _CpuComputer
            computer.obs = obs
            for i in range(3):
                states = computer.state_indices_for_request(
                    cell.scheduler, _req("a", i), 257, 0
                )
                computer.compute(torch.tensor([2, 0]), states)
                obs.write(
                    obs.snapshot(
                        computer,
                        cell.scheduler,
                        _req("a", i),
                        257,
                        0,
                        torch.tensor([2, 0]),
                        states,
                    )
                )
        self.assertEqual(len(logs.records), 1)


if __name__ == "__main__":
    unittest.main()
