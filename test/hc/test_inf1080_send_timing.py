"""GPU-free checks of the INF-1080 KV send timing (SGLANG_HC_KV_SEND_TIMING_DIR).

The recorder, the real ``MooncakeKVManager.transfer_worker`` and
``add_transfer_request``, and the ``send_timing`` lines of ``__init__`` are
taken from mooncake/conn.py with ``ast`` and run against a fake manager, fake
queues, fake GPU events and fake writes (no torch, numpy or mooncake needed).

    python3 test/hc/test_inf1080_send_timing.py
"""

import __future__
import ast
import collections
import atexit
import dataclasses
import enum
import json
import logging
import os
import pathlib
import tempfile
import threading
import time
import types
import unittest
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple, Union
from unittest import mock

PY = pathlib.Path(__file__).resolve().parents[2] / "python"
CONN = PY / "sglang/srt/disaggregation/mooncake/conn.py"
UTILS = PY / "sglang/srt/disaggregation/common/utils.py"

MODULE_NAMES = ("SEND_TIMING_DIR_ENV", "_TIMED_WRITES", "KVSendTimingRecorder", "_write_session")
METHODS = ("transfer_worker", "add_transfer_request")
BASE_WRITES = (
    "send_kvcache",
    "send_kvcache_dcp",
    "send_kvcache_slice",
    "_do_staging_transfer",
    "maybe_send_extra",
    "send_aux",
)
MS = 1_000_000
TOL = 15 * MS


def _compile(nodes, path):
    return compile(
        ast.Module(body=nodes, type_ignores=[]), str(path), "exec",
        flags=__future__.annotations.compiler_flag, dont_inherit=True,
    )


def _names(node):
    if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
        return {node.name}
    if isinstance(node, ast.Assign):
        return {t.id for t in node.targets if isinstance(t, ast.Name)}
    return set()


def _load():
    tree = ast.parse(CONN.read_text())
    module = [n for n in tree.body if _names(n) & set(MODULE_NAMES)]
    assert set().union(*map(_names, module)) == set(MODULE_NAMES)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MooncakeKVManager")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    assert sorted(m.name for m in methods) == sorted(METHODS)
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    # The three statements that build the recorder: `self.send_timing: ... = None`,
    # `send_timing_dir = os.environ.get(...)` and `if send_timing_dir: ...`.
    block = None
    for node in ast.walk(init):
        for field in ("body", "orelse"):
            stmts = getattr(node, field, None)
            if not isinstance(stmts, list):
                continue
            for i, s in enumerate(stmts):
                if (
                    isinstance(s, ast.AnnAssign)
                    and isinstance(s.target, ast.Attribute)
                    and s.target.attr == "send_timing"
                ):
                    block = stmts[i : i + 3]
    assert block is not None and isinstance(block[2], ast.If)
    init_fn = ast.FunctionDef(
        name="_init_send_timing",
        args=ast.arguments(posonlyargs=[], args=[ast.arg(arg="self")], kwonlyargs=[],
                           kw_defaults=[], defaults=[]),
        body=block, decorator_list=[], returns=None, type_params=[],
    )
    ast.fix_missing_locations(init_fn)
    utils = ast.parse(UTILS.read_text())
    chunk = [n for n in utils.body if isinstance(n, ast.ClassDef) and n.name == "TransferKVChunk"]
    return _compile(module, CONN), _compile(methods + [init_fn], CONN), _compile(chunk, UTILS)


MODULE_CODE, METHOD_CODE, CHUNK_CODE = _load()


# -- fakes ---------------------------------------------------------------------


class KVPoll(enum.IntEnum):
    Failed = 0
    Bootstrapping = 1
    WaitingForInput = 2
    Transferring = 3
    Success = 4


class DisaggregationMode(enum.Enum):
    PREFILL = "prefill"
    DECODE = "decode"


class TraceNullContext:
    pass


class FakeTensor:
    pass


@dataclasses.dataclass
class TransferInfo:
    room: int
    endpoint: str
    dst_port: int
    mooncake_session_id: str
    dst_kv_indices: list
    dst_aux_index: int
    required_dst_info_num: int
    is_dummy: bool = False
    decode_prefix_len: int = 0
    dst_device_kv_indices: Optional[list] = None


class FakeQueue:
    """A FastQueue whose get() on an empty queue returns the teardown
    sentinel None, so one transfer_worker call drains it, requeues included."""

    def __init__(self):
        self.items = collections.deque()

    def put(self, item):
        self.items.append(item)

    def get(self):
        return self.items.popleft() if self.items else None

    def qsize(self):
        return len(self.items)


class Event:
    """A GPU event whose synchronize() blocks for ``delay`` seconds."""

    def __init__(self, delay):
        self.delay = delay

    def synchronize(self):
        time.sleep(self.delay)


def namespace():
    ns = {
        "__name__": __name__,
        "atexit": atexit,
        "dataclasses": dataclasses,
        "defaultdict": defaultdict,
        "json": json,
        "logging": logging,
        "os": os,
        "threading": threading,
        "time": time,
        "Dict": Dict, "List": List, "Optional": Optional, "Set": Set,
        "Tuple": Tuple, "Union": Union,
        "logger": logging.getLogger("conn_under_test"),
        "torch": types.SimpleNamespace(Tensor=FakeTensor),
        "KVPoll": KVPoll,
        "DisaggregationMode": DisaggregationMode,
        "TraceNullContext": TraceNullContext,
        "TransferInfo": TransferInfo,
    }
    exec(CHUNK_CODE, ns)
    exec(MODULE_CODE, ns)
    exec(METHOD_CODE, ns)
    return ns


NS = namespace()
Recorder = NS["KVSendTimingRecorder"]
TransferKVChunk = NS["TransferKVChunk"]


class Manager:
    """Just enough of MooncakeKVManager for transfer_worker and
    add_transfer_request on a prefill rank. Writes sleep ``write_s`` and
    return 0; ``conclude_transfer`` blocks ``conclude_s`` after the last write."""

    transfer_worker = NS["transfer_worker"]
    add_transfer_request = NS["add_transfer_request"]
    _init_send_timing = NS["_init_send_timing"]

    def __init__(self, rank=0, write_s=0.0, conclude_s=0.0, staging=False, fail_write=False):
        self.attn_tp_rank = rank
        self.attn_dp_rank = 0
        self.attn_tp_size = 4
        self.bootstrap_port = 8998
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.enable_trace = False
        self.enable_staging = staging
        self.enable_deferred_decode_kv_release = False
        self.is_mla_backend = not staging
        self.is_hybrid_mla_backend = False
        self.kv_shard_state_peer_only = False
        self.kv_args = types.SimpleNamespace(kv_data_ptrs=[1])
        self.session_lock = threading.Lock()
        self.state_layout_rejections = {}
        self.failed_sessions = set()
        self.failed_session_probes = {}
        self.session_failures = defaultdict(int)
        self.request_status = {}
        self.transfer_infos = {}
        self.req_to_decode_prefix_len = {}
        self._staging_outstanding = defaultdict(int)
        self._staging_ctx = types.SimpleNamespace(prefetch_requested=set(), prefetched_rooms=set())
        self.decode_kv_args_table = {}
        self.transfer_queues = [FakeQueue() for _ in range(2)]
        self.write_s = write_s
        self.conclude_s = conclude_s
        self.fail_write = fail_write
        self.calls = []
        self.enqueued_notes = []
        self.finished_notes = []
        self.deferrals = 0
        self.send_timing = None

    # -- bookkeeping the worker calls
    def check_status(self, room):
        return self.request_status[room]

    def update_status(self, room, status):
        self.request_status[room] = status

    def conclude_transfer(self, bootstrap_room, status, targets, failure_reason):
        time.sleep(self.conclude_s)
        self.request_status[bootstrap_room] = status

    def conclude_failure(self, bootstrap_room, failure_reason):
        self.request_status[bootstrap_room] = KVPoll.Failed

    def record_failure(self, room, reason):
        pass

    def poison_deferred_ack_room(self, room):
        pass

    def _poison_unsettled_send(self, room):
        pass

    def validate_aux_buffers(self, ptrs, lens):
        pass

    def _get_dsa_cache_transfer_skip_flags(self, info):
        return False, False

    def _try_create_staging_strategy(self, buffer):
        return object()

    def send_record(self, room):
        return ("record", room)

    def note_send_enqueued(self, room):
        self.enqueued_notes.append(room)

    def note_send_finished(self, room, record):
        self.finished_notes.append((room, record))

    # -- writes
    def _write(self, name):
        self.calls.append(name)
        if self.fail_write:
            raise ValueError("write blew up")
        time.sleep(self.write_s)
        return 0

    def send_kvcache(self, session, *args, **kwargs):
        return self._write("send_kvcache")

    def send_kvcache_dcp(self, session, *args, **kwargs):
        return self._write("send_kvcache_dcp")

    def send_kvcache_slice(self, session, *args, **kwargs):
        return self._write("send_kvcache_slice")

    def maybe_send_extra(self, req, *args, **kwargs):
        return self._write("maybe_send_extra")

    def send_aux(self, req, *args, **kwargs):
        return self._write("send_aux")

    def _do_staging_transfer(self, strategy, kv_chunk, req, info, dst, executor, queue_):
        # The first attempt of each chunk is deferred like a watermark wait:
        # the real one calls requeued() and puts the chunk back.
        self.calls.append("_do_staging_transfer")
        if not getattr(kv_chunk, "_was_deferred", False):
            kv_chunk._was_deferred = True
            self.deferrals += 1
            time.sleep(0.02)
            if self.send_timing is not None:
                self.send_timing.requeued(kv_chunk)
            queue_.put(kv_chunk)
            return (-1, True)
        time.sleep(self.write_s)
        return (0, False)

    # -- setup helpers
    def open_room(self, room, session="10.0.0.2:17000"):
        self.request_status[room] = KVPoll.WaitingForInput
        self.transfer_infos[room] = {
            session: TransferInfo(
                room=room, endpoint="10.0.0.2", dst_port=17000,
                mooncake_session_id=session, dst_kv_indices=list(range(64)),
                dst_aux_index=0, required_dst_info_num=1,
            )
        }
        self.decode_kv_args_table[session] = types.SimpleNamespace(
            dst_aux_ptrs=[1], dst_aux_item_lens=[1], requires_dcp_relayout=False,
            dst_kv_ptrs=[1], dst_kv_layer_ids=None, dst_kv_item_len=1,
            dst_attn_tp_size=1, dst_tp_rank=0, staging_base_ptr=1 if self.enable_staging else 0,
            staging_total_size=0,
        )

    def add(self, room, n_chunks, wait_s=0.0):
        for i in range(n_chunks):
            self.add_transfer_request(
                room, list(range(i * 4, i * 4 + 4)), slice(i * 4, i * 4 + 4),
                is_last_chunk=i == n_chunks - 1,
                aux_index=0 if i == n_chunks - 1 else None,
                wait_event=Event(wait_s) if wait_s else None,
            )

    def queue_of(self, room):
        session = next(iter(self.transfer_infos[room]))
        return self.transfer_queues[int(session.rsplit(":", 1)[1]) % len(self.transfer_queues)]

    def drain(self, q):
        self.transfer_worker(q, executor=None, staging_buffer=object(), worker_index=1)


def read_lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        Recorder._instances.clear()

    def tearDown(self):
        for r in list(Recorder._instances.values()):
            r._closed.set()
            r._wake.set()
        Recorder._instances.clear()
        self.tmp.cleanup()

    def manager(self, rank=0, **kw):
        m = Manager(rank=rank, **kw)
        with mock.patch.dict(os.environ, {NS["SEND_TIMING_DIR_ENV"]: self.dir}):
            m._init_send_timing()
        return m

    def lines(self, m):
        m.send_timing.flush()
        return read_lines(m.send_timing.path)

    def chunks(self, m):
        return [x for x in self.lines(m) if x["type"] == "chunk"]


class EnqueueTest(Base):
    def test_add_transfer_request_records_t_enq_seq_and_last_chunk(self):
        m = self.manager()
        m.open_room(7)
        m.open_room(8)
        m.add(7, 3)
        m.add(8, 2)
        self.assertEqual(m.enqueued_notes, [7, 7, 7, 8, 8])
        q = m.queue_of(7)
        self.assertEqual(q.qsize(), 5)
        m.drain(q)
        rows = self.chunks(m)
        self.assertEqual(len(rows), 5)
        by_room = defaultdict(list)
        for r in rows:
            self.assertIsInstance(r["t_enq"], int)
            by_room[r["room"]].append(r)
        self.assertEqual([r["seq"] for r in by_room[7]], [0, 1, 2])
        self.assertEqual([r["seq"] for r in by_room[8]], [0, 1])
        self.assertEqual([r["is_last_chunk"] for r in by_room[7]], [False, False, True])
        self.assertEqual([r["is_last_chunk"] for r in by_room[8]], [False, True])
        self.assertEqual([r["qsize_at_enq"] for r in rows], [0, 1, 2, 3, 4])
        for r in rows:
            self.assertEqual(r["worker"], 1)
            self.assertLessEqual(r["t_enq"], r["t_deq"])
            self.assertLessEqual(r["t_deq"], r["t_ready"])
            self.assertLessEqual(r["t_ready"], r["t_end"])
        # A new request on the same room starts over at 0.
        m.open_room(7)
        m.add(7, 1)
        m.drain(q)
        self.assertEqual(self.chunks(m)[-1]["seq"], 0)

    def test_chunk_is_put_after_enqueued(self):
        m = self.manager()
        m.open_room(1)
        order = []
        q = m.queue_of(1)
        real_put = q.put
        q.put = lambda c: (order.append(("put", getattr(c, "hc_send_timing", None) is not None)), real_put(c))
        m.add(1, 1)
        self.assertEqual(order, [("put", True)])
        self.assertEqual(m.enqueued_notes, [1])


class TimingTest(Base):
    def test_ready_write_and_end_match_injected_delays(self):
        m = self.manager(write_s=0.04, conclude_s=0.03)
        m.open_room(1)
        m.add(1, 2, wait_s=0.05)
        m.drain(m.queue_of(1))
        rows = self.chunks(m)
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertAlmostEqual(r["t_ready"] - r["t_deq"], 50 * MS, delta=TOL)
            for w in r["writes"]:
                self.assertAlmostEqual(w["t_w1"] - w["t_w0"], 40 * MS, delta=TOL)
                self.assertEqual(w["ret"], 0)
                self.assertEqual(w["dst_session"], 0)
                self.assertEqual(w["dst_rank"], 0)
                self.assertIsNone(w["bytes"])
            self.assertLessEqual(r["t_ready"], r["writes"][0]["t_w0"])
            self.assertLessEqual(r["writes"][-1]["t_w1"], r["t_end"])
        self.assertEqual([w["kind"] for w in rows[0]["writes"]], ["kv"])
        self.assertEqual([w["kind"] for w in rows[1]["writes"]], ["kv", "aux"])
        # conclude_transfer blocks 30 ms after the last write of the last chunk.
        last = rows[1]
        self.assertAlmostEqual(last["t_end"] - last["writes"][-1]["t_w1"], 30 * MS, delta=TOL)
        self.assertLess(rows[0]["t_end"] - rows[0]["writes"][-1]["t_w1"], TOL)
        self.assertEqual(m.request_status[1], KVPoll.Success)

    def test_no_events_means_ready_at_dequeue(self):
        m = self.manager()
        m.open_room(1)
        m.add(1, 1)
        m.drain(m.queue_of(1))
        (r,) = self.chunks(m)
        self.assertEqual(r["t_ready"], r["t_deq"])


class SkipTest(Base):
    def run_skip(self, m):
        m.open_room(3)
        m.add(3, 2)
        q = m.queue_of(3)
        m.request_status[3] = KVPoll.Failed
        m.drain(q)
        return m

    def test_failed_room_chunk_has_skipped_and_t_end(self):
        m = self.run_skip(self.manager())
        rows = self.chunks(m)
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertTrue(r["skipped"])
            self.assertFalse(r["deferred"])
            self.assertEqual(r["writes"], [])
            self.assertLessEqual(r["t_deq"], r["t_end"])
        self.assertEqual(m.calls, [])
        self.assertNotIn(3, m._staging_outstanding)
        self.assertNotIn(3, m.send_timing._next_seq)

    def test_skip_bookkeeping_matches_timing_off(self):
        on = self.run_skip(self.manager())
        off = self.run_skip(Manager())
        self.assertEqual(dict(on._staging_outstanding), dict(off._staging_outstanding))
        self.assertEqual(on.finished_notes, off.finished_notes)
        self.assertEqual(on.calls, off.calls)


class DeferTest(Base):
    def test_deferred_attempt_ends_before_retry_dequeues(self):
        m = self.manager(staging=True, write_s=0.01)
        m.open_room(5)
        m.add(5, 1)
        m.drain(m.queue_of(5))
        self.assertEqual(m.deferrals, 1)
        rows = self.chunks(m)
        self.assertEqual(len(rows), 2)
        first, retry = rows
        self.assertTrue(first["deferred"])
        self.assertEqual((first["seq"], first["attempt"]), (0, 0))
        self.assertEqual((retry["seq"], retry["attempt"]), (0, 1))
        self.assertFalse(retry["deferred"])
        self.assertEqual(first["writes"], [])
        self.assertIsNotNone(first["t_end"])
        self.assertLessEqual(first["t_deq"], first["t_end"])
        self.assertLess(first["t_end"], retry["t_deq"])
        self.assertLessEqual(first["t_deq"], retry["t_enq"])
        self.assertEqual([w["kind"] for w in retry["writes"]], ["staging", "aux"])
        self.assertEqual(m.finished_notes, [(5, ("record", 5))])


class ExceptionTest(Base):
    def test_worker_death_leaves_a_line_with_t_end(self):
        m = self.manager(fail_write=True)
        m.open_room(9)
        m.add(9, 1)
        q = m.queue_of(9)
        with self.assertRaises(RuntimeError):
            m.transfer_worker(q, executor=None, staging_buffer=None, worker_index=0)
        m.send_timing.flush()
        (r,) = self.chunks(m)
        self.assertEqual(r["room"], 9)
        self.assertIsNotNone(r["t_end"])
        self.assertLessEqual(r["t_deq"], r["t_end"])
        self.assertEqual(r["writes"], [])
        self.assertEqual(m.request_status[9], KVPoll.Failed)


class RankTest(Base):
    def test_every_line_of_a_file_carries_its_rank(self):
        managers = [self.manager(rank=k) for k in range(4)]
        for k, m in enumerate(managers):
            m.open_room(100 + k)
            m.add(100 + k, 2)
            m.drain(m.queue_of(100 + k))
        for k, m in enumerate(managers):
            m.send_timing.flush()
            path = os.path.join(self.dir, f"send-timing-rank{k}.jsonl")
            self.assertEqual(m.send_timing.path, path)
            rows = read_lines(path)
            self.assertEqual(rows[0]["type"], "clock")
            self.assertEqual({r["rank"] for r in rows}, {k})
            self.assertEqual(len([r for r in rows if r["type"] == "chunk"]), 2)

    def test_same_rank_shares_one_recorder(self):
        a, b = self.manager(rank=2), self.manager(rank=2)
        self.assertIs(a.send_timing, b.send_timing)


class SwitchTest(Base):
    def test_env_on_wraps_base_writes_and_logs_missing_one(self):
        m = Manager()
        originals = {n: getattr(m, n) for n in BASE_WRITES}
        self.assertFalse(hasattr(m, "send_kvcache_page_row_slice"))
        with self.assertLogs("conn_under_test", level="INFO") as logs, \
                mock.patch.dict(os.environ, {NS["SEND_TIMING_DIR_ENV"]: self.dir}):
            m._init_send_timing()
        self.assertIsNotNone(m.send_timing)
        for n in BASE_WRITES:
            self.assertIn(n, vars(m), n)
            self.assertNotEqual(getattr(m, n), originals[n], n)
        self.assertFalse(hasattr(m, "send_kvcache_page_row_slice"))
        missing = [x for x in logs.output if "no method" in x]
        self.assertEqual(
            missing,
            ["INFO:conn_under_test:KV send timing: no method send_kvcache_page_row_slice, not timed"],
        )
        self.assertTrue(any("SGLANG_HC_KV_SEND_TIMING_DIR applied: KV send timing of rank 0 goes to" in x
                            for x in logs.output))
        # A second manager on the same rank reuses the recorder and does not log again.
        with self.assertLogs("conn_under_test", level="INFO") as logs2, \
                mock.patch.dict(os.environ, {NS["SEND_TIMING_DIR_ENV"]: self.dir}):
            Manager()._init_send_timing()
            logging.getLogger("conn_under_test").info("sentinel")
        self.assertEqual([x for x in logs2.output if "no method" in x], [])

    def test_env_off_creates_no_file_and_never_calls_the_recorder(self):
        env = {k: v for k, v in os.environ.items() if k != NS["SEND_TIMING_DIR_ENV"]}
        boom = mock.Mock(side_effect=AssertionError("recorder called"))
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(Recorder, "for_rank", boom), \
                mock.patch.object(Recorder, "__init__", boom):
            m = Manager(write_s=0.0)
            m._init_send_timing()
            self.assertIsNone(m.send_timing)
            for n in BASE_WRITES:
                self.assertNotIn(n, vars(m))
            m.open_room(1)
            m.add(1, 2)
            m.drain(m.queue_of(1))
        boom.assert_not_called()
        self.assertEqual(os.listdir(self.dir), [])
        self.assertEqual(m.request_status[1], KVPoll.Success)
        self.assertEqual(m.calls, ["send_kvcache", "send_kvcache", "send_aux"])


def write_rank_files(directory):
    """Four rank files from the real worker, for kvsend.py draft."""
    Recorder._instances.clear()
    for k in range(4):
        m = Manager(rank=k)
        with mock.patch.dict(os.environ, {NS["SEND_TIMING_DIR_ENV"]: directory}):
            m._init_send_timing()
        m.open_room(200)
        m.add(200, 2)
        m.drain(m.queue_of(200))
        m.send_timing.close()
    Recorder._instances.clear()


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 3 and sys.argv[1] == "--write-rank-files":
        write_rank_files(sys.argv[2])
    else:
        unittest.main()
