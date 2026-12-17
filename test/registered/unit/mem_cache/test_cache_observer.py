"""CacheObserver (SGLANG_CACHE_OBS): request lines, prompt-tail classes, the
same-path gap index, the prefetch record, writer selection, the
host-eviction histograms, the match, admit and release hook sites on a
real Req and ScheduleBatch, and the host-page hook sites on a real
UnifiedRadixCache, on CPU."""

import contextlib
import json
import os
import tempfile
import unittest
from array import array
from types import MethodType, SimpleNamespace
from unittest import mock

import torch
from test_hicache_backup_settlement import (
    _backup_to_host,
    _build_cache,
    _FakeEvent,
    _insert_span,
)

from sglang.srt.managers.cache_controller import HiCacheAck
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.mem_cache import cache_observer as co
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    EvictParams,
    InsertParams,
)
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PrefetchOperation,
)
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.unified_radix_cache import (
    UnifiedRadixCache,
    _OngoingPrefetch,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

IDS = {
    "<|system|>": 1,
    "<|user|>": 2,
    "<|assistant|>": 3,
    "<|observation|>": 4,
    "<tool_call>": 5,
}
BLOCK = co._PREFIX_BLOCK
PS = 4  # tokens per page in the prefetch tests


def tearDownModule():
    # The observer is process-wide: leave the env default for later modules.
    co._OBSERVER = None


class _Clock:
    """A monotonic fake time.time: it only moves when the test says so, so
    the number of time.time() calls a hook makes does not matter."""

    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


def _observer():
    obs = co.reset_cache_observer_for_test(True)
    obs._special = dict(IDS)
    obs._role = "prefill"
    obs.summary_s = 1e9
    return obs


def _req(rid, tokens, *, finished=True, room=7):
    return SimpleNamespace(
        rid=rid,
        bootstrap_room=room,
        origin_input_ids=array("q", tokens),
        output_ids=array("q"),
        finished=lambda: finished,
        finished_reason=SimpleNamespace(to_json=lambda: {"type": "length"}),
        prefix_len=0,
        cached_tokens_device=0,
        cached_tokens_host=0,
        cached_tokens_storage=0,
        mamba_branching_seqlen=None,
    )


def _match(full_kv=0, device=0, host=0):
    return SimpleNamespace(
        full_kv_hit_length=full_kv, device_prefix_len=device, host_hit_length=host
    )


def _emitted(logger_mock):
    return [
        json.loads(call.args[1])
        for call in logger_mock.info.call_args_list
        if call.args and call.args[0] == "CACHEOBS %s"
    ]


def _turn(obs, req, full_kv=0, device=0, host=0):
    obs.on_match(req, _match(full_kv, device, host))
    obs.on_admit(req)


# A system prompt of exactly two prefix blocks, and conversation turns on it.
SYSTEM = [1] + [9] * (2 * BLOCK - 1)
TURN_A = SYSTEM + [2] + [11] * 80 + [3]  # user message, generation prompt


class TestTail(unittest.TestCase):
    def test_after_tool_call(self):
        obs = _observer()
        # system, user, assistant(tool call), observation, generation prompt
        toks = [1, 9, 2, 9, 9, 3, 9, 5, 9, 4, 9, 9, 3]
        self.assertEqual(
            obs.classify_tail(array("q", toks)),
            {"last": "observation", "prev_tool_call": True},
        )

    def test_after_final_answer(self):
        obs = _observer()
        toks = [1, 9, 2, 9, 3, 9, 9, 2, 9, 3]
        self.assertEqual(
            obs.classify_tail(array("q", toks)),
            {"last": "user", "prev_tool_call": False},
        )

    def test_first_turn_and_unknown_tokens(self):
        obs = _observer()
        self.assertEqual(
            obs.classify_tail(array("q", [1, 9, 2, 9, 3])),
            {"last": "user", "prev_tool_call": None},
        )
        obs._special = {}
        self.assertEqual(
            obs.classify_tail(array("q", [1, 2, 3])),
            {"last": None, "prev_tool_call": None},
        )


class TestRequestLines(unittest.TestCase):
    def test_split_state_miss_and_same_path_gap(self):
        obs = _observer()
        clock = _Clock(100.0)
        with (
            mock.patch.object(co, "logger") as log,
            mock.patch.object(co.time, "time", clock),
        ):
            a = _req("a", TURN_A)
            _turn(obs, a)
            clock.advance(1.0)
            obs.on_release(a)
            # The next turn: a's prompt, its tool-call answer, a tool result.
            b = _req("b", TURN_A + [9, 5, 9, 4, 9, 3])
            b.prefix_len = 256
            b.cached_tokens_device = 200
            b.cached_tokens_host = 56
            clock.advance(29.0)
            # Its L3 prefetch ends before the admission.
            obs.on_prefetch(
                "b",
                {"outcome": "success", "l3_kv_pages": 3, "l3_restorable_pages": 2},
            )
            # The match accepted 200 device + 56 host tokens with their state.
            _turn(obs, b, full_kv=512, device=200, host=56)
            obs.page_size = 256
            clock.advance(1.0)
            obs.on_release(b)
        lines = _emitted(log)
        self.assertEqual([r["rid"] for r in lines], ["a", "b"])
        rb = lines[1]
        self.assertEqual(rb["dev"], 200)
        self.assertEqual(rb["host"], 56)
        self.assertEqual(rb["recomp"], len(TURN_A) + 6 - 256)
        self.assertEqual(rb["validated"], 256)
        self.assertEqual(rb["state_miss"], 256)
        self.assertEqual(rb["loadback_miss"], 0)
        self.assertEqual(rb["l3_state_miss"], 256)
        self.assertEqual(rb["prev"]["rid"], "a")
        self.assertEqual(rb["prev"]["prefix"], len(TURN_A) // BLOCK * BLOCK)
        self.assertEqual(rb["prev"]["gap_s"], 29.0)
        self.assertEqual(rb["tail"], {"last": "observation", "prev_tool_call": True})
        self.assertEqual(rb["dp"], 0)
        self.assertFalse(rb["readmitted"])
        self.assertEqual(obs.counters["prev_found"], 1)

    def test_failed_load_back_is_not_a_state_miss(self):
        # KV for 192 tokens; the match accepted 64 device + 96 host tokens
        # with their state, but the host load-back did not run, so only the
        # device part is reused.
        obs = _observer()
        r = _req("lb", TURN_A)
        r.prefix_len = 64
        r.cached_tokens_device = 64
        with mock.patch.object(co, "logger") as log:
            _turn(obs, r, full_kv=192, device=64, host=96)
            obs.on_release(r)
        (line,) = _emitted(log)
        self.assertEqual(line["validated"], 160)
        self.assertEqual(line["state_miss"], 32)
        self.assertEqual(line["loadback_miss"], 96)
        self.assertEqual(line["recomp"], len(TURN_A) - 64)
        self.assertEqual(obs.counters["state_miss_tokens"], 32)
        self.assertEqual(obs.counters["loadback_miss_tokens"], 96)

    def test_readmitted_request_keeps_its_first_attempt(self):
        # Attempt 1 finds 3 L3 KV pages, 2 restorable, and the request is
        # admitted with them. It is retracted, and its retry's prefetch finds
        # nothing. The line pairs the first split with attempt 1.
        obs = _observer()
        obs.page_size = PS
        r = _req("again", TURN_A)
        r.prefix_len = r.cached_tokens_storage = 2 * PS
        obs.on_prefetch(
            "again",
            {"outcome": "success", "l3_kv_pages": 3, "l3_restorable_pages": 2},
        )
        _turn(obs, r)
        r.retracted_stain = True  # as Req.reset_for_retract sets it
        obs.on_prefetch(
            "again",
            {"outcome": "revoked", "l3_kv_pages": 0, "l3_restorable_pages": 0},
        )
        with mock.patch.object(co, "logger") as log:
            obs.on_release(r)
        (line,) = _emitted(log)
        self.assertTrue(line["readmitted"])
        self.assertEqual((line["l3"], line["recomp"]), (2 * PS, len(TURN_A) - 2 * PS))
        self.assertEqual(line["pf"]["outcome"], "success")
        self.assertEqual((line["l3_kv"], line["l3_rest"]), (3, 2))
        self.assertEqual(line["l3_state_miss"], PS)
        self.assertEqual(len(obs._pending_pf), 0)

    def test_unfinished_and_off_write_nothing(self):
        obs = _observer()
        with mock.patch.object(co, "logger") as log:
            obs.on_release(_req("x", [1], finished=False))
            off = co.reset_cache_observer_for_test(False)
            off.on_release(_req("y", [1]))
            off.on_host_kv_free([torch.arange(4)])
        self.assertEqual(_emitted(log), [])

    def test_decode_line(self):
        obs = _observer()
        obs._role = "decode"
        r = _req("d", [1, 2])
        r.output_ids = array("q", [9, 5, 9])
        with mock.patch.object(co, "logger") as log:
            obs.on_release(r)
        (line,) = _emitted(log)
        self.assertEqual(line["output"], 3)
        self.assertTrue(line["tool_call"])
        self.assertEqual(line["finish"], "length")


class TestSamePathKey(unittest.TestCase):
    """prev is the request whose prompt the new prompt continues, whatever
    the tree did with its nodes in between."""

    def _run(self, turns):
        """turns: (rid, tokens); each is admitted and released in order."""
        obs = _observer()
        clock = _Clock()
        lines = {}
        with (
            mock.patch.object(co, "logger") as log,
            mock.patch.object(co.time, "time", clock),
        ):
            for rid, tokens in turns:
                clock.advance(10.0)
                req = _req(rid, tokens)
                _turn(obs, req)
                clock.advance(1.0)
                obs.on_release(req)
        for line in _emitted(log):
            lines[line["rid"]] = line
        return lines

    def test_chain_turn_finds_its_parent_not_a_sibling(self):
        # c shares only the system prompt with a: it is a's sibling. b
        # continues a, but its copy of a's answer differs (thinking stripped),
        # which splits a's tree node; the key is a's prompt, so it still hits.
        sibling = SYSTEM + [2] + [12] * 80 + [3]
        child = TURN_A + [13] * 5 + [4] + [9] * 70 + [3]
        lines = self._run([("a", TURN_A), ("c", sibling), ("b", child)])
        self.assertIsNone(lines["a"]["prev"])
        self.assertIsNone(lines["c"]["prev"])
        self.assertEqual(lines["b"]["prev"]["rid"], "a")
        self.assertEqual(lines["b"]["prev"]["gap_s"], 21.0)

    def test_deepest_finished_prompt_wins(self):
        # s ended at the system prompt, a went further on the same path.
        lines = self._run([("s", SYSTEM), ("a", TURN_A), ("b", TURN_A + [9] * 10)])
        self.assertEqual(lines["a"]["prev"]["rid"], "s")
        self.assertEqual(lines["a"]["prev"]["prefix"], len(SYSTEM))
        self.assertEqual(lines["b"]["prev"]["rid"], "a")

    def test_one_token_change_is_another_path(self):
        other = list(TURN_A)
        other[5] = 10  # inside the first block
        lines = self._run([("a", TURN_A), ("x", other + [9] * 10)])
        self.assertIsNone(lines["x"]["prev"])

    def test_short_prompt_has_no_key(self):
        obs = _observer()
        self.assertEqual(obs.prefix_keys(array("q", [1] * (BLOCK - 1))), [])
        keys = obs.prefix_keys(array("q", TURN_A))
        self.assertEqual([k[0] for k in keys], [BLOCK * (i + 1) for i in range(3)])
        # Longer prompts grow the weights without changing the earlier keys.
        longer = obs.prefix_keys(array("q", TURN_A * 1000))
        self.assertEqual(longer[:3], keys)


def _hit_query_controller(*, entry_map=(PoolName.KV,), **fields):
    """A one-rank controller stand-in that reduces a hit query (as in
    test_buffer_mode_sidecar)."""
    controller = SimpleNamespace(
        prefetch_hits_sync_groups=[],
        mem_pool_host=SimpleNamespace(entry_map=dict.fromkeys(entry_map)),
        _host_pool_schemas=[],
        _all_reduce=lambda values, *_: None,
        **fields,
    )
    controller._host_pool_schema = MethodType(
        HybridCacheController._host_pool_schema, controller
    )
    controller._lease_agreed_prefix = MethodType(
        HybridCacheController._lease_agreed_prefix, controller
    )
    controller._storage_read_extra_info = HybridCacheController._storage_read_extra_info
    return controller


def _query(operation, controller):
    hash_value, hit_tokens = HybridCacheController._storage_hit_query(
        controller, operation
    )
    hit_tokens = HybridCacheController._sync_prefetch_hit_query(
        controller, operation, hit_tokens
    )
    operation.hash_value = hash_value[: hit_tokens // PS]
    operation.storage_hit_count = hit_tokens
    return operation


def _cache_stub(**fields):
    cache = SimpleNamespace(page_size=PS, **fields)
    cache._observe_prefetch = MethodType(UnifiedRadixCache._observe_prefetch, cache)
    cache._prefetch_observation = MethodType(
        UnifiedRadixCache._prefetch_observation, cache
    )
    return cache


class TestPrefetchRecord(unittest.TestCase):
    def _release_line(self, obs, rid):
        with mock.patch.object(co, "logger") as log:
            obs.on_release(_req(rid, [1, 2, 3]))
        (line,) = _emitted(log)
        return line

    def test_host_capacity_cut_is_not_a_state_miss(self):
        # Full-attention model: L3 holds 40 pages, the host pool takes 30.
        obs = _observer()
        obs.page_size = PS
        controller = _hit_query_controller(
            page_size=PS, storage_backend=SimpleNamespace(batch_exists=lambda *_: 40)
        )
        op = _query(
            PrefetchOperation(CacheRequestHandle("full", 0), list(range(40 * PS))),
            controller,
        )
        # The drain's partial allocation (allow_partial for full-only models).
        op.hash_value = op.hash_value[:30]
        op.storage_hit_count = 30 * PS
        op.host_indices = torch.arange(30 * PS)
        cache = _cache_stub()
        cache._observe_prefetch(
            op, "success", completed_tokens=30 * PS, loaded_tokens=30 * PS
        )
        pf = obs._pending_pf["full"]
        self.assertEqual((pf["hit"], pf["alloc"]), (40 * PS, 30 * PS))
        line = self._release_line(obs, "full")
        self.assertEqual((line["l3_kv"], line["l3_rest"]), (40, 40))
        self.assertEqual(line["l3_state_miss"], 0)

    def test_revoked_hybrid_miss_is_recorded(self):
        # L3 has 40 KV pages but no stored Mamba state: the agreed hit is 0,
        # the drain revokes the prefetch, and the record still says why.
        obs = _observer()
        obs.page_size = PS
        keys = [f"m{i}" for i in range(40)]
        mamba = PoolTransfer(
            name=PoolName.MAMBA, keys=keys, hit_policy=PoolHitPolicy.TRAILING_PAGES
        )
        backend = SimpleNamespace(
            batch_exists_v2=lambda *_: PoolTransferResult(
                kv_hit_pages=40, extra_pool_hit_pages={}, restorable_prefix_pages=[]
            )
        )
        controller = _hit_query_controller(page_size=PS, storage_backend=backend)
        request = CacheRequestHandle("hyb", 0)
        op = _query(
            PrefetchOperation(request, list(range(40 * PS)), pool_transfers=[mamba]),
            controller,
        )
        self.assertEqual(op.storage_hit_count, 0)
        cache = _cache_stub(
            ongoing_prefetch={
                request: SimpleNamespace(operation=op, host_indices=None, comp_xfers={})
            },
            host_memory_mode="cache",
            _finish_storage_prefetch=mock.Mock(),
            _retire_ongoing_prefetch=mock.Mock(),
            cache_controller=SimpleNamespace(_finish_op_trace=mock.Mock()),
        )
        UnifiedRadixCache.revoke_pending_prefetch(cache, request)
        self.assertEqual(obs.counters["pf_revoked"], 1)
        line = self._release_line(obs, "hyb")
        self.assertEqual(line["pf"]["outcome"], "revoked")
        self.assertEqual((line["l3_kv"], line["l3_rest"]), (40, 0))
        self.assertEqual(line["l3_state_miss"], 40 * PS)
        self.assertEqual(obs.counters["l3_state_miss_tokens"], 40 * PS)

    def test_revoked_before_the_query_answers(self):
        obs = _observer()
        op = PrefetchOperation(CacheRequestHandle("early", 0), list(range(8)))
        _cache_stub()._observe_prefetch(
            op, "revoked", completed_tokens=0, loaded_tokens=0
        )
        pf = obs._pending_pf["early"]
        self.assertIsNone(pf["hit"])
        self.assertNotIn("l3_kv_pages", pf)

    def test_pp_host_cap_makes_the_state_miss_unknown(self):
        obs = _observer()
        obs.page_size = PS
        controller = _hit_query_controller(
            page_size=PS, storage_backend=SimpleNamespace(batch_exists=lambda *_: 40)
        )
        op = PrefetchOperation(CacheRequestHandle("pp", 0), list(range(40 * PS)))
        op.obs_host_capped = True  # as the PP ticket path sets it
        _query(op, controller)
        _cache_stub()._observe_prefetch(
            op, "staged", completed_tokens=0, loaded_tokens=0
        )
        line = self._release_line(obs, "pp")
        self.assertTrue(line["pf"]["host_capped"])
        self.assertIsNone(line["l3_state_miss"])
        self.assertEqual(obs.counters["l3_state_miss_unknown"], 1)


class _Parallel(SimpleNamespace):
    pp_rank = 0
    attn_cp_rank = 0
    dp_rank = None
    attn_dp_enabled = False


class TestWriterSelection(unittest.TestCase):
    def _observer_on(self, **ranks):
        obs = co.CacheObserver(True)
        obs._special = dict(IDS)
        obs._role = "prefill"
        obs.summary_s = 1e9
        with mock.patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=_Parallel(**ranks),
        ):
            obs.writer()
        return obs

    def test_attention_tp_rank_0_of_each_dp_group_writes(self):
        for tp, dp, writes in ((0, 3, True), (1, 3, False), (0, 0, True)):
            with self.subTest(attn_tp_rank=tp, attn_dp_rank=dp):
                # The DP controller hands each DP-attention scheduler its
                # attention-DP rank as dp_rank.
                obs = self._observer_on(
                    attn_tp_rank=tp, attn_dp_rank=dp, dp_rank=dp, attn_dp_enabled=True
                )
                req = _req("r", TURN_A)
                with mock.patch.object(co, "logger") as log:
                    _turn(obs, req)
                    obs.on_release(req)
                lines = _emitted(log)
                if writes:
                    (line,) = lines
                    self.assertEqual(line["dp"], dp)
                else:
                    # A non-writing rank does no work at all.
                    self.assertEqual(lines, [])
                    self.assertFalse(hasattr(req, "obs_admit"))
                    self.assertEqual(dict(obs.counters), {})

    def test_dp_replica_rank(self):
        obs = self._observer_on(attn_tp_rank=0, attn_dp_rank=0, dp_rank=2)
        self.assertEqual(obs._dp, 2)

    def test_dp_attention_rank_is_not_counted_twice(self):
        for dp in range(8):
            with self.subTest(dp=dp):
                obs = self._observer_on(
                    attn_tp_rank=0, attn_dp_rank=dp, dp_rank=dp, attn_dp_enabled=True
                )
                self.assertEqual(obs._dp, dp)


class TestStartup(unittest.TestCase):
    def _tokenizer_dir(self, added):
        d = tempfile.mkdtemp(prefix="cacheobs-tok-")
        with open(os.path.join(d, "tokenizer.json"), "w") as f:
            json.dump({"added_tokens": added}, f)
        return d

    def _prepare(self, obs, path):
        args = SimpleNamespace(tokenizer_path=path, model_path=path)
        with (
            mock.patch("sglang.srt.runtime_context.get_server_args", return_value=args),
            mock.patch(
                "sglang.srt.runtime_context.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="prefill"),
            ),
        ):
            obs.prepare()

    def test_tokens_resolved_at_startup_on_the_writer(self):
        added = [{"content": t, "id": i} for t, i in IDS.items()]
        obs = co.reset_cache_observer_for_test(True)
        self._prepare(obs, self._tokenizer_dir(added))
        self.assertEqual(obs._special, IDS)
        # Serving does not open tokenizer.json again.
        with mock.patch("builtins.open", side_effect=AssertionError("read")):
            self.assertEqual(
                obs.classify_tail(array("q", [1, 9, 2, 9, 3]))["last"], "user"
            )

    def test_non_writer_does_not_read_the_tokenizer(self):
        obs = co.reset_cache_observer_for_test(True)
        obs._writer = False
        with mock.patch("builtins.open", side_effect=AssertionError("read")):
            obs.prepare()
        self.assertIsNone(obs._special)

    def test_non_glm_tokenizer_warns_once(self):
        obs = co.reset_cache_observer_for_test(True)
        path = self._tokenizer_dir([{"content": "<|im_user|>", "id": 7}])
        with self.assertLogs(co.logger, "WARNING") as logs:
            self._prepare(obs, path)
            obs.special_ids()
            obs.classify_tail(array("q", [7, 9, 3]))
        self.assertEqual(len(logs.output), 1)
        self.assertIn("GLM", logs.output[0])
        self.assertEqual(
            obs.classify_tail(array("q", [7, 9, 3])),
            {"last": None, "prev_tool_call": None},
        )


def _retirer():
    return RequestRetirer(
        tree_cache=mock.Mock(),
        beam_coordinator=mock.Mock(),
        hisparse_coordinator=None,
        uocr_runtime=None,
        sampling_params_pool=mock.Mock(),
        send_abort_output=mock.Mock(),
        stream_output=mock.Mock(),
    )


def _real_req(rid, tokens):
    return Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", tokens),
        sampling_params=SamplingParams(max_new_tokens=4, temperature=0),
        vocab_size=128,
    )


class TestRealHookSites(unittest.TestCase):
    """The hooks where the engine calls them: Req.init_next_round_input
    (match), ScheduleBatch.prepare_for_extend (admit) and
    RequestRetirer.release (release), with real Req and ScheduleBatch."""

    def _admit(self, req):
        """The first extend of ``req`` as the scheduler builds it; device
        allocation is a collaborator."""
        req.extend_end = len(req.full_untruncated_fill_ids)
        batch = ScheduleBatch(
            reqs=[req],
            device="cpu",
            model_config=SimpleNamespace(is_encoder_decoder=False, vocab_size=128),
        )
        execution = SimpleNamespace(
            features=SimpleNamespace(enable_encoder_swa_bounded_replay=False),
            mamba=SimpleNamespace(enable_mamba_extra_buffer=False),
        )
        with (
            mock.patch(
                "sglang.srt.managers.schedule_batch.get_exec", return_value=execution
            ),
            mock.patch(
                "sglang.srt.managers.schedule_batch.alloc_for_extend",
                return_value=(
                    torch.arange(req.extend_len),
                    torch.tensor([0]),
                    torch.tensor([0]),
                ),
            ),
        ):
            batch.prepare_for_extend()

    def test_match_admit_and_release_write_one_line(self):
        obs = _observer()
        cache = RadixCache.create_simulated(page_size=4)
        cache.insert(
            InsertParams(key=RadixKey(array("q", TURN_A[:8])), value=torch.arange(8))
        )
        req = _real_req("real", TURN_A)
        req.init_next_round_input(cache)
        self.assertEqual(req.prefix_len, 8)
        self.assertEqual(req.obs_validated, 8)
        self.assertIsNone(getattr(req, "obs_admit", None))
        self._admit(req)
        self.assertEqual(req.obs_admit["reused"], 8)
        self.assertEqual(req.obs_admit["dev"], 8)
        self.assertEqual(req.obs_admit["input"], len(TURN_A))
        # A later extend does not take the split again.
        obs.on_admit(req)
        self.assertEqual(obs.counters["admitted"], 1)
        req.finish_outside_step(FINISH_LENGTH(length=4))
        with mock.patch.object(co, "logger") as log:
            _retirer().release(req, checkpoint=False)
            # The KV release no longer writes: one line per request.
            release_kv_cache(req, mock.Mock(), checkpoint=False)
        (line,) = _emitted(log)
        self.assertEqual(line["rid"], "real")
        self.assertEqual(line["finish"], "length")
        self.assertEqual((line["dev"], line["recomp"]), (8, len(TURN_A) - 8))
        self.assertEqual((line["validated"], line["loadback_miss"]), (8, 0))
        self.assertEqual(obs.counters["admitted"], 1)

    def test_request_aborted_while_queued_writes_its_line(self):
        # Waiting for its L3 prefetch, it never got KV or an extend.
        obs = _observer()
        req = _real_req("queued", TURN_A)
        obs.on_prefetch("queued", {"outcome": "revoked", "hit": None, "alloc": 0})
        req.finish_outside_step(FINISH_ABORT())
        self.assertFalse(req.kv.holds_kv or req.kv.holds_mamba)
        with mock.patch.object(co, "logger") as log:
            _retirer().release(req, checkpoint=False)
        (line,) = _emitted(log)
        self.assertEqual(line["finish"], "abort")
        self.assertEqual(line["pf"]["outcome"], "revoked")
        self.assertNotIn("recomp", line)
        self.assertEqual(len(obs._pending_pf), 0)

    def test_unfinished_release_drops_the_prefetch_record(self):
        obs = _observer()
        obs.on_prefetch("gone", {"outcome": "revoked"})
        with mock.patch.object(co, "logger") as log:
            obs.on_release(_req("gone", TURN_A, finished=False))
        self.assertEqual(_emitted(log), [])
        self.assertEqual(len(obs._pending_pf), 0)


class TestEvictionShadow(unittest.TestCase):
    def test_age_idle_uses_and_size(self):
        obs = _observer()
        obs.attach_host_pool(num_tokens=64, page_size=4)
        pages = torch.arange(8, 16)  # host pages 2 and 3
        clock = _Clock(10.0)
        with mock.patch.object(co.time, "time", clock):
            obs.on_host_write(pages)
            clock.advance(4.0)
            obs.on_host_load(pages[:4])
            clock.advance(12.0)
            obs.on_host_kv_free([pages])
        self.assertEqual(obs.counters["host_evicted_nodes"], 1)
        self.assertEqual(obs.counters["host_evicted_tokens"], 8)
        self.assertEqual(dict(obs.ev_size.weighted), {3: 8})  # 8 tokens -> bin 3
        self.assertEqual(dict(obs.ev_age.weighted), {4: 8})  # 16 s -> bin 4
        self.assertEqual(dict(obs.ev_idle.weighted), {3: 8})  # 12 s -> bin 3
        self.assertEqual(dict(obs.ev_uses), {1: 8})
        # Freed pages forget their history.
        self.assertEqual(obs._born[2:4].tolist(), [0.0, 0.0])

    def test_shadow_covers_the_logical_index_space(self):
        # A page-interleaved host pool: 64 local rows, 4 shards, so host
        # indices run to 256. The cache sizes the shadow from logical_size.
        obs = _observer()
        host_pool = SimpleNamespace(size=64, logical_size=256)
        cache = SimpleNamespace(
            cache_controller=SimpleNamespace(
                mem_pool_host=SimpleNamespace(
                    anchor_entry=SimpleNamespace(host_pool=host_pool)
                )
            ),
            page_size=4,
            _prefetch_outcome_stats={},
        )
        UnifiedRadixCache._init_env_knobs(cache)
        self.assertEqual(len(obs._born), 256 // 4 + 1)
        high = torch.arange(200, 208)  # pages 50 and 51, above .size
        clock = _Clock(10.0)
        with mock.patch.object(co.time, "time", clock):
            obs.on_host_write(high)
            clock.advance(8.0)
            obs.on_host_kv_free([high])
        self.assertEqual(obs.counters["host_evicted_tokens"], 8)
        self.assertEqual(dict(obs.ev_age.weighted), {3: 8})  # 8 s -> bin 3
        self.assertEqual(obs.counters["obs_pages_out_of_range"], 0)

    def test_out_of_range_pages_are_counted(self):
        obs = _observer()
        obs.attach_host_pool(num_tokens=16, page_size=4)  # pages 0..4
        obs.on_host_write(torch.arange(16, 28))  # pages 4, 5, 6
        self.assertEqual(obs.counters["obs_pages_out_of_range"], 2)
        self.assertGreater(obs._born[4], 0)


class TestRealHostHookSites(unittest.TestCase):
    """The host-page hooks where the cache calls them, on a real
    UnifiedRadixCache and HybridCacheController on CPU (the
    test_hicache_backup_settlement fixture, cache mode): the write-through
    commit (_execute_and_commit_kv_backup), the DRAM -> GPU load-back
    (_load_back_transfers), the host eviction (FullComponent.free_host_values)
    and, with the file L3 backend, the L3 prefetch insert
    (_handle_prefetch_result)."""

    def _handle_l3_prefetch(self, cache, rid, num_tokens, rotation_base=None):
        """Hand _handle_prefetch_result a fully transferred L3 prefetch of
        tokens 1..num_tokens under the root, tracked as prefetch_from_storage
        and the transfer leave it. Returns the request and its host indices."""
        cc = cache.cache_controller
        tokens = array("q", range(1, 1 + num_tokens))
        request = CacheRequestHandle(rid, 0)
        operation = PrefetchOperation(request, list(tokens))
        host_indices = cc.mem_pool_host.alloc(num_tokens)
        self.assertIsNotNone(host_indices)
        operation.host_indices = host_indices
        operation.hash_value = [f"{rid}-{i}" for i in range(num_tokens)]
        operation.completed_tokens = num_tokens
        root = cache.root_node_handle()
        cache.ongoing_prefetch[request] = _OngoingPrefetch(
            root,
            RadixKey(tokens),
            host_indices,
            operation,
            cache.inc_host_lock_ref(root).to_dec_params(),
            {},
            rotation_base,
        )
        cc.prefetch_tokens_occupied += num_tokens
        cache._handle_prefetch_result(operation)
        self.assertNotIn(request, cache.ongoing_prefetch)
        return request, host_indices.numpy()

    def test_l3_prefetch_insert_writes_only_the_new_pages(self):
        obs = _observer()
        cleanup = contextlib.ExitStack()
        self.addCleanup(cleanup.close)
        storage_dir = cleanup.enter_context(tempfile.TemporaryDirectory())
        cache, allocator, _ = _build_cache(
            cleanup, host_memory_mode="cache", storage_dir=storage_dir
        )
        self.assertEqual(cache.page_size, 1)  # one page per token below
        held, n = 4, 8
        # The host tree already holds tokens 1..4 when the prefetch lands.
        _backup_to_host(cache, _insert_span(cache, allocator, held))
        self.assertEqual(obs.counters["host_write_tokens"], held)

        clock = _Clock(50.0)
        with mock.patch.object(co.time, "time", clock):
            request, hi = self._handle_l3_prefetch(cache, "pf-ok", n)
        self.assertEqual(cache.prefetch_loaded_tokens_by_reqid[request], n - held)
        # Only the pages past insert_result.prefix_len are host writes; the
        # held prefix's copies go back to the pool unborn.
        self.assertEqual(obs.counters["host_write_tokens"] - held, n - held)
        self.assertEqual(obs._born[hi[held:]].tolist(), [50.0] * (n - held))
        self.assertEqual(obs._born[hi[:held]].tolist(), [0.0] * held)

        # A rotation conflict with the existing chain drops the insert, which
        # would otherwise add tokens 9..12: its pages go back to the pool and
        # none is born.
        writes = obs.counters["host_write_tokens"]
        with mock.patch.object(co.time, "time", clock):
            request, hi = self._handle_l3_prefetch(
                cache, "pf-drop", n + 4, rotation_base=3
            )
        self.assertEqual(cache.prefetch_loaded_tokens_by_reqid[request], 0)
        self.assertEqual(obs.counters["host_write_tokens"], writes)
        self.assertEqual(obs._born[hi].tolist(), [0.0] * (n + 4))

    def test_write_load_back_and_eviction_fill_the_histograms(self):
        # Enabled before init_hicache, which attaches the host pool.
        obs = _observer()
        cleanup = contextlib.ExitStack()
        self.addCleanup(cleanup.close)
        cache, allocator, _ = _build_cache(cleanup, host_memory_mode="cache")
        self.assertIsNotNone(obs._born)
        n = 8
        clock = _Clock(10.0)
        with mock.patch.object(co.time, "time", clock):
            node = _insert_span(cache, allocator, n)
            _backup_to_host(cache, node)
            self.assertEqual(obs.counters["host_write_tokens"], n)
            # The device copy goes; the host copy stays.
            cache.evict(EvictParams(num_tokens=n))
            clock.advance(4.0)
            self.assertTrue(cache.load_back(node))
            self.assertEqual(obs.counters["host_load_tokens"], n)
            # Ack the queued H2D as if it ran (no device streams on CPU), so
            # the load-back drops its host lock.
            cc = cache.cache_controller
            cc.load_queue.clear()
            cc.ack_load_queue.append(
                HiCacheAck(
                    start_event=_FakeEvent(), finish_event=_FakeEvent(), node_ids=[node]
                )
            )
            cache.loading_check(finish_count=1)
            cache.evict(EvictParams(num_tokens=n))
            clock.advance(12.0)
            self.assertEqual(cache.evict_host(n), n)
        self.assertEqual(obs.counters["host_evicted_nodes"], 1)
        self.assertEqual(obs.counters["host_evicted_tokens"], n)
        self.assertEqual(dict(obs.ev_size.weighted), {3: n})  # 8 tokens -> bin 3
        self.assertEqual(dict(obs.ev_age.weighted), {4: n})  # 16 s -> bin 4
        self.assertEqual(dict(obs.ev_idle.weighted), {3: n})  # 12 s -> bin 3
        self.assertEqual(dict(obs.ev_uses), {1: n})
        self.assertEqual(obs.counters["obs_pages_out_of_range"], 0)
        cache.sanity_check()


if __name__ == "__main__":
    unittest.main()
