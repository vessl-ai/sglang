"""CPU-only tests for the cache placement policy's stage 2: the
rules that change cache decisions.

- 2-0b: the decision config is identical on every TP and PP rank or the
  server stops; a rank that cannot read its config, whose tree core lacks
  a method a requested rule calls (one check up front), or that lacks an
  input a requested rule needs (role tokens, Mamba state) stops every rank
  with the same error; so does a requested rule that cannot act on the
  server (no tree core, a disabled radix cache, S2/S4 without chunked
  prefill, S1 with the session radix cache), except on a PD decode server,
  which turns such rules off with one warning; kind p without m, h or S4 and
  kind c without the cut stop every role, PD decode included; the compact
  parameter form; parameters of the wrong type, not finite, or
  (pin_cost_bonus) beyond the cost precision are config errors, and an int
  in a float field digests as the float.
- S2 (kinds c, m, h) and S4: positions from role tokens and the interval;
  a non-final checkpoint at a position is published (and leases its slot)
  while the final insert still publishes the prompt end; the adder cuts a
  final extend at a branch point (c) or a position once per pass and refuses
  a second chunked request (also with the policy off), keeping the chunk
  alignment; the S4 budget, refunded on every exit that publishes nothing
  and never for a published position; extra states stay out of L3 unless
  asked.
- S1 (state pins): pinned states survive the Mamba walks that free unpinned
  ones; an all-pinned pool still frees (lowest value first, counted); the
  path cap keeps pinned states and forks; a pinned GPU-only state gets a DRAM
  copy (pending while its node's write-through is in flight); hysteresis and
  budget; off (or nothing qualifying) gives identical tree dumps and
  eviction order.

HiCache is faked at the cache boundary as in test_mamba_fork_state_backup.py.
Both tree cores run every tree test: the Python mirror, and the production
Rust module when it loads. Without the Rust module a cross-core comparison is
reported skipped, not passed (`_assert_parity`); with
SGLANG_TEST_REQUIRE_RUST_TREE_CORE=1 a missing module fails the suite.
"""

import contextlib
import dataclasses
import inspect
import json
import logging
import multiprocessing as mp
import os
import queue
import sys
import tempfile
import time
import types
import unittest
from array import array
from collections import deque
from datetime import timedelta
from types import MethodType, SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
    _PrefillAdmission,
)
from sglang.srt.mem_cache import cache_observer as cache_observer_module
from sglang.srt.mem_cache import cache_policy as cache_policy_module
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from sglang.srt.mem_cache.buffer_mode.pipeline import (
    BufferModePipeline,
    _UnifiedBackupIntent,
)
from sglang.srt.mem_cache.cache_observer import reset_cache_observer_for_test
from sglang.srt.mem_cache.cache_policy import (
    CORE_METHODS_DRYRUN,
    CORE_METHODS_STATS,
    OFF_DIGEST,
    PARAM_READERS,
    CachePolicyParams,
    S2Cut,
    agree_across_ranks,
    get_cache_policy,
    load_cache_policy_params,
    off_digest,
    reset_cache_policy_for_test,
    structural_boundaries,
    tree_core_policy_methods,
)
from sglang.srt.mem_cache.common import checkpoint_kv_cache
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.cache_policy_stats import (
    CLASS_POLICY_BOUNDARY,
    CLASS_PROMPT_END,
    PIN_BOUNDARY,
    PIN_STATE,
    RULE_COUNTER_FIELDS,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_cache.components.base import LinkerTransferPhase
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    POLICY_METHODS,
    UnifiedTreeCoreInterface,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=180, suite="base-a-test-cpu")

MAMBA = ComponentType.MAMBA
FULL = ComponentType.FULL
PAGE = 4
P = list(range(1, 9))  # shared prefix: 2 pages
A = P + list(range(100, 108))
D = P + list(range(100, 108))
C = P + list(range(200, 208))
D2 = D + list(range(400, 404))
PROBE = P + [77, 77, 77, 77]

_INSPECTOR_MODULE = (
    "sglang.test.kits.unified_radix_cache.rust_unified_tree_core_inspector"
)


def _production_rust_module():
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
    from sglang.test.kits.unified_radix_cache.unified_tree_core_inspection_interface import (
        UnifiedTreeCoreInspectionInterface,
    )

    class ProductionRustCore(RustUnifiedTreeCore, UnifiedTreeCoreInspectionInterface):
        pass

    ProductionRustCore.__abstractmethods__ = frozenset()
    module = types.ModuleType(_INSPECTOR_MODULE)
    module.RustUnifiedTreeCoreInspector = ProductionRustCore
    return module


def _build(backend, cap=None, hicache=True):
    cfg = CacheConfig(
        page_size=PAGE,
        components=(FULL, MAMBA),
        enable_mamba_extra_buffer=True,
        kv_size=256,
        max_context_len=64,
        mamba_cache_size=16,
        max_num_reqs=16,
        hybrid_cache_checkpoints_level=2,
    )
    real_server_args = fixtures.ServerArgs

    def server_args(**kwargs):
        if cap is not None:
            kwargs["mamba_max_states_per_path"] = cap
        return real_server_args(**kwargs)

    saved = sys.modules.get(_INSPECTOR_MODULE)
    sys.modules[_INSPECTOR_MODULE] = _production_rust_module()
    try:
        with (
            patch.object(fixtures, "get_device", return_value="cpu"),
            patch.object(fixtures, "ServerArgs", server_args),
        ):
            cache, allocator, pool = fixtures.build_fixture(
                cfg, mamba_cache_chunk_size=PAGE, tree_core_backend=backend
            )
    finally:
        if saved is None:
            sys.modules.pop(_INSPECTOR_MODULE, None)
        else:
            sys.modules[_INSPECTOR_MODULE] = saved
    if hicache:
        _fake_hicache(cache)
    return cache, allocator, pool


def _fake_hicache(cache):
    """Write-through HiCache with an L3 backend, faked at the controller."""
    cache.tree_core.set_hicache_enabled()
    cache.cache_controller = SimpleNamespace(
        write_policy="write_through", start_writing=lambda: None
    )
    cache.write_through_threshold = 1
    cache.enable_storage = True
    next_host = iter(range(10_000, 1_000_000))

    def execute_kv_backup(
        node_id, device_value, comp_xfers, sidecar_xfers, **batch_kwargs
    ):
        for transfers in comp_xfers.values():
            for transfer in transfers:
                n = transfer.device_indices.numel()
                transfer.host_indices = torch.tensor(
                    [next(next_host) for _ in range(n)], dtype=torch.int64
                )
        return torch.tensor(
            [next(next_host) for _ in range(len(device_value))], dtype=torch.int64
        )

    cache._execute_kv_backup = execute_kv_backup
    cache.write_backup_storage = lambda node_id: None


def _ack_all(cache):
    cache.flush_pending_backups()
    while cache.ongoing_write_through:
        ack_id = next(iter(cache.ongoing_write_through))
        cache._finish_write_through_ack(ack_id, back_up_late_states=True)


def _backends():
    cache, _, _ = _build("rust")
    if cache._tree_core_backend == "rust":
        return ["python", "rust"]
    if os.environ.get("SGLANG_TEST_REQUIRE_RUST_TREE_CORE") == "1":
        raise RuntimeError(
            "SGLANG_TEST_REQUIRE_RUST_TREE_CORE=1 but the Rust tree core module "
            "did not load; build it or unset the variable"
        )
    return ["python"]


class _Backends:
    """The tree cores the tree tests run on (`_backends`), found on first
    use. The rank processes of `_RankPool` import this module to unpickle
    their workers and never use it, so they skip the cache build and the
    Rust toolchain probe; the test process resolves it in `setUpModule`, so
    a missing Rust module under SGLANG_TEST_REQUIRE_RUST_TREE_CORE=1 still
    fails every test of the file."""

    def __init__(self):
        self.resolved: Optional[list] = None

    def _get(self) -> list:
        if self.resolved is None:
            self.resolved = _backends()
        return self.resolved

    def __iter__(self):
        return iter(self._get())

    def __contains__(self, name):
        return name in self._get()

    def __len__(self):
        return len(self._get())


BACKENDS = _Backends()


def setUpModule():
    BACKENDS._get()


RUST_MISSING = "Rust tree core module not built: the cross-core parity is unchecked"


def _assert_parity(test, out):
    """Both cores gave the same result. Without the Rust module there is
    nothing to compare, so the test reports a skip instead of a pass."""
    if "rust" not in BACKENDS:
        test.skipTest(RUST_MISSING)
    test.assertEqual(sorted(out), ["python", "rust"], "a core gave no result")
    test.assertEqual(out["python"], out["rust"])


_RID = iter(range(1_000_000))


def _match(cache, tokens):
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))


def _intake(rt, ts):
    rt.on_intake(SimpleNamespace(cache_ts=ts))


def _new_req(prompt):
    return Req(
        rid=f"r{next(_RID)}",
        origin_input_text="",
        origin_input_ids=array("q", prompt),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
    )


def _admit(cache, rt, prompt):
    """Match (a probe), then commit the admission through the real adder."""
    req = _new_req(prompt)
    match = _match(cache, prompt)
    rt.on_match(req, match)
    req.last_node = match.last_device_node
    req.prefix_len = 0
    adder = MagicMock()
    adder.tree_cache = cache
    adder.can_run_list = []
    PrefillAdder._commit_prefill_admission(
        adder,
        req,
        _PrefillAdmission(
            prefix_len=0,
            extend_len=len(prompt),
            max_new_tokens=1,
            is_chunked=False,
            replay_len=0,
        ),
        0,
    )
    cache.unlock(req.lock)
    req.lock = None
    return req


def _finish(cache, allocator, pool, prompt, tracked_len=None):
    """A PD prefill request whose extend tracked a state at `tracked_len`
    (default: its end), cached at finish (`checkpoint_into_tree`)."""
    tracked_len = len(prompt) if tracked_len is None else tracked_len
    req = _new_req(prompt)
    acquire_rows(pool, pool.state, [req])
    req.output_ids = array("q")
    req.refresh_fill_ids()
    req.kv.kv_committed_len = len(prompt)
    req.kv.kv_allocated_len = len(prompt)
    req.kv.cache_protected_len = 0
    req.kv.mamba_last_track_seqlen = tracked_len
    pool.write(
        (req.kv.req_pool_idx, slice(0, len(prompt))), allocator.alloc(len(prompt))
    )
    req.last_node = cache.root_node_handle()
    req.lock = None
    req.extend_end = len(prompt)
    req.mamba_branching_seqlen = _match(cache, prompt).mamba_branching_seqlen
    req.finished_reason = FINISH_LENGTH(length=0)
    cache.checkpoint(req, up_to=len(prompt))
    cache.unlock(req.lock)
    cache.flush_pending_backups()  # the scheduler flushes after each batch
    req.lock = None
    return req


def _state(cache, node):
    """(GPU copy, DRAM copy) of the node's Mamba state."""
    tree_core = cache.tree_core
    dev = tree_core.get_component_device_value(node, MAMBA) is not None
    if dev:
        host = MAMBA not in tree_core.build_backup_spec(node)[1]
    else:
        host = bool(tree_core.component_has_host_value_only(node, MAMBA))
    return dev, host


def _pinned(cache, node):
    return bool(cache.tree_core.policy_pin_flags(node) & PIN_STATE)


def _counters(cache):
    return dict(zip(RULE_COUNTER_FIELDS, cache.tree_core.policy_rule_counters()))


def _reset_rt(stats, *args, role_tokens=None, **rules):
    """`reset_cache_policy_for_test` with ``role_tokens`` only when boundary
    kind m or h reads them: role tokens without either stop the server at
    startup (`CachePolicyRuntime._check_inert_switches`)."""
    if not frozenset(rules.get("boundary_kinds", ())) & {"m", "h"}:
        role_tokens = None
    return reset_cache_policy_for_test(stats, *args, role_tokens=role_tokens, **rules)


def _rt(state_pin=True, **params):
    """A runtime with S1 and its thresholds. Without S1 only the keys the
    cache observer reads are passed: a key that only S1 reads stops the
    server at startup (`CachePolicyRuntime._check_inert_switches`)."""
    base = {"half_life_s": 600.0, "y_on": 2.0, "y_off": 1.0, "x_s": 900.0}
    base.update(params)
    if not state_pin:
        base = {k: v for k, v in base.items() if "observer" in PARAM_READERS[k]}
    return reset_cache_policy_for_test(
        True, raw_params=json.dumps(base), state_pin=state_pin
    )


# The policy methods of a TreeCore module that has only the stage-1
# statistics (and the dry run), as an older build of the module has.
STAGE1_METHODS = CORE_METHODS_STATS + CORE_METHODS_DRYRUN + ("policy_stats_of",)
_CORES = {"full": POLICY_METHODS, "stage1": STAGE1_METHODS, "none": ()}


def _fake_core(methods, applied=None):
    """A tree core outside the interface with exactly ``methods`` (no-ops);
    set_policy_rules records its first two arguments in ``applied``."""
    core = SimpleNamespace(**{name: (lambda *args: None) for name in methods})
    if "set_policy_rules" in methods and applied is not None:
        core.set_policy_rules = lambda *args: applied.append(args[:2])
    return core


def _fake_tree_cache(core):
    """A cache with ``core`` and a Mamba component on the 4-token grid, so
    S2/S4 stay on through `_setup_boundaries`."""
    mamba = SimpleNamespace(mamba_checkpoint_grid=PAGE, mamba_cache_chunk_size=PAGE)
    return SimpleNamespace(tree_core=core, page_size=PAGE, components={MAMBA: mamba})


_STARTUP_KINDS = (
    ("could not read its SGLANG_CACHE_POLICY", "config"),
    ("lacks methods the requested", "tree-core"),
    ("setup raised", "setup"),
)


def _outcome(attach):
    """``attach()`` as "on" or "off", "mismatch" for a decision config that
    differs, or for a startup failure ("fail", its kind, whether this rank's
    own failure is in the message)."""
    try:
        return "on" if attach() else "off"
    except RuntimeError as e:
        msg = str(e)
        if "differs across ranks" in msg:
            return "mismatch"
        if msg.startswith("Cache policy startup failed on a rank"):
            kind = next((k for text, k in _STARTUP_KINDS if text in msg), msg)
            return ("fail", kind, "This rank started fine" not in msg)
        return repr(e)
    except Exception as e:
        # Raised before the check (a rank-local failure the check missed).
        return repr(e)


def _agree_worker(rank, rendezvous, raw_by_rank, out):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        rt = reset_cache_policy_for_test(True, raw_params=raw_by_rank[rank])
        try:
            agree_across_ranks(rt.decision_digest(), torch.distributed.group.WORLD)
            out.put((rank, "ok"))
        except RuntimeError as e:
            out.put((rank, "mismatch" if "differs across ranks" in str(e) else repr(e)))
    finally:
        torch.distributed.destroy_process_group()


def _attach_worker(rank, rendezvous, on_by_rank, out):
    """`attach` on a rank whose policy is on (a cache that keeps the
    statistics) or off, as the scheduler calls it."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        on = on_by_rank[rank]
        if isinstance(on, tuple):
            on, env = on
            os.environ.update(env)
        rt = reset_cache_policy_for_test(on)
        tree_cache = SimpleNamespace(
            tree_core=_fake_core(STAGE1_METHODS), page_size=PAGE
        )
        try:
            on = rt.attach(tree_cache, torch.distributed.group.WORLD)
            out.put((rank, "on" if on else "off"))
        except RuntimeError as e:
            out.put((rank, "mismatch" if "differs across ranks" in str(e) else repr(e)))
    finally:
        torch.distributed.destroy_process_group()


def _capability_worker(rank, rendezvous, arg_by_rank, out):
    """`attach` with the switches ``rules`` (keyword arguments of
    reset_cache_policy_for_test) on a rank whose tree core has the methods of
    ``core`` (`_CORES`): (outcome, the rules handed to the core)."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        core, rules = arg_by_rank[rank]
        applied = []
        rt = _reset_rt(True, role_tokens=ROLES, **rules)
        tree_cache = _fake_tree_cache(_fake_core(_CORES[core], applied))
        outcome = _outcome(lambda: rt.attach(tree_cache, torch.distributed.group.WORLD))
        out.put((rank, (outcome, applied)))
    finally:
        torch.distributed.destroy_process_group()


_POLICY_ENV = (
    "SGLANG_CACHE_POLICY",
    "SGLANG_CACHE_POLICY_STATS",
    "SGLANG_CACHE_POLICY_DRYRUN",
    "SGLANG_CACHE_POLICY_STATE_PIN",
    "SGLANG_CACHE_POLICY_BOUNDARY_STATES",
    "SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE",
    "SGLANG_CACHE_POLICY_ROLE_TOKENS",
    "SGLANG_CACHE_POLICY_MID_STATES",
    "SGLANG_CACHE_POLICY_EXTRA_STATES_L3",
    "SGLANG_CACHE_OBS",
)


def _policy_env(env):
    """Set exactly ``env`` of the SGLANG_CACHE_POLICY* variables and
    SGLANG_CACHE_OBS (the suite may run with some of them set)."""
    for name in _POLICY_ENV:
        os.environ.pop(name, None)
    os.environ.update(env)


def _startup_worker(rank, rendezvous, arg_by_rank, out):
    """The scheduler's call, `get_cache_policy().attach`, on a rank with the
    policy env ``env`` and a tree core with every method, or one whose
    set_policy_params raises (``raises``). ``env`` values may name
    ``{dir}``, a directory with a readable params.json."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        env, raises = arg_by_rank[rank]
        tmp = os.path.dirname(rendezvous)
        with open(os.path.join(tmp, f"params-{rank}.json"), "w") as f:
            f.write('{"half_life_s": 300}')
        os.rename(
            os.path.join(tmp, f"params-{rank}.json"), os.path.join(tmp, "params.json")
        )
        _policy_env({k: v.format(dir=tmp) for k, v in env.items()})
        # Both built from this case's env, as in a server process.
        cache_policy_module._RUNTIME = None
        cache_observer_module._OBSERVER = None
        core = _fake_core(POLICY_METHODS)
        if raises:

            def set_policy_params(*args):
                raise RuntimeError("tokenizer.json unreadable on this node")

            core.set_policy_params = set_policy_params
        tree_cache = _fake_tree_cache(core)
        out.put(
            (
                rank,
                _outcome(
                    lambda: get_cache_policy().attach(
                        tree_cache, torch.distributed.group.WORLD
                    )
                ),
            )
        )
    finally:
        torch.distributed.destroy_process_group()


def _cache_of(kind, applied=None):
    """A fake cache for the startup checks: "tree" (a tree core
    with every method and a Mamba component, `_fake_tree_cache`), "none" (no
    tree core), "disabled" (a disabled radix cache, as PD decode's default),
    "no_mamba" (no Mamba component) or "session" (the session radix cache)."""
    if kind == "none":
        return SimpleNamespace(page_size=PAGE)
    cache = _fake_tree_cache(_fake_core(POLICY_METHODS, applied))
    if kind == "disabled":
        cache.disable = True
    elif kind == "no_mamba":
        cache.components = {}
    elif kind == "session":
        cache.enable_session_radix_cache = True
    else:
        assert kind == "tree", kind
    return cache


def _cannot_act_worker(rank, rendezvous, arg_by_rank, out):
    """`attach` with the switches ``rules`` on a rank whose cache is
    `_cache_of(kind)`, with the attach keyword arguments ``kw`` (the role and
    chunked prefill, as the scheduler passes them): (outcome, the rules
    handed to the core, the rule switches left on). ``rules["_stats"]``
    (default True) is SGLANG_CACHE_POLICY_STATS."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        rules, kind, kw = arg_by_rank[rank]
        rules = dict(rules)
        stats = rules.pop("_stats", True)
        applied = []
        rt = _reset_rt(stats, role_tokens=ROLES, **rules)
        tree_cache = _cache_of(kind, applied)
        outcome = _outcome(
            lambda: rt.attach(tree_cache, torch.distributed.group.WORLD, **kw)
        )
        left = (rt.state_pin, "".join(sorted(rt.boundary_kinds)), rt.mid_states)
        out.put((rank, (outcome, applied, left)))
    finally:
        torch.distributed.destroy_process_group()


def _write_model_dir(path, tokenizer):
    """A model directory at ``path`` whose tokenizer.json adds the tokens of
    ``tokenizer`` ({content: id}), holds ``tokenizer`` as raw text (str), or
    is missing (None)."""
    os.makedirs(path)
    if tokenizer is None:
        return
    with open(os.path.join(path, "tokenizer.json"), "w") as f:
        if isinstance(tokenizer, str):
            f.write(tokenizer)
        else:
            added = [{"id": i, "content": c} for c, i in tokenizer.items()]
            json.dump({"added_tokens": added}, f)


def _served_model(path):
    """Make ``path`` the served model for the tokenizer.json lookup."""
    return patch(
        "sglang.srt.runtime_context.get_server_args",
        return_value=SimpleNamespace(tokenizer_path=None, model_path=path),
    )


def _role_token_worker(rank, rendezvous, tokenizer_by_rank, out):
    """`attach` with boundary kinds m and h and no
    SGLANG_CACHE_POLICY_ROLE_TOKENS, on a rank whose model directory has the
    tokenizer.json of ``tokenizer_by_rank[rank]`` (`_write_model_dir`)."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        model = os.path.join(os.path.dirname(rendezvous), f"model-{rank}")
        _write_model_dir(model, tokenizer_by_rank[rank])
        with _served_model(model):
            rt = reset_cache_policy_for_test(True, boundary_kinds=frozenset("mh"))
            tree_cache = _fake_tree_cache(_fake_core(POLICY_METHODS))
            out.put(
                (
                    rank,
                    _outcome(
                        lambda: rt.attach(tree_cache, torch.distributed.group.WORLD)
                    ),
                )
            )
    finally:
        torch.distributed.destroy_process_group()


def _grid_worker(rank, rendezvous, raw_by_rank, out):
    """A TP 2 x PP 2 server: ranks {0, 1} and {2, 3} are the TP groups of
    stages 0 and 1, {0, 2} and {1, 3} the PP groups. `attach` gets the two
    groups of its rank, as the scheduler passes them
    (`Scheduler.cache_policy_agreement_groups`)."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=60),
    )
    try:
        # Every rank creates every group, in the same order.
        tp_groups = [torch.distributed.new_group(r) for r in ([0, 1], [2, 3])]
        pp_groups = [torch.distributed.new_group(r) for r in ([0, 2], [1, 3])]
        groups = (tp_groups[rank // 2], pp_groups[rank % 2])
        rt = reset_cache_policy_for_test(True, raw_params=raw_by_rank[rank])
        tree_cache = SimpleNamespace(
            tree_core=_fake_core(STAGE1_METHODS), page_size=PAGE
        )
        try:
            on = rt.attach(tree_cache, groups)
            out.put((rank, "on" if on else "off"))
        except RuntimeError as e:
            out.put((rank, "mismatch" if "differs across ranks" in str(e) else repr(e)))
    finally:
        torch.distributed.destroy_process_group()


def _core_identity_worker(rank, rendezvous, arg_by_rank, out):
    """`attach` with S1 on a rank whose tree core is of a class named
    ``backend`` (every policy method) and reports cache-policy ABI version
    ``abi``: (outcome, whether a mismatch error names the tree core)."""
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        backend, abi = arg_by_rank[rank]
        methods = {name: (lambda self, *args: None) for name in POLICY_METHODS}
        methods["policy_abi"] = lambda self: abi
        core = type(backend, (), methods)()
        rt = reset_cache_policy_for_test(True, state_pin=True)
        tree_cache = _fake_tree_cache(core)
        try:
            outcome = (
                "on" if rt.attach(tree_cache, torch.distributed.group.WORLD) else "off"
            )
            names_core = None
        except RuntimeError as e:
            msg = str(e)
            outcome = "mismatch" if "differs across ranks" in msg else repr(e)
            names_core = "run the same tree core (Python or Rust" in msg and (
                "cache-policy ABI version" in msg
            )
        out.put((rank, (outcome, names_core)))
    finally:
        torch.distributed.destroy_process_group()


def _exit_worker(rank, rendezvous, arg_by_rank, out):
    """Ends this rank process with exit code ``arg_by_rank[rank]`` without
    reporting anything, as a crash or the OOM killer would; None reports
    "ok"."""
    code = arg_by_rank[rank]
    if code is not None:
        os._exit(code)
    out.put((rank, "ok"))


def _backends_state_worker(rank, rendezvous, arg_by_rank, out):
    """What importing this module left in a rank process: the type of
    ``BACKENDS`` and whether it was resolved (it must not be)."""
    out.put((rank, (type(BACKENDS).__name__, getattr(BACKENDS, "resolved", "n/a"))))


class _CaseOut:
    """The ``out`` queue a worker writes ``(rank, result)`` to, tagged with
    its case so that a late result of an earlier case is never read as one
    of this case."""

    def __init__(self, out, case):
        self.out = out
        self.case = case

    def put(self, item):
        rank, result = item
        self.out.put(("result", self.case, rank, result))


def _rank_server(rank, inbox, out):
    """One long-lived rank process (`_RankPool`): runs each case it is sent
    from the state of a freshly spawned process (the env it started with, no
    policy runtime, no cache clock switch, no observer), then reports it
    done. A worker that raises ends the process, as its own process ended
    before the pool; the pool then starts afresh. A test process that ends
    without closing the pool (killed, or exited without tearDownModule) is
    seen within seconds, so no rank process outlives it."""
    from sglang.srt.mem_cache import cache_observer as cache_observer_module

    parent = mp.parent_process()
    start_env = dict(os.environ)
    while True:
        try:
            job = inbox.get(timeout=5)
        except queue.Empty:
            if parent is not None and not parent.is_alive():
                return
            continue
        if job is None:
            return
        case, worker, rendezvous, arg_by_rank = job
        os.environ.clear()
        os.environ.update(start_env)
        cache_policy_module._RUNTIME = None
        cache_policy_module._STAMP_ON = None
        cache_observer_module._OBSERVER = None
        try:
            worker(rank, rendezvous, arg_by_rank, _CaseOut(out, case))
        except BaseException as e:
            out.put(("result", case, rank, f"worker raised {e!r}"))
            out.put(("done", case, rank, False))
            raise
        out.put(("done", case, rank, True))


class _RankPool:
    """The rank processes of the multi-rank cases, spawned once per test
    file and reused by every case (`_run_two_ranks`): spawning two fresh
    processes per case, each importing torch and sglang, made the file run
    for minutes. Each case still runs every rank in its own process, with
    its own gloo group (a new rendezvous file per case); ``procs[:n]`` serve
    an n-rank case. The first case spawns `_POOL_RANKS` processes at once
    (they start in parallel), so the four-rank cases add no second start."""

    def __init__(self):
        self.ctx = mp.get_context("spawn")
        self.out = self.ctx.Queue()
        self.procs = []
        self.inboxes = []
        self.cases = 0

    def grow(self, n):
        while len(self.procs) < n:
            inbox = self.ctx.Queue()
            proc = self.ctx.Process(
                target=_rank_server,
                args=(len(self.procs), inbox, self.out),
                daemon=True,
            )
            proc.start()
            self.procs.append(proc)
            self.inboxes.append(inbox)

    def dead(self, n) -> list:
        """(rank, exit code) of each of the first ``n`` rank processes that
        has ended."""
        return [
            (rank, proc.exitcode)
            for rank, proc in enumerate(self.procs[:n])
            if not proc.is_alive()
        ]

    def close(self):
        for inbox, proc in zip(self.inboxes, self.procs):
            if proc.is_alive():
                inbox.put(None)
        for proc in self.procs:
            proc.join(timeout=10)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=10)


_POOL: Optional[_RankPool] = None
_POOL_RANKS = 4  # the most ranks a case here uses (`_grid_worker`)


def tearDownModule():
    global _POOL
    if _POOL is not None:
        _POOL.close()
        _POOL = None


_CASE_TIMEOUT_S = 120


def _run_two_ranks(arg_by_rank, worker=_agree_worker):
    """Run ``worker`` on one process per entry of ``arg_by_rank`` (two for
    most workers; `_RankPool`) and return ``{rank: result}``. A rank process
    that died between cases (killed, or it crashed) is replaced before the
    case starts. One that dies during the case (a crash in native code, the
    OOM killer, an import error) fails the case at once with its rank and
    exit code. A rank blocked in a collective never reports: the case fails
    after `_CASE_TIMEOUT_S`. Either way the pool is started afresh for the
    next case."""
    global _POOL
    if _POOL is not None and _POOL.dead(len(arg_by_rank)):
        tearDownModule()
    if _POOL is None:
        _POOL = _RankPool()
    pool = _POOL
    n = len(arg_by_rank)
    pool.grow(max(n, _POOL_RANKS))
    pool.cases += 1
    case = pool.cases
    results, done = {}, {}
    deadline = time.monotonic() + _CASE_TIMEOUT_S
    last_dead = []
    with tempfile.TemporaryDirectory() as tmp:
        for inbox in pool.inboxes[:n]:
            inbox.put((case, worker, os.path.join(tmp, "rdv"), arg_by_rank))
        try:
            while len(results) < n or len(done) < n:
                try:
                    what, got_case, rank, value = pool.out.get(timeout=1)
                except queue.Empty:
                    # A rank that reported done may have ended since (a
                    # worker that raised); only a rank still owing its case
                    # counts, and only after a second empty poll, so what it
                    # wrote just before it ended is read first.
                    dead = [(r, code) for r, code in pool.dead(n) if r not in done]
                    if dead and dead == last_dead:
                        raise AssertionError(
                            f"rank process {dead[0][0]} died with exit code "
                            f"{dead[0][1]} during case {case} ({worker.__name__})"
                        )
                    last_dead = dead
                    if time.monotonic() > deadline:
                        raise AssertionError(
                            f"case {case} ({worker.__name__}): ranks "
                            f"{sorted(set(range(n)) - set(done))} gave no result "
                            f"within {_CASE_TIMEOUT_S} s (blocked in a collective?)"
                        )
                    continue
                if got_case != case:
                    continue
                if what == "result":
                    results.setdefault(rank, value)
                else:
                    done[rank] = value
        except BaseException:
            tearDownModule()
            raise
    if not all(done.values()):
        tearDownModule()
    return results


class TestParamsAgreement(CustomTestCase):
    def test_same_config_passes_and_different_config_stops_every_rank(self):
        self.assertEqual(_run_two_ranks(["y_on:3", "y_on:3"]), {0: "ok", 1: "ok"})
        self.assertEqual(
            _run_two_ranks(["y_on:3", "y_on:4"]), {0: "mismatch", 1: "mismatch"}
        )

    def test_ranks_that_disagree_on_on_or_off_stop_instead_of_blocking(self):
        """A rank whose policy stays off still takes part in
        the check, so the other rank raises instead of waiting forever."""
        self.assertEqual(
            _run_two_ranks([True, False], _attach_worker),
            {0: "mismatch", 1: "mismatch"},
        )
        self.assertEqual(
            _run_two_ranks([False, False], _attach_worker), {0: "off", 1: "off"}
        )
        self.assertEqual(
            _run_two_ranks([True, True], _attach_worker), {0: "on", 1: "on"}
        )

    def test_no_group_or_one_rank_skips_the_check(self):
        agree_across_ranks("0" * 64, None)

    def test_compact_form_matches_json(self):
        compact = load_cache_policy_params("y_on:3.5,f_on:3,state_pin_slots:64")
        as_json = load_cache_policy_params(
            '{"y_on": 3.5, "f_on": 3, "state_pin_slots": 64}'
        )
        self.assertEqual(compact, as_json)
        self.assertEqual(compact.digest(), as_json.digest())
        # The compact form fits a launcher's env value pattern.
        self.assertRegex(
            "y_on:3.5,f_on:3,state_pin_slots:64", r"^[A-Za-z0-9._,:-]{0,64}$"
        )
        with self.assertRaises(ValueError):
            load_cache_policy_params("y_on")
        with self.assertRaises(ValueError):
            load_cache_policy_params("nope:1")
        self.assertEqual(load_cache_policy_params(" "), CachePolicyParams())

    def test_a_value_of_the_wrong_type_is_a_config_error(self):
        """An integer field takes only an int (not a float
        such as 32768.0, which passed the range check and raised at the first
        request, and not a bool, which read as 1); a float field takes an int
        or a float, not a bool or a string."""
        for raw in (
            "s4_interval:32768.0",
            "s4_interval:3.2768e4",
            '{"s4_interval": 32768.0}',
            "s4_interval:true",
            '{"f_on": 2.5}',
            "state_pin_slots:2.5",
            '{"evicted_cap": "64"}',
            "y_on:true",
            '{"y_on": "4"}',
            '{"half_life_s": null}',
        ):
            with (
                self.subTest(raw=raw),
                self.assertRaisesRegex(
                    ValueError, r"must be (an integer|a number), got "
                ),
            ):
                load_cache_policy_params(raw)
        p = load_cache_policy_params('{"s4_interval": 16384, "y_on": 3, "x_s": 1.5}')
        self.assertEqual((p.s4_interval, p.y_on, p.x_s), (16384, 3, 1.5))

    def test_an_integer_beyond_the_bound_is_a_config_error(self):
        """Every integer parameter is at most 2**53, below the 64-bit
        unsigned integer the Rust tree core takes, so a value the Python
        core accepts never fails at the binding (at setup, or by dropping an
        observer summary block). It is rejected while the config is read, so
        every rank reports it at startup."""
        limit = cache_policy_module.INT_PARAM_LIMIT
        self.assertEqual(limit, 2**53)
        ints = [
            f.name
            for f in dataclasses.fields(CachePolicyParams)
            if f.type in (int, "int")
        ]
        self.assertIn("kv_pin_tokens_device", ints)
        for name in ints:
            for value in (limit + 1, 2**64):
                with (
                    self.subTest(name=name, value=value),
                    self.assertRaisesRegex(ValueError, rf"^{name} must be <= 2\*\*53 "),
                ):
                    load_cache_policy_params(f"{name}:{value}")
        # The bound itself, where no other limit applies.
        for name in (
            "snapshot_top_k",
            "evicted_cap",
            "state_pin_slots",
            "kv_pin_tokens_device",
            "kv_pin_tokens_host",
            "s4_interval",
        ):
            with self.subTest(name=name, value=limit):
                params = load_cache_policy_params(f"{name}:{limit}")
                self.assertEqual(getattr(params, name), limit)

    def test_a_float_that_is_not_finite_is_a_config_error(self):
        """Both config forms accept NaN and inf, and NaN passed
        the S4 range check (s4_burst:nan stopped S4 for good,
        s4_states_per_s:nan lifted its budget; pin_cost_bonus:inf broke the
        pinned states' order). No float field gives them a meaning, so every
        float field must be finite; a large finite value is accepted."""
        floats = [
            f.name
            for f in dataclasses.fields(CachePolicyParams)
            if f.type in (float, "float")
        ]
        self.assertIn("s4_burst", floats)
        for name in floats:
            for raw in (
                f"{name}:nan",
                f"{name}:inf",
                f"{name}:-inf",
                f'{{"{name}": NaN}}',
                f'{{"{name}": Infinity}}',
                f'{{"{name}": 1e400}}',
                f'{{"{name}": 1{"0" * 400}}}',
            ):
                with (
                    self.subTest(raw=raw[:40]),
                    self.assertRaisesRegex(
                        ValueError, rf"^{name} must be finite, got "
                    ),
                ):
                    load_cache_policy_params(raw)
        p = load_cache_policy_params("x_s:1e18,s4_burst:1e18,s4_states_per_s:1e18")
        self.assertEqual((p.x_s, p.s4_burst, p.s4_states_per_s), (1e18, 1e18, 1e18))

    def test_pin_cost_bonus_stays_within_the_cost_precision(self):
        """``pin_cost_bonus`` is added to state_cost priorities
        (seconds of prefill), so its float step is the resolution left to
        the pinned states' own order. The docstring suggested 1e18 (a 128 s
        step). It must now be below 2**40, where the step is 2**-13 s; the
        default 1e12 is below the bound."""
        import math

        self.assertEqual(cache_policy_module.PIN_COST_BONUS_LIMIT, 2.0**40)
        below = math.nextafter(2.0**40, 0.0)
        self.assertEqual(math.ulp(below), 2.0**-13)
        self.assertEqual(math.ulp(2.0**40), 2.0**-12)
        self.assertLess(CachePolicyParams().pin_cost_bonus, 2.0**40)
        for raw in (
            "pin_cost_bonus:1e12",
            f'{{"pin_cost_bonus": {below!r}}}',
            "pin_cost_bonus:0",
        ):
            with self.subTest(raw=raw):
                load_cache_policy_params(raw)
        for raw in (
            "pin_cost_bonus:1099511627776",
            "pin_cost_bonus:1.1e12",
            "pin_cost_bonus:1e18",
            '{"pin_cost_bonus": 1e300}',
        ):
            with (
                self.subTest(raw=raw),
                self.assertRaisesRegex(
                    ValueError, r"^pin_cost_bonus must be < 2\*\*40 "
                ),
            ):
                load_cache_policy_params(raw)
        self.assertNotIn(
            "1e18", CachePolicyParams.__doc__.split("Not ``pin_cost_bonus``")[1]
        )
        # Through the startup check, as every config error.
        saved = cache_policy_module._RUNTIME
        self.addCleanup(setattr, cache_policy_module, "_RUNTIME", saved)
        with patch.dict(os.environ, {}):
            _policy_env(
                {
                    "SGLANG_CACHE_POLICY_STATE_PIN": "1",
                    "SGLANG_CACHE_POLICY": "pin_cost_bonus:1e18",
                }
            )
            cache_policy_module._RUNTIME = None
            rt = get_cache_policy()
            self.assertEqual(
                _outcome(
                    lambda: rt.attach(_fake_tree_cache(_fake_core(POLICY_METHODS)))
                ),
                ("fail", "config", True),
            )

    def test_an_int_in_a_float_field_digests_as_the_float(self):
        """``x_s:900`` parsed as int 900 and {"x_s": 900.0} as
        900.0; the digests differed, so two ranks with equivalent configs
        stopped with "decision config differs". A float field now stores a
        float. A field of a type __post_init__ does not check is refused."""
        as_int = load_cache_policy_params("x_s:900,y_on:4,s4_burst:16")
        as_float = load_cache_policy_params(
            '{"x_s": 900.0, "y_on": 4.0, "s4_burst": 16.0}'
        )
        self.assertEqual(as_int.canonical_json(), as_float.canonical_json())
        self.assertEqual(as_int.digest(), CachePolicyParams().digest())
        for f in dataclasses.fields(CachePolicyParams):
            if f.type in (float, "float"):
                self.assertIs(type(getattr(as_int, f.name)), float, f.name)
        self.assertEqual(
            reset_cache_policy_for_test(True, raw_params="x_s:900").decision_digest(),
            reset_cache_policy_for_test(
                True, raw_params='{"x_s": 900.0}'
            ).decision_digest(),
        )
        self.assertEqual(
            _run_two_ranks(["x_s:900", '{"x_s": 900.0}']), {0: "ok", 1: "ok"}
        )
        for annotation in (bool, str, Optional[int]):
            with self.subTest(annotation=annotation):
                extended = dataclasses.make_dataclass(
                    "Extended",
                    [("extra", annotation, dataclasses.field(default=None))],
                    bases=(CachePolicyParams,),
                    frozen=True,
                )
                with self.assertRaisesRegex(
                    TypeError, r"CachePolicyParams\.extra: add a type check"
                ):
                    extended()

    def test_digest_covers_the_params(self):
        a = reset_cache_policy_for_test(True, raw_params="y_on:3").decision_digest()
        b = reset_cache_policy_for_test(True, raw_params="y_on:3").decision_digest()
        c = reset_cache_policy_for_test(True, raw_params="y_on:5").decision_digest()
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_the_digest_covers_the_cache_switches_on_and_off(self):
        """SGLANG_MAMBA_KEEP_FORK_STATES and
        SGLANG_HICACHE_GUARD_LOADED_SPAN change rank-replicated decisions,
        so they enter the digest with the policy on, and the digest an off
        rank offers (all zeros only while both are unset)."""
        names = ("SGLANG_MAMBA_KEEP_FORK_STATES", "SGLANG_HICACHE_GUARD_LOADED_SPAN")
        unset = {name: "0" for name in names}
        with patch.dict(os.environ, unset):
            on_default = reset_cache_policy_for_test(True).decision_digest()
            self.assertEqual(off_digest(), OFF_DIGEST)
        seen_on, seen_off = {on_default}, {OFF_DIGEST}
        for name in names:
            with self.subTest(name=name), patch.dict(os.environ, {**unset, name: "1"}):
                rt = reset_cache_policy_for_test(True)
                self.assertTrue(
                    rt.decision_config()["rules"][name[len("SGLANG_") :].lower()]
                )
                seen_on.add(rt.decision_digest())
                seen_off.add(off_digest())
        self.assertEqual(len(seen_on), 3)
        self.assertEqual(len(seen_off), 3)

    def test_ranks_that_disagree_on_the_cache_observer_stop_with_the_policy_on(
        self,
    ):
        """With the policy on, SGLANG_CACHE_OBS decides whether a release
        classifies the prompt tail it stamps into the tree, so it enters the
        decision digest: two ranks with S1 that disagree on it stop at
        startup. With the policy off it is not checked, as without the
        policy."""
        pin = {"SGLANG_CACHE_POLICY_STATE_PIN": "1"}
        pin_obs = {**pin, "SGLANG_CACHE_OBS": "1"}
        self.assertEqual(
            _run_two_ranks([(pin_obs, False), (pin, False)], _startup_worker),
            {0: "mismatch", 1: "mismatch"},
        )
        for env in (pin, pin_obs):
            with self.subTest(same=env):
                self.assertEqual(
                    _run_two_ranks([(env, False), (env, False)], _startup_worker),
                    {0: "on", 1: "on"},
                )
        self.assertEqual(
            _run_two_ranks(
                [({"SGLANG_CACHE_OBS": "1"}, False), ({}, False)], _startup_worker
            ),
            {0: "off", 1: "off"},
        )

    def test_off_ranks_that_disagree_on_a_cache_switch_stop(self):
        """Two ranks with the policy off, one with
        SGLANG_MAMBA_KEEP_FORK_STATES=1, stop at startup."""
        self.assertEqual(
            _run_two_ranks(
                [(False, {"SGLANG_MAMBA_KEEP_FORK_STATES": "1"}), (False, {})],
                _attach_worker,
            ),
            {0: "mismatch", 1: "mismatch"},
        )
        self.assertEqual(
            _run_two_ranks(
                [(True, {"SGLANG_HICACHE_GUARD_LOADED_SPAN": "1"}), (True, {})],
                _attach_worker,
            ),
            {0: "mismatch", 1: "mismatch"},
        )
        both = {"SGLANG_HICACHE_GUARD_LOADED_SPAN": "1"}
        self.assertEqual(
            _run_two_ranks([(False, both), (False, both)], _attach_worker),
            {0: "off", 1: "off"},
        )

    def test_every_tp_and_pp_rank_takes_part_in_the_check(self):
        """On a TP 2 x PP 2 server whose two stages read
        different configs, each TP group agrees inside, so a check over the
        TP group alone passed. Checked over the TP and the PP groups, every
        rank of the grid stops."""
        a, b = "gap_alpha:0.3", "gap_alpha:0.4"
        self.assertEqual(
            _run_two_ranks([a, a, b, b], _grid_worker),
            {0: "mismatch", 1: "mismatch", 2: "mismatch", 3: "mismatch"},
        )
        # One rank off the others: every rank stops, not only its groups.
        self.assertEqual(
            _run_two_ranks([a, a, a, b], _grid_worker),
            {0: "mismatch", 1: "mismatch", 2: "mismatch", 3: "mismatch"},
        )
        self.assertEqual(
            _run_two_ranks([a] * 4, _grid_worker),
            {0: "on", 1: "on", 2: "on", 3: "on"},
        )

    def test_a_rank_whose_tree_core_lacks_the_rules_stops_every_rank(self):
        """Whether the loaded TreeCore module
        has every method the requested rules call is a fact of each rank
        (each node loads its own module). It is checked before any call and
        a missing method is a startup failure that every rank reports after
        the agreement check: one rank with a stage-1 module stops both, and
        when both lack it both stop, for S1 and for S2/S4 without S1 or p
        (those passed startup and raised mid-serving at the first
        boundary state)."""
        fail_own = ("fail", "tree-core", True)
        fail_other = ("fail", "tree-core", False)
        s1 = {"state_pin": True}
        self.assertEqual(
            _run_two_ranks([("full", s1), ("stage1", s1)], _capability_worker),
            {0: (fail_other, [(True, False)]), 1: (fail_own, [])},
        )
        for rules in ({"boundary_kinds": frozenset("m")}, {"mid_states": True}):
            with self.subTest(rules=rules):
                self.assertEqual(
                    _run_two_ranks([("stage1", rules)] * 2, _capability_worker),
                    {0: (fail_own, []), 1: (fail_own, [])},
                )
        # Both have every method: on, and S1 is handed over once per rank.
        both = {"state_pin": True, "mid_states": True}
        on = ("on", [(True, False)])
        self.assertEqual(
            _run_two_ranks([("full", both)] * 2, _capability_worker), {0: on, 1: on}
        )

    def test_the_capability_check_covers_every_rule(self):
        """One up-front check of the tree-core methods each
        requested switch calls while serving. On one rank (no check across
        ranks) a missing method raises at once; a stats-only run on a core
        without the statistics stays off, and so does a PD decode server
        whatever is asked (it turns the rules off first)."""
        self.addCleanup(reset_cache_policy_for_test, False)
        rule_sets = {
            "S1": {"state_pin": True},
            "c": {"boundary_kinds": frozenset("c")},
            "m": {"boundary_kinds": frozenset("m")},
            "h": {"boundary_kinds": frozenset("h")},
            "p": {"boundary_kinds": frozenset("mp")},
            "S4": {"mid_states": True},
        }
        lacking = {
            "S1": "policy_pin_flags, policy_recompute_state_pins, policy_rule_counters, set_policy_rules",
            "c": "policy_mark_boundary, policy_pin_flags, policy_rule_counters",
            "m": "policy_mark_boundary, policy_pin_flags, policy_rule_counters",
            "h": "policy_mark_boundary, policy_pin_flags, policy_rule_counters",
            # Kind p comes with m, h or S4 and adds set_policy_rules.
            "p": "policy_mark_boundary, policy_pin_flags, policy_rule_counters, set_policy_rules",
            "S4": "policy_mark_boundary, policy_pin_flags, policy_rule_counters",
        }
        for name, rules in rule_sets.items():
            with self.subTest(rules=name):
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                with self.assertRaises(RuntimeError) as ctx:
                    rt.attach(_fake_tree_cache(_fake_core(STAGE1_METHODS)))
                self.assertIn("lacks methods the requested", str(ctx.exception))
                self.assertIn(
                    f"SimpleNamespace lacks {lacking[name]}.", str(ctx.exception)
                )
                self.assertFalse(rt.enabled)
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                with self.assertRaises(RuntimeError):
                    rt.attach(_fake_tree_cache(_fake_core(())))
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                self.assertTrue(rt.attach(_fake_tree_cache(_fake_core(POLICY_METHODS))))
                # A cache without a tree core stops a requested
                # rule (test_a_rule_that_cannot_act_stops_at_startup); a PD
                # decode server turns the rules off and asks for no method.
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                self.assertFalse(
                    rt.attach(SimpleNamespace(page_size=PAGE), pd_decode=True)
                )
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                self.assertTrue(
                    rt.attach(
                        _fake_tree_cache(_fake_core(CORE_METHODS_STATS)), pd_decode=True
                    )
                )
        # Stats only: a stage-1 module is enough; one without the statistics
        # (or with the dry run asked for and missing) stays off.
        rt = reset_cache_policy_for_test(True)
        self.assertTrue(rt.attach(_fake_tree_cache(_fake_core(CORE_METHODS_STATS))))
        rt = reset_cache_policy_for_test(True, dryrun_on=True)
        self.assertFalse(rt.attach(_fake_tree_cache(_fake_core(CORE_METHODS_STATS))))
        rt = reset_cache_policy_for_test(True)
        self.assertFalse(rt.attach(_fake_tree_cache(_fake_core(()))))
        # A setup method that is a stub after all is a tree-core failure.
        core = _fake_core(POLICY_METHODS)

        def stub(*args):
            raise NotImplementedError

        core.set_policy_rules = stub
        rt = reset_cache_policy_for_test(True, state_pin=True)
        with self.assertRaises(RuntimeError) as ctx:
            rt.attach(_fake_tree_cache(core))
        self.assertIn("lacks methods the requested", str(ctx.exception))

    def test_a_requested_kind_without_its_input_is_a_config_error(self):
        """One process: a requested S2/S4 kind on a tree
        without Mamba state, and kinds m and h whose role tokens do not
        resolve, stop at startup with the cause in this rank's error instead
        of turning off with a warning. The tokenizer read error (missing or
        unparsable file) reaches the error; the observer's own lookup stays
        best effort."""
        self.addCleanup(reset_cache_policy_for_test, False)
        no_mamba = SimpleNamespace(
            tree_core=_fake_core(POLICY_METHODS), page_size=PAGE, components={}
        )
        rule_sets = {
            "c": {"boundary_kinds": frozenset("c")},
            "m": {"boundary_kinds": frozenset("m")},
            "h": {"boundary_kinds": frozenset("h")},
            "S4": {"mid_states": True},
        }
        for name, rules in rule_sets.items():
            with self.subTest(rules=name):
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                with self.assertRaises(RuntimeError) as ctx:
                    rt.attach(no_mamba)
                msg = str(ctx.exception)
                self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
                self.assertIn("This rank: SGLANG_CACHE_POLICY_BOUNDARY_STATES", msg)
                self.assertIn("SimpleNamespace holds no Mamba state", msg)
                self.assertFalse(rt.enabled)
        # Kind p alone stops before the Mamba check.
        rt = reset_cache_policy_for_test(True, boundary_kinds=frozenset("p"))
        with self.assertRaises(RuntimeError) as ctx:
            rt.attach(no_mamba)
        self.assertIn(
            "This rank: SGLANG_CACHE_POLICY_BOUNDARY_STATES=p requested, but kind p",
            str(ctx.exception),
        )

        glm = {"<|user|>": USER, "<|observation|>": OBS}
        with tempfile.TemporaryDirectory() as tmp:

            def attach_mh(tokenizer, kinds="mh", **rules):
                model = os.path.join(tmp, f"model-{len(os.listdir(tmp))}")
                _write_model_dir(model, tokenizer)
                with _served_model(model):
                    rt = reset_cache_policy_for_test(
                        True, boundary_kinds=frozenset(kinds), **rules
                    )
                    tree_cache = _fake_tree_cache(_fake_core(POLICY_METHODS))
                    try:
                        return rt, model, rt.attach(tree_cache), None
                    except RuntimeError as e:
                        return rt, model, False, e

            for tokenizer, cause in (
                (None, "FileNotFoundError"),
                ("{", "JSONDecodeError"),
                ({"<|assistant|>": ASSIST}, None),
            ):
                with self.subTest(tokenizer=tokenizer):
                    rt, model, on, err = attach_mh(tokenizer)
                    self.assertFalse(on)
                    self.assertFalse(rt.enabled)
                    msg = str(err)
                    self.assertTrue(
                        msg.startswith("Cache policy startup failed on a rank"), msg
                    )
                    self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
                    self.assertIn(
                        "This rank: boundary kinds m and h need role tokens", msg
                    )
                    self.assertIn("set SGLANG_CACHE_POLICY_ROLE_TOKENS", msg)
                    if cause is None:
                        self.assertIn("tokenizer.json has no <|user|> token", msg)
                    else:
                        tokenizer_json = os.path.join(model, "tokenizer.json")
                        self.assertIn(f"cannot read {tokenizer_json}: {cause}", msg)
                        # The read error is chained to the startup error.
                        self.assertEqual(type(err.__cause__.__cause__).__name__, cause)
            # Resolved from tokenizer.json, given in the env, or not needed.
            rt, _, on, err = attach_mh(glm)
            self.assertEqual((on, err, rt.role_tokens), (True, None, ROLES))
            rt, _, on, err = attach_mh(None, role_tokens=(7,))
            self.assertEqual((on, err, rt.role_tokens), (True, None, (7,)))
            rt, _, on, err = attach_mh(None, kinds="c", mid_states=True)
            self.assertEqual((on, err), (True, None))
            # The observer's lookup still turns a missing file into {}.
            model = os.path.join(tmp, "observer")
            _write_model_dir(model, None)
            with _served_model(model):
                self.assertEqual(reset_cache_observer_for_test(True).special_ids(), {})
            reset_cache_observer_for_test(False)

    def test_a_requested_kind_without_its_input_stops_every_rank(self):
        """Two ranks: a rank whose tokenizer.json is missing
        stopped with "decision config differs" (its m and h were dropped and
        its own read error swallowed), and when it was missing on every rank
        the server served with m and h off. Now both cases stop every rank
        with the config failure, the failed rank with its own cause."""
        glm = {"<|user|>": USER, "<|observation|>": OBS}
        self.assertEqual(
            _run_two_ranks([glm, None], _role_token_worker),
            {0: ("fail", "config", False), 1: ("fail", "config", True)},
        )
        self.assertEqual(
            _run_two_ranks([None, None], _role_token_worker),
            {0: ("fail", "config", True), 1: ("fail", "config", True)},
        )
        self.assertEqual(
            _run_two_ranks([glm, glm], _role_token_worker), {0: "on", 1: "on"}
        )

    def test_a_rule_that_cannot_act_stops_at_startup(self):
        """One process: a requested rule on a cache without a
        tree core, on a disabled radix cache (`_checkpoint_into_tree` and
        insert return at once, so S2/S4 cut extends and publish nothing and
        S1 pins nothing), and S1 on a tree without Mamba state (as S2/S4
        on such a tree): without the check the first two would warn or say
        nothing and run with the rules inert, and the last would recompute
        an empty pin set every period. Each is a config failure with the
        cause in this rank's error; a stats-only run is unchanged."""
        self.addCleanup(reset_cache_policy_for_test, False)
        rule_sets = {
            "S1": {"state_pin": True},
            "c": {"boundary_kinds": frozenset("c")},
            "m": {"boundary_kinds": frozenset("m")},
            "h": {"boundary_kinds": frozenset("h")},
            "p": {"boundary_kinds": frozenset("p"), "mid_states": True},
            "S4": {"mid_states": True},
            "all": {
                "state_pin": True,
                "boundary_kinds": frozenset("cmhp"),
                "mid_states": True,
            },
        }
        causes = {
            "none": "SimpleNamespace keeps no tree core, which every rule acts on",
            "disabled": "the radix cache is disabled (--disable-radix-cache",
        }
        for name, rules in rule_sets.items():
            for kind, cause in causes.items():
                with self.subTest(rules=name, cache=kind):
                    rt = _reset_rt(True, role_tokens=ROLES, **rules)
                    outcome = _outcome(lambda: rt.attach(_cache_of(kind)))
                    self.assertEqual(outcome, ("fail", "config", True))
                    with self.assertRaises(RuntimeError) as ctx:
                        rt = _reset_rt(True, role_tokens=ROLES, **rules)
                        rt.attach(_cache_of(kind))
                    msg = str(ctx.exception)
                    self.assertIn(
                        f"This rank: {rt.requested_rules()} requested, but {cause}", msg
                    )
                    self.assertFalse(rt.enabled)
        # Stats only: off without a tree core, on over a disabled tree, as before.
        rt = reset_cache_policy_for_test(True)
        self.assertFalse(rt.attach(_cache_of("none")))
        rt = reset_cache_policy_for_test(True)
        self.assertTrue(rt.attach(_cache_of("disabled")))
        # S1 needs a Mamba state, alone or with other rules.
        for rules in (
            {"state_pin": True},
            {"state_pin": True, "boundary_kinds": frozenset("mp")},
        ):
            with self.subTest(rules=rules):
                rt = reset_cache_policy_for_test(True, **rules)
                with self.assertRaises(RuntimeError) as ctx:
                    rt.attach(_cache_of("no_mamba"))
                msg = str(ctx.exception)
                self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
                self.assertIn(
                    "This rank: SGLANG_CACHE_POLICY_STATE_PIN (S1) pins Mamba "
                    "states, but SimpleNamespace holds no Mamba state",
                    msg,
                )
                self.assertFalse(rt.enabled)
        # On the real caches of both cores: a tree with Mamba state starts
        # S1; the same tree disabled stops it.
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                cache, _, _ = _build(backend, hicache=False)
                rt = reset_cache_policy_for_test(True, state_pin=True)
                self.assertTrue(rt.attach(cache))
                cache, _, _ = _build(backend, hicache=False)
                cache.disable = True
                rt = reset_cache_policy_for_test(True, state_pin=True)
                self.assertEqual(
                    _outcome(lambda: rt.attach(cache)), ("fail", "config", True)
                )

    def test_s2_s4_without_chunked_prefill_stop_a_server_that_extends(self):
        """With chunked prefill off every extend is final, so
        S2/S4 never cut and never track a position inside the prompt; they
        ran inert for the life of the server with one warning at the first
        admission. The scheduler now attaches the policy after chunked
        prefill is set up, and a server that extends (normal or PD prefill)
        stops at startup. S1 alone needs no chunked prefill (kind p alone is
        a config error)."""
        self.addCleanup(reset_cache_policy_for_test, False)
        for name, rules in {
            "c": {"boundary_kinds": frozenset("c")},
            "m": {"boundary_kinds": frozenset("m")},
            "h": {"boundary_kinds": frozenset("h")},
            "S4": {"mid_states": True},
            "S1+m+p": {"state_pin": True, "boundary_kinds": frozenset("mp")},
            "no cut": {"boundary_kinds": frozenset("m"), "boundary_truncate": False},
        }.items():
            with self.subTest(rules=name):
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                with self.assertRaises(RuntimeError) as ctx:
                    rt.attach(_cache_of("tree"), chunked_prefill=False)
                msg = str(ctx.exception)
                self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
                self.assertIn("requested, but chunked prefill is off", msg)
                self.assertNotIn("STATE_PIN", msg.split("This rank: ")[1])
                self.assertFalse(rt.enabled)
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                self.assertTrue(rt.attach(_cache_of("tree"), chunked_prefill=True))
        rt = reset_cache_policy_for_test(True, state_pin=True)
        self.assertTrue(rt.attach(_cache_of("tree"), chunked_prefill=False))
        # Every rank stops (two ranks, both without chunked prefill), and a
        # rank that has it while the other does not stops too.
        s4 = {"mid_states": True}
        off = (s4, "tree", {"chunked_prefill": False})
        on = (s4, "tree", {"chunked_prefill": True})
        res = _run_two_ranks([off, off], _cannot_act_worker)
        self.assertEqual([res[r][0] for r in (0, 1)], [("fail", "config", True)] * 2)
        res = _run_two_ranks([on, off], _cannot_act_worker)
        self.assertEqual(
            [res[r][0] for r in (0, 1)],
            [("fail", "config", False), ("fail", "config", True)],
        )

    def test_kind_p_without_an_extra_state_stops_at_startup(self):
        """Kind p keeps the extra states of m, h and S4 out of
        the per-path state cap (only they are marked; c states are not), so
        p alone or with only c exempted nothing, and the startup checks
        treated it unevenly (it stopped on a disabled tree, started on a
        tree without Mamba state or without chunked prefill). p without m,
        h or S4 is now a config failure before the cache checks, on every
        role, PD decode included
        (test_a_pd_decode_server_turns_off_rules_it_never_runs); with one of
        them it starts."""
        self.addCleanup(reset_cache_policy_for_test, False)
        for name, rules in {
            "p": {"boundary_kinds": frozenset("p")},
            "c,p": {"boundary_kinds": frozenset("cp")},
            "S1+p": {"state_pin": True, "boundary_kinds": frozenset("p")},
        }.items():
            for kind in ("tree", "no_mamba", "disabled", "none"):
                with self.subTest(rules=name, cache=kind):
                    rt = _reset_rt(True, role_tokens=ROLES, **rules)
                    with self.assertRaises(RuntimeError) as ctx:
                        rt.attach(_cache_of(kind))
                    msg = str(ctx.exception)
                    self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
                    self.assertIn(
                        f"This rank: {rt.requested_rules()} requested, but kind p "
                        "keeps the extra states",
                        msg,
                    )
                    self.assertIn("request one of them or drop p", msg)
                    self.assertFalse(rt.enabled)
        for name, rules in {
            "m,p": {"boundary_kinds": frozenset("mp")},
            "h,p": {"boundary_kinds": frozenset("hp")},
            "p+S4": {"boundary_kinds": frozenset("p"), "mid_states": True},
            "c,p+S4": {"boundary_kinds": frozenset("cp"), "mid_states": True},
            "S1+m,p": {"state_pin": True, "boundary_kinds": frozenset("mp")},
        }.items():
            with self.subTest(starts=name):
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                self.assertTrue(rt.attach(_cache_of("tree")))
                self.assertIn("p", rt.boundary_kinds)
        # Every rank stops, also one whose own config would start.
        p_only = ({"boundary_kinds": frozenset("p")}, "tree", {})
        with_m = ({"boundary_kinds": frozenset("mp")}, "tree", {})
        res = _run_two_ranks([p_only, p_only], _cannot_act_worker)
        self.assertEqual([res[r][0] for r in (0, 1)], [("fail", "config", True)] * 2)
        res = _run_two_ranks([with_m, p_only], _cannot_act_worker)
        self.assertEqual(
            [res[r][0] for r in (0, 1)],
            [("fail", "config", False), ("fail", "config", True)],
        )
        # Read from the env as the server does (`get_cache_policy`).
        env = {"SGLANG_CACHE_POLICY_BOUNDARY_STATES": "p"}
        self.assertEqual(
            _run_two_ranks([(env, False), (env, False)], _startup_worker),
            {0: ("fail", "config", True), 1: ("fail", "config", True)},
        )

    def test_kind_c_without_the_cut_stops_at_startup(self):
        """Kind c publishes its state only by cutting the
        final extend at its branch point (`truncate_extend`, the only path
        that commits a c cut), so with SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE=0
        it changed nothing while the decision config and the requested rules
        named it. c with the cut forbidden is now a config failure on every
        role, PD decode included; m, h and S4 without the
        cut still start (they take positions an extend already crosses)."""
        self.addCleanup(reset_cache_policy_for_test, False)
        for name, rules in {
            "c": {"boundary_kinds": frozenset("c")},
            "c,m": {"boundary_kinds": frozenset("cm")},
            "c+S4": {"boundary_kinds": frozenset("c"), "mid_states": True},
            "all": {
                "state_pin": True,
                "boundary_kinds": frozenset("cmhp"),
                "mid_states": True,
            },
        }.items():
            with self.subTest(rules=name):
                rt = _reset_rt(
                    True, role_tokens=ROLES, boundary_truncate=False, **rules
                )
                with self.assertRaises(RuntimeError) as ctx:
                    rt.attach(_cache_of("tree"))
                msg = str(ctx.exception)
                self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
                self.assertIn(
                    f"This rank: {rt.requested_rules()} requested, but kind c "
                    "publishes its state only by cutting",
                    msg,
                )
                self.assertIn(
                    "SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE=0 forbids the cut", msg
                )
                self.assertFalse(rt.enabled)
                # With the cut allowed the same rules start.
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                self.assertTrue(rt.attach(_cache_of("tree")))
                self.assertTrue(rt.boundary_truncate)
        for name, rules in {
            "m": {"boundary_kinds": frozenset("m")},
            "h,p": {"boundary_kinds": frozenset("hp")},
            "S4": {"mid_states": True},
        }.items():
            with self.subTest(no_cut_starts=name):
                rt = _reset_rt(
                    True, role_tokens=ROLES, boundary_truncate=False, **rules
                )
                self.assertTrue(rt.attach(_cache_of("tree")))
                self.assertFalse(rt.boundary_truncate)
        # Read from the env as the server does (`get_cache_policy`), on two
        # ranks: both stop; with the cut allowed both start.
        no_cut = {
            "SGLANG_CACHE_POLICY_BOUNDARY_STATES": "c",
            "SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE": "0",
        }
        cut = {**no_cut, "SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE": "1"}
        self.assertEqual(
            _run_two_ranks([(no_cut, False), (no_cut, False)], _startup_worker),
            {0: ("fail", "config", True), 1: ("fail", "config", True)},
        )
        self.assertEqual(
            _run_two_ranks([(cut, False), (cut, False)], _startup_worker),
            {0: "on", 1: "on"},
        )

    def test_a_pd_decode_server_turns_off_rules_it_never_runs(self):
        """A PD decode server admits no request through the
        prefill adder (no `on_admit`, so no node gets a reuse count for S1)
        and extends no prompt (nothing for S2/S4 to cut or track), so no rule
        can act on it whatever its cache and chunked prefill. It turned the
        rules off only on some caches (no tree core, disabled tree, S2/S4
        without chunked prefill) and kept them on, inert and without a log
        line, on a decode radix cache with chunked prefill. Now it always
        turns every requested rule off with exactly one warning naming them
        and the reason, before every check that depends on the server, and
        turns off the statistics the rules turned on; statistics asked for
        with SGLANG_CACHE_POLICY_STATS stay on where a stats-only run would,
        but only with the cache observer (SGLANG_CACHE_OBS=1), their only
        output there; without it they go too, and the same line says so.

        Kind p without m, h or S4 and kind c without the cut
        contradict themselves in the env alone, whatever the
        role. Decode turned them off with the same warning, so one env got
        two verdicts (prefill stopped, decode started and logged a valid but
        inactive config). They now stop every decode rank too, before the
        downgrade, with no "off on this PD decode server" line."""
        self.addCleanup(reset_cache_policy_for_test, False)
        everything = {
            "state_pin": True,
            "boundary_kinds": frozenset("cmhp"),
            "mid_states": True,
        }
        logger_name = cache_policy_module.logger.name
        rule_sets = {
            "all": everything,
            "S1": {"state_pin": True},
        }
        # Combinations that stop every role, with the
        # cause each names.
        contradictions = {
            "p": ({"boundary_kinds": frozenset("p")}, "kind p keeps the extra states"),
            "c no cut": (
                {"boundary_kinds": frozenset("c"), "boundary_truncate": False},
                "kind c publishes its state only by cutting",
            ),
        }
        # Whether a stats-only run is on over each cache (as on any server).
        stats_only_on = {
            "none": False,
            "disabled": True,
            "tree": True,
            "no_mamba": True,
            "session": True,
        }
        for name, (rules, cause) in contradictions.items():
            for kind in stats_only_on:
                for chunked in (True, False):
                    for stats in (True, False):
                        with self.subTest(
                            stops=name, cache=kind, chunked=chunked, stats=stats
                        ):
                            applied = []
                            rt = _reset_rt(
                                stats, dryrun_on=True, role_tokens=ROLES, **rules
                            )
                            # assertLogs needs one record: the check is that no
                            # decode warning is among them.
                            with self.assertLogs(logger_name, level="DEBUG") as logs:
                                cache_policy_module.logger.debug("attach")
                                with self.assertRaises(RuntimeError) as ctx:
                                    rt.attach(
                                        _cache_of(kind, applied),
                                        pd_decode=True,
                                        chunked_prefill=chunked,
                                    )
                            msg = str(ctx.exception)
                            self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
                            self.assertIn(
                                f"This rank: {rt.requested_rules()} requested, but {cause}",
                                msg,
                            )
                            self.assertFalse(rt.enabled)
                            self.assertEqual(applied, [])
                            self.assertFalse(
                                [
                                    line
                                    for line in logs.output
                                    if "off on this PD decode server" in line
                                ],
                                logs.output,
                            )
        for name, rules in rule_sets.items():
            for kind, stats_on in stats_only_on.items():
                for chunked in (True, False):
                    for stats in (True, False):
                        with self.subTest(
                            rules=name, cache=kind, chunked=chunked, stats=stats
                        ):
                            applied = []
                            rt = _reset_rt(
                                stats, dryrun_on=True, role_tokens=ROLES, **rules
                            )
                            with self.assertLogs(logger_name, level="WARNING") as logs:
                                got = rt.attach(
                                    _cache_of(kind, applied),
                                    pd_decode=True,
                                    chunked_prefill=chunked,
                                )
                            on = stats and stats_on
                            self.assertEqual(got, on)
                            self.assertEqual(rt.enabled, on)
                            self.assertEqual(
                                (rt.state_pin, rt.boundary_kinds, rt.mid_states),
                                (False, frozenset(), False),
                            )
                            self.assertFalse(rt.rules_requested)
                            self.assertFalse(rt.boundary_states or rt.boundary_truncate)
                            # The statistics the rules turned on go with them.
                            self.assertEqual(
                                (rt.stats_on, rt.dryrun_on), (stats, stats)
                            )
                            self.assertEqual(cache_policy_module._STAMP_ON, stats)
                            off_lines = [
                                line
                                for line in logs.output
                                if "off on this PD decode server" in line
                            ]
                            self.assertEqual(len(off_lines), 1, logs.output)
                            line = off_lines[0]
                            self.assertIn(
                                "admits no request through the prefill adder", line
                            )
                            self.assertIn(
                                "statistics " + ("stay on" if stats else "off"), line
                            )
                            self.assertEqual(
                                "SGLANG_CACHE_POLICY_STATE_PIN (S1)" in line,
                                rules.get("state_pin", False),
                            )
                            if rules.get("boundary_kinds"):
                                kinds = ",".join(sorted(rules["boundary_kinds"]))
                                self.assertIn(
                                    f"SGLANG_CACHE_POLICY_BOUNDARY_STATES={kinds}", line
                                )
                            self.assertEqual(
                                "SGLANG_CACHE_POLICY_MID_STATES (S4)" in line,
                                rules.get("mid_states", False),
                            )
                            # S1 is never handed to the core.
                            self.assertEqual(applied, [])
        # Without the cache observer, the statistics' only output once no rule
        # runs, the requested statistics go with the rules, and the same one
        # line says why.
        for name, rules in rule_sets.items():
            for kind in stats_only_on:
                for stats in (True, False):
                    with self.subTest(
                        rules=name, cache=kind, stats=stats, observer=False
                    ):
                        applied = []
                        rt = _reset_rt(
                            stats, role_tokens=ROLES, observer_on=False, **rules
                        )
                        with self.assertLogs(logger_name, level="WARNING") as logs:
                            got = rt.attach(_cache_of(kind, applied), pd_decode=True)
                        self.assertFalse(got)
                        self.assertFalse(rt.enabled)
                        self.assertEqual((rt.stats_on, rt.dryrun_on), (False, False))
                        self.assertFalse(cache_policy_module._STAMP_ON)
                        off_lines = [
                            line
                            for line in logs.output
                            if "off on this PD decode server" in line
                        ]
                        self.assertEqual(len(off_lines), 1, logs.output)
                        line = off_lines[0]
                        self.assertIn("statistics off", line)
                        self.assertEqual(
                            "writes them only through the cache observer "
                            "(SGLANG_CACHE_OBS=1), which is not set" in line,
                            stats,
                        )
                        self.assertEqual(applied, [])
        # A stats-only decode server is unchanged: no warning, on over a tree.
        rt = reset_cache_policy_for_test(True)
        self.assertTrue(rt.attach(_cache_of("tree"), pd_decode=True))
        # The same rules on a server that extends still act or stop.
        rt = _reset_rt(True, role_tokens=ROLES, **everything)
        self.assertTrue(rt.attach(_cache_of("tree")))
        self.assertEqual(
            (rt.state_pin, rt.mid_states, rt.boundary_kinds),
            (True, True, frozenset("cmhp")),
        )
        # Two decode ranks over the default disabled cache and over a decode
        # radix cache: both on with SGLANG_CACHE_POLICY_STATS, both off
        # without it, rules off on each.
        for kind in ("disabled", "tree"):
            for stats in (True, False):
                with self.subTest(two_ranks=kind, stats=stats):
                    arg = ({**everything, "_stats": stats}, kind, {"pd_decode": True})
                    res = _run_two_ranks([arg, arg], _cannot_act_worker)
                    outcome = "on" if stats else "off"
                    self.assertEqual(
                        res, {r: (outcome, [], (False, "", False)) for r in (0, 1)}
                    )
        # Two decode ranks with a contradiction both stop, also one whose own
        # config would start (and turn its rules off).
        p_only = ({"boundary_kinds": frozenset("p")}, "disabled", {"pd_decode": True})
        no_cut = (contradictions["c no cut"][0], "tree", {"pd_decode": True})
        valid = (everything, "tree", {"pd_decode": True})
        res = _run_two_ranks([p_only, p_only], _cannot_act_worker)
        self.assertEqual([res[r][0] for r in (0, 1)], [("fail", "config", True)] * 2)
        res = _run_two_ranks([valid, no_cut], _cannot_act_worker)
        self.assertEqual(
            [res[r][0] for r in (0, 1)],
            [("fail", "config", False), ("fail", "config", True)],
        )

    def test_s1_with_the_session_radix_cache_stops_at_startup(self):
        """The session radix cache runs on the Python tree core
        only (the Rust core refuses session references and the registry
        falls back), and there both Mamba walks (device pass 1 and pass 2,
        host walk) take the base path when session references are on: a
        pinned state was evicted like any other while the pins, their DRAM
        backups and their counters went on. S1 with the session radix cache
        is now a config failure on every role but PD decode, which turns S1
        off (test_a_pd_decode_server_turns_off_rules_it_never_runs);
        S2/S4 and the statistics are unchanged."""
        self.addCleanup(reset_cache_policy_for_test, False)
        rt = reset_cache_policy_for_test(True, state_pin=True)
        with self.assertRaises(RuntimeError) as ctx:
            rt.attach(_cache_of("session"))
        msg = str(ctx.exception)
        self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
        self.assertIn(
            "This rank: SGLANG_CACHE_POLICY_STATE_PIN (S1) is not "
            "supported with --enable-session-radix-cache",
            msg,
        )
        self.assertFalse(rt.enabled)
        rt = _reset_rt(
            True, role_tokens=ROLES, boundary_kinds=frozenset("cmhp"), mid_states=True
        )
        self.assertTrue(rt.attach(_cache_of("session")))
        rt = reset_cache_policy_for_test(True)
        self.assertTrue(rt.attach(_cache_of("session")))
        # The flag as the Python tree core holds it (UnifiedRadixCache and
        # UnifiedTreeCore both carry it).
        cache, _, _ = _build("python", hicache=False)
        self.assertIs(cache.enable_session_radix_cache, False)
        self.assertIs(cache.tree_core.enable_session_radix_cache, False)
        cache.tree_core.enable_session_radix_cache = True
        rt = reset_cache_policy_for_test(True, state_pin=True)
        self.assertEqual(_outcome(lambda: rt.attach(cache)), ("fail", "config", True))
        # The Rust core cannot be built with session references at all.
        from sglang.srt.mem_cache.unified_cache.tree_core_registry import (
            _rust_fallback_reason,
        )

        self.assertEqual(
            _rust_fallback_reason(SimpleNamespace(enable_session_radix_cache=True)),
            "session-aware caching requires the Python TreeCore",
        )

    def test_each_tree_core_reports_its_policy_methods(self):
        """The cores' own report the check reads: the Python core and the
        Rust module built from this head have every method; the Rust adapter
        over a stage-1 module reports only what the module has, although the
        adapter defines every method; an interface subclass reports what it
        overrides, not the interface's stubs."""
        from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

        for backend in BACKENDS:
            with self.subTest(backend=backend):
                cache, _, _ = _build(backend, hicache=False)
                self.assertEqual(cache._tree_core_backend, backend)
                self.assertEqual(
                    tree_core_policy_methods(cache.tree_core), frozenset(POLICY_METHODS)
                )
        stale = RustUnifiedTreeCore.__new__(RustUnifiedTreeCore)
        stale._binding = _fake_core(STAGE1_METHODS)
        self.assertEqual(tree_core_policy_methods(stale), frozenset(STAGE1_METHODS))

        class Partial(UnifiedTreeCoreInterface):
            def set_policy_params(self, *args):
                pass

            def policy_pin_flags(self, node_id):
                return 0

        Partial.__abstractmethods__ = frozenset()
        self.assertEqual(
            tree_core_policy_methods(Partial()),
            frozenset({"set_policy_params", "policy_pin_flags"}),
        )
        self.assertEqual(
            tree_core_policy_methods(_fake_core(("set_policy_params",))),
            frozenset({"set_policy_params"}),
        )

    def test_a_rank_that_cannot_read_its_config_stops_every_rank(self):
        """A rank that cannot read its config (here a missing
        SGLANG_CACHE_POLICY=@file) or whose setup raises offers a failure to
        the check instead of raising before it, so the other rank raises the
        same error instead of waiting in the collective until the timeout."""
        good = {
            "SGLANG_CACHE_POLICY_STATS": "1",
            "SGLANG_CACHE_OBS": "1",
            "SGLANG_CACHE_POLICY": "@{dir}/params.json",
        }
        missing = {**good, "SGLANG_CACHE_POLICY": "@{dir}/missing.json"}
        self.assertEqual(
            _run_two_ranks([(good, False), (missing, False)], _startup_worker),
            {0: ("fail", "config", False), 1: ("fail", "config", True)},
        )
        self.assertEqual(
            _run_two_ranks([(good, False), (good, True)], _startup_worker),
            {0: ("fail", "setup", False), 1: ("fail", "setup", True)},
        )
        self.assertEqual(
            _run_two_ranks([(good, False), (good, False)], _startup_worker),
            {0: "on", 1: "on"},
        )
        # A float in an integer field is a config error that every rank
        # reports at startup (unchecked, every rank would start and raise
        # TypeError at the first admission).
        bad = {**good, "SGLANG_CACHE_POLICY": "s4_interval:32768.0"}
        self.assertEqual(
            _run_two_ranks([(bad, False), (bad, False)], _startup_worker),
            {0: ("fail", "config", True), 1: ("fail", "config", True)},
        )
        # So is NaN in a float field (unchecked, every rank would start, and
        # the S4 budget would limit nothing).
        nan = {**good, "SGLANG_CACHE_POLICY": "s4_states_per_s:nan"}
        self.assertEqual(
            _run_two_ranks([(nan, False), (nan, False)], _startup_worker),
            {0: ("fail", "config", True), 1: ("fail", "config", True)},
        )

    def test_a_config_that_cannot_be_read_is_held_until_attach(self):
        """One process: `get_cache_policy` does not raise for a
        config it cannot read; it returns an off runtime holding the failure,
        and `attach` raises it (alone, with no other rank to check).
        SGLANG_CACHE_POLICY is read whenever it is set, so a value that
        cannot be read stops the server also with the statistics off."""
        saved = cache_policy_module._RUNTIME
        self.addCleanup(setattr, cache_policy_module, "_RUNTIME", saved)
        cases = (
            {"SGLANG_CACHE_POLICY": "@/nonexistent/p.json"},
            {"SGLANG_CACHE_POLICY": "nope:1"},
            {"SGLANG_CACHE_POLICY": "x_s:abc"},
            {"SGLANG_CACHE_POLICY": "{not json"},
            {
                "SGLANG_CACHE_POLICY_STATS": "1",
                "SGLANG_CACHE_POLICY": "@/nonexistent/p.json",
            },
            {"SGLANG_CACHE_POLICY_STATS": "1", "SGLANG_CACHE_POLICY": "nope:1"},
            {"SGLANG_CACHE_POLICY_STATE_PIN": "maybe"},
            {"SGLANG_CACHE_POLICY_BOUNDARY_STATES": "x"},
            {
                "SGLANG_CACHE_POLICY_MID_STATES": "1",
                "SGLANG_CACHE_POLICY": "s4_interval:32768.0",
            },
            {
                "SGLANG_CACHE_POLICY_STATS": "1",
                "SGLANG_CACHE_POLICY": "s4_interval:true",
            },
            {
                "SGLANG_CACHE_POLICY_MID_STATES": "1",
                "SGLANG_CACHE_POLICY": "s4_burst:nan",
            },
            # Beyond the integer bound (2**64 overflows the Rust core).
            {
                "SGLANG_CACHE_POLICY_STATE_PIN": "1",
                "SGLANG_CACHE_POLICY": "state_pin_slots:18446744073709551616",
            },
        )
        for env in cases:
            with self.subTest(env=env), patch.dict(os.environ, {}):
                _policy_env(env)
                cache_policy_module._RUNTIME = None
                rt = get_cache_policy()
                self.assertFalse(rt.enabled)
                self.assertIsNotNone(rt.startup_failure)
                self.assertEqual(
                    _outcome(
                        lambda: rt.attach(_fake_tree_cache(_fake_core(POLICY_METHODS)))
                    ),
                    ("fail", "config", True),
                )
        # Every switch off: nothing to read, nothing fails, off as before.
        with patch.dict(os.environ, {}):
            _policy_env({})
            cache_policy_module._RUNTIME = None
            rt = get_cache_policy()
            self.assertIsNone(rt.startup_failure)
            self.assertFalse(rt.attach(_fake_tree_cache(_fake_core(()))))

    def test_ranks_on_different_tree_cores_stop_every_rank(self):
        """With the policy on, the decision digest names the tree core and
        its cache-policy ABI version: each node picks its core on its own
        (the Rust core falls back to the Python one when its module or
        toolchain is missing), and two cores, or two builds of one core, may
        decide differently, so ranks that differ in either stop the server
        with an error that names what differs."""
        self.assertEqual(
            _run_two_ranks({0: ("CoreA", 1), 1: ("CoreA", 1)}, _core_identity_worker),
            {0: ("on", None), 1: ("on", None)},
        )
        for name, other in (("backend", ("CoreB", 1)), ("abi", ("CoreA", 2))):
            with self.subTest(differs=name):
                self.assertEqual(
                    _run_two_ranks({0: ("CoreA", 1), 1: other}, _core_identity_worker),
                    {0: ("mismatch", True), 1: ("mismatch", True)},
                )

    def test_the_digest_names_the_real_tree_cores(self):
        """Each real core reports `CACHE_POLICY_ABI` (the Rust module exports
        the same value as the Python core's constant), the digest of a
        running policy holds the core's class and that version, and the two
        cores give different digests for the same env."""
        from sglang.srt.mem_cache.unified_cache import unified_tree_core

        self.addCleanup(reset_cache_policy_for_test, False)
        digests, abis = {}, {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = _rt()
                cache, _, _ = _build(backend)
                self.assertTrue(rt.attach(cache))
                identity = rt.decision_config()["tree_core"]
                self.assertEqual(identity["backend"], type(cache.tree_core).__name__)
                abis[backend] = identity["policy_abi"]
                self.assertEqual(abis[backend], unified_tree_core.CACHE_POLICY_ABI)
                digests[backend] = rt.decision_digest()
                # Another ABI version on the same core is another digest.
                with patch.object(
                    type(cache.tree_core), "policy_abi", lambda self: 10**6
                ):
                    self.assertNotEqual(rt.decision_digest(), digests[backend])
        if "rust" not in BACKENDS:
            self.skipTest(RUST_MISSING)
        from sglang.srt.mem_cache.rust_tree_core.extension import bindings

        self.assertEqual(bindings.CACHE_POLICY_ABI, unified_tree_core.CACHE_POLICY_ABI)
        self.assertNotEqual(digests["python"], digests["rust"])

    def test_a_recover_joiner_with_a_rule_stops_and_otherwise_logs_its_digest(self):
        """An elastic-EP recover joiner takes part in no startup check (its
        peers are already serving), so nothing can compare its config with
        theirs: with a rule on it stops with a config error that says to
        restart the whole server; otherwise it logs its digest once at INFO,
        and nothing when every switch is unset. A PD decode joiner turns the
        rules off as every decode server does."""
        self.addCleanup(reset_cache_policy_for_test, False)
        logger_name = cache_policy_module.logger.name
        for name, rules in {
            "S1": {"state_pin": True},
            "m": {"boundary_kinds": frozenset("m")},
            "S4": {"mid_states": True},
        }.items():
            with self.subTest(rules=name):
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                with self.assertRaises(RuntimeError) as ctx:
                    rt.attach(_cache_of("tree"), None, recover_joiner=True)
                msg = str(ctx.exception)
                self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
                self.assertIn("elastic-EP recover joiner", msg)
                self.assertIn("restart the whole server", msg)
                self.assertFalse(rt.enabled)
                # The same rules start on a rank that is not a joiner.
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                self.assertTrue(rt.attach(_cache_of("tree"), None))
                # A PD decode joiner turns them off and logs its digest.
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                with self.assertLogs(logger_name, level="INFO") as logs:
                    self.assertTrue(
                        rt.attach(
                            _cache_of("tree"), None, pd_decode=True, recover_joiner=True
                        )
                    )
                self.assertIn(
                    "recover joiner skips the startup", "\n".join(logs.output)
                )

        def joiner_lines(records):
            return [r for r in records if "recover joiner skips" in r.getMessage()]

        names = ("SGLANG_MAMBA_KEEP_FORK_STATES", "SGLANG_HICACHE_GUARD_LOADED_SPAN")
        unset = {name: "0" for name in names}
        # The digest line is INFO, never WARNING: with the statistics on, and
        # with the policy off but a cache switch outside it set.
        for name, stats, env in (
            ("stats only", True, unset),
            ("policy off, cache switch set", False, {**unset, names[0]: "1"}),
        ):
            with self.subTest(rules=name), patch.dict(os.environ, env):
                rt = reset_cache_policy_for_test(stats)
                with self.assertLogs(logger_name, level="DEBUG") as logs:
                    on = rt.attach(_cache_of("tree"), None, recover_joiner=True)
                self.assertEqual(on, stats)
                digest = rt.decision_digest() if stats else off_digest()
                self.assertNotEqual(digest, OFF_DIGEST)
                lines = joiner_lines(logs.records)
                self.assertEqual(len(lines), 1)
                self.assertEqual(lines[0].levelno, logging.INFO)
                self.assertIn(
                    f"decision digest is {digest[:16]}", lines[0].getMessage()
                )
                self.assertFalse(
                    [r for r in logs.records if r.levelno >= logging.WARNING]
                )
        # Every switch unset: the joiner logs nothing at all, as without the
        # policy (no warning, no digest line).
        with self.subTest(rules="nothing"), patch.dict(os.environ, unset):
            rt = reset_cache_policy_for_test(False)
            self.assertEqual(off_digest(), OFF_DIGEST)
            with self.assertNoLogs(logger_name, level="DEBUG"):
                self.assertFalse(
                    rt.attach(_cache_of("tree"), None, recover_joiner=True)
                )

    def test_a_switch_that_does_nothing_alone_stops_every_role(self):
        """A switch whose only reader is off stops the server at startup on
        every role, PD decode included, also when the policy is otherwise
        off: EXTRA_STATES_L3 without m, h or S4, ROLE_TOKENS without m or h,
        DRYRUN without the statistics, SGLANG_CACHE_POLICY_STATS=1 and
        DRYRUN without the cache observer (SGLANG_CACHE_OBS, their only
        output), BOUNDARY_TRUNCATE=0 without c, m, h or S4,
        SGLANG_CACHE_POLICY without the statistics or with a key whose
        readers (S1, S4, the dry run, the observer) are all off. With what it
        modifies set, it starts; with these switches unset nothing
        changes. SGLANG_CACHE_POLICY_STATS=1 with a rule and without the
        observer stops every role but PD decode, which turns the rules and
        the statistics off instead."""
        self.addCleanup(reset_cache_policy_for_test, False)
        # `_prepare` builds the observer from the env of a case.
        self.addCleanup(reset_cache_observer_for_test, False)
        obs = {"SGLANG_CACHE_OBS": "1"}
        stats = {"SGLANG_CACHE_POLICY_STATS": "1", **obs}
        # Keyed by the start of the error's detail.
        inert = {
            "SGLANG_CACHE_POLICY_EXTRA_STATES_L3": (
                {"SGLANG_CACHE_POLICY_EXTRA_STATES_L3": "1"},
                {
                    "SGLANG_CACHE_POLICY_EXTRA_STATES_L3": "1",
                    "SGLANG_CACHE_POLICY_BOUNDARY_STATES": "c",
                },
                {
                    "SGLANG_CACHE_POLICY_EXTRA_STATES_L3": "1",
                    "SGLANG_CACHE_POLICY_STATE_PIN": "1",
                },
            ),
            "SGLANG_CACHE_POLICY_ROLE_TOKENS": (
                {"SGLANG_CACHE_POLICY_ROLE_TOKENS": "7,8"},
                {
                    "SGLANG_CACHE_POLICY_ROLE_TOKENS": "7,8",
                    "SGLANG_CACHE_POLICY_MID_STATES": "1",
                },
            ),
            "SGLANG_CACHE_POLICY_DRYRUN": ({"SGLANG_CACHE_POLICY_DRYRUN": "1"},),
            # The statistics alone, and the dry run, write only through the
            # cache observer.
            "SGLANG_CACHE_POLICY_STATS=1 writes the statistics only through the cache observer (SGLANG_CACHE_OBS=1)": (
                {"SGLANG_CACHE_POLICY_STATS": "1"},
                {
                    "SGLANG_CACHE_POLICY_STATS": "1",
                    "SGLANG_CACHE_POLICY_DRYRUN": "1",
                    "SGLANG_CACHE_POLICY": "snapshot_top_k:64",
                },
            ),
            "SGLANG_CACHE_POLICY_DRYRUN=1 writes what the rules would do only through the cache observer (SGLANG_CACHE_OBS=1)": (
                {
                    "SGLANG_CACHE_POLICY_DRYRUN": "1",
                    "SGLANG_CACHE_POLICY_STATE_PIN": "1",
                },
                {
                    "SGLANG_CACHE_POLICY_DRYRUN": "1",
                    "SGLANG_CACHE_POLICY_MID_STATES": "1",
                },
            ),
            "SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE": (
                {"SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE": "0"},
                {
                    "SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE": "0",
                    "SGLANG_CACHE_POLICY_STATE_PIN": "1",
                },
            ),
            # Set with the statistics off: nothing reads any key, also an
            # empty object.
            "SGLANG_CACHE_POLICY sets the parameters": (
                {"SGLANG_CACHE_POLICY": "half_life_s:30"},
                {"SGLANG_CACHE_POLICY": "{}"},
            ),
            # S1 thresholds without S1 (the statistics on alone, or S4).
            "SGLANG_CACHE_POLICY sets pin_period_s, read only with SGLANG_CACHE_POLICY_STATE_PIN=1 (S1)": (
                {**stats, "SGLANG_CACHE_POLICY": "pin_period_s:2"},
                {
                    "SGLANG_CACHE_POLICY_MID_STATES": "1",
                    "SGLANG_CACHE_POLICY": "pin_period_s:2",
                },
            ),
            "SGLANG_CACHE_POLICY sets state_pin_slots, read only with SGLANG_CACHE_POLICY_STATE_PIN=1 (S1) or SGLANG_CACHE_POLICY_DRYRUN=1": (
                {**stats, "SGLANG_CACHE_POLICY": "state_pin_slots:512"},
            ),
            "SGLANG_CACHE_POLICY sets kv_pin_tokens_host, read only with SGLANG_CACHE_POLICY_DRYRUN=1": (
                {
                    "SGLANG_CACHE_POLICY_STATE_PIN": "1",
                    "SGLANG_CACHE_POLICY": "kv_pin_tokens_host:1",
                },
            ),
            # Keys only the observer reads, with a rule and no observer.
            "SGLANG_CACHE_POLICY sets gap_alpha, snapshot_top_k, read only with SGLANG_CACHE_OBS=1": (
                {
                    "SGLANG_CACHE_POLICY_STATE_PIN": "1",
                    "SGLANG_CACHE_POLICY": "gap_alpha:0.5,snapshot_top_k:8",
                },
            ),
            "SGLANG_CACHE_POLICY sets evicted_cap, read only with SGLANG_CACHE_OBS=1": (
                {
                    "SGLANG_CACHE_POLICY_MID_STATES": "1",
                    "SGLANG_CACHE_POLICY": "evicted_cap:100",
                },
            ),
            "SGLANG_CACHE_POLICY sets half_life_s, read only with SGLANG_CACHE_POLICY_STATE_PIN=1 (S1) or SGLANG_CACHE_OBS=1": (
                {
                    "SGLANG_CACHE_POLICY_MID_STATES": "1",
                    "SGLANG_CACHE_POLICY": "half_life_s:30",
                },
            ),
            "SGLANG_CACHE_POLICY sets s4_interval, read only with SGLANG_CACHE_POLICY_MID_STATES=1 (S4)": (
                {
                    "SGLANG_CACHE_POLICY_STATE_PIN": "1",
                    "SGLANG_CACHE_POLICY": "s4_interval:16384",
                },
                {
                    "SGLANG_CACHE_POLICY_BOUNDARY_STATES": "c",
                    "SGLANG_CACHE_POLICY": "s4_interval:16384",
                },
            ),
        }
        # (env, on: normal server, on: PD decode, which turns rules off and
        # keeps the statistics only with SGLANG_CACHE_POLICY_STATS=1 and
        # SGLANG_CACHE_OBS=1).
        works = (
            (
                {
                    "SGLANG_CACHE_POLICY_EXTRA_STATES_L3": "1",
                    "SGLANG_CACHE_POLICY_MID_STATES": "1",
                },
                True,
                False,
            ),
            (
                {
                    "SGLANG_CACHE_POLICY_EXTRA_STATES_L3": "1",
                    "SGLANG_CACHE_POLICY_BOUNDARY_STATES": "h",
                    "SGLANG_CACHE_POLICY_ROLE_TOKENS": "7,8",
                },
                True,
                False,
            ),
            (
                {
                    "SGLANG_CACHE_POLICY_ROLE_TOKENS": "7,8",
                    "SGLANG_CACHE_POLICY_BOUNDARY_STATES": "m",
                },
                True,
                False,
            ),
            (stats, True, True),
            ({**stats, "SGLANG_CACHE_POLICY_DRYRUN": "1"}, True, True),
            # STATS=1 with a rule and the observer: decode keeps the
            # statistics when it turns the rule off.
            ({**stats, "SGLANG_CACHE_POLICY_STATE_PIN": "1"}, True, True),
            (
                {
                    "SGLANG_CACHE_POLICY_DRYRUN": "1",
                    "SGLANG_CACHE_POLICY_STATE_PIN": "1",
                    **obs,
                },
                True,
                False,
            ),
            (
                {
                    "SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE": "0",
                    "SGLANG_CACHE_POLICY_MID_STATES": "1",
                },
                True,
                False,
            ),
            # Each SGLANG_CACHE_POLICY key with the switch that reads it.
            (
                {
                    **stats,
                    "SGLANG_CACHE_POLICY": "half_life_s:30,gap_alpha:0.5,snapshot_top_k:8,evicted_cap:100",
                },
                True,
                True,
            ),
            (
                {
                    "SGLANG_CACHE_POLICY_STATE_PIN": "1",
                    "SGLANG_CACHE_POLICY": "x_s:100,y_on:3,y_off:1,f_on:3,f_off:2,state_pin_slots:64,pin_period_s:2,pin_cost_bonus:1e6",
                },
                True,
                False,
            ),
            (
                {
                    **stats,
                    "SGLANG_CACHE_POLICY_DRYRUN": "1",
                    "SGLANG_CACHE_POLICY": "y_on:3,f_on:3,state_pin_slots:8,kv_pin_tokens_device:1,kv_pin_tokens_host:1,s2_min_fanout:3",
                },
                True,
                True,
            ),
            # S1 reads half_life_s without the observer.
            (
                {
                    "SGLANG_CACHE_POLICY_STATE_PIN": "1",
                    "SGLANG_CACHE_POLICY": "half_life_s:30",
                },
                True,
                False,
            ),
            (
                {
                    "SGLANG_CACHE_POLICY_MID_STATES": "1",
                    "SGLANG_CACHE_POLICY": "s4_interval:16384,s4_states_per_s:1,s4_burst:4",
                },
                True,
                False,
            ),
            # The default value, and nothing set: off, as without the policy.
            ({"SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE": "1"}, False, False),
            ({"SGLANG_CACHE_POLICY": ""}, False, False),
            ({}, False, False),
        )
        # SGLANG_CACHE_POLICY_STATS=1 with a rule and without the observer: the
        # rule turns the statistics on by itself, so the switch asks only for
        # the observer's output, which is off. It stops every role but PD
        # decode, which turns the rules and the statistics off with its one
        # warning (`test_a_pd_decode_server_turns_off_rules_it_never_runs`).
        stats_with_a_rule = (
            {"SGLANG_CACHE_POLICY_STATS": "1", "SGLANG_CACHE_POLICY_STATE_PIN": "1"},
            {"SGLANG_CACHE_POLICY_STATS": "1", "SGLANG_CACHE_POLICY_MID_STATES": "1"},
            {
                "SGLANG_CACHE_POLICY_STATS": "1",
                "SGLANG_CACHE_POLICY_BOUNDARY_STATES": "c",
            },
        )
        stats_inert = (
            "SGLANG_CACHE_POLICY_STATS=1 writes the statistics only through "
            "the cache observer (SGLANG_CACHE_OBS=1), which is not set"
        )

        def attach(env, decode):
            # A server with L3, which EXTRA_STATES_L3 writes to, and the
            # state_cost Mamba walk, which reads pin_cost_bonus.
            cache = _cache_of("tree")
            cache.enable_storage = True
            cache.components[MAMBA].state_cost = object()
            with patch.dict(os.environ):
                _policy_env(env)
                cache_policy_module._RUNTIME = None
                return get_cache_policy().attach(cache, None, pd_decode=decode)

        for decode in (False, True):
            for switch, envs_ in inert.items():
                for env in envs_:
                    with self.subTest(decode=decode, env=env):
                        with self.assertRaises(RuntimeError) as ctx:
                            attach(env, decode)
                        msg = str(ctx.exception)
                        self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
                        self.assertIn(f"This rank: {switch}", msg)
                        self.assertFalse(get_cache_policy().enabled)
            for env, on_normal, on_decode in works:
                with self.subTest(decode=decode, works=env):
                    self.assertEqual(
                        attach(env, decode), on_decode if decode else on_normal
                    )
            for env in stats_with_a_rule:
                with self.subTest(decode=decode, stats_with_a_rule=env):
                    if decode:
                        self.assertFalse(attach(env, decode))
                        rt = get_cache_policy()
                        self.assertFalse(rt.stats_on or rt.rules_requested)
                    else:
                        with self.assertRaises(RuntimeError) as ctx:
                            attach(env, decode)
                        msg = str(ctx.exception)
                        self.assertIn(f"This rank: {stats_inert}", msg)
                        self.assertFalse(get_cache_policy().enabled)
        # One rank with an inert switch stops the other too.
        self.assertEqual(
            _run_two_ranks(
                {0: ({}, False), 1: ({"SGLANG_CACHE_POLICY_DRYRUN": "1"}, False)},
                _startup_worker,
            ),
            {0: ("fail", "config", False), 1: ("fail", "config", True)},
        )

    def test_extra_states_l3_without_an_l3_writer_stops_at_startup(self):
        """SGLANG_CACHE_POLICY_EXTRA_STATES_L3=1 changes only what the L3
        writers (HiCache storage in cache or buffer mode, the external cache
        linker) send, so on a server with neither it stops at startup. With
        one of them it starts, a PD decode server turns the rules off
        instead, and without the switch the same server starts."""
        self.addCleanup(reset_cache_policy_for_test, False)
        for name, rules in {
            "m": {"boundary_kinds": frozenset("m")},
            "S4": {"mid_states": True},
        }.items():
            with self.subTest(rules=name, l3="none"):
                rt = _reset_rt(True, role_tokens=ROLES, extra_states_l3=True, **rules)
                with self.assertRaises(RuntimeError) as ctx:
                    rt.attach(_cache_of("tree"))
                msg = str(ctx.exception)
                self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
                self.assertIn(
                    "This rank: SGLANG_CACHE_POLICY_EXTRA_STATES_L3=1 writes", msg
                )
                self.assertIn("has no L3 writer", msg)
                self.assertFalse(rt.enabled)
            for l3 in ("storage", "linker"):
                with self.subTest(rules=name, l3=l3):
                    cache = _cache_of("tree")
                    if l3 == "storage":
                        cache.enable_storage = True
                    else:
                        cache.linker = object()
                    rt = _reset_rt(
                        True, role_tokens=ROLES, extra_states_l3=True, **rules
                    )
                    self.assertTrue(rt.attach(cache))
            with self.subTest(rules=name, l3="none", role="decode"):
                rt = _reset_rt(False, role_tokens=ROLES, extra_states_l3=True, **rules)
                self.assertFalse(rt.attach(_cache_of("tree"), pd_decode=True))
            with self.subTest(rules=name, l3="none", extra_states_l3=False):
                rt = _reset_rt(True, role_tokens=ROLES, **rules)
                self.assertTrue(rt.attach(_cache_of("tree")))
        # The real cache: without HiCache it has no storage; with the fake
        # HiCache of `_build` it has an L3 backend.
        for backend in BACKENDS:
            for hicache in (False, True):
                with self.subTest(backend=backend, hicache=hicache):
                    rt = _reset_rt(
                        True,
                        role_tokens=ROLES,
                        boundary_kinds=frozenset("h"),
                        extra_states_l3=True,
                    )
                    cache, _, _ = _build(backend, hicache=hicache)
                    if hicache:
                        self.assertTrue(rt.attach(cache))
                        continue
                    with self.assertRaises(RuntimeError) as ctx:
                        rt.attach(cache)
                    self.assertIn("has no L3 writer", str(ctx.exception))

    def test_pin_cost_bonus_without_state_cost_stops_at_startup(self):
        """S1 adds pin_cost_bonus to a pinned state's eviction priority only
        under --radix-eviction-policy state_cost; the default LRU Mamba walk
        never reads it, so S1 with the key stops at startup there. Under
        state_cost it starts, S1 without the key starts on the LRU walk, and
        a PD decode server turns S1 off instead."""
        self.addCleanup(reset_cache_policy_for_test, False)

        def s1(raw, stats=True):
            return reset_cache_policy_for_test(stats, raw_params=raw, state_pin=True)

        with self.subTest(walk="lru"):
            rt = s1("pin_cost_bonus:1e6")
            with self.assertRaises(RuntimeError) as ctx:
                rt.attach(_cache_of("tree"))
            msg = str(ctx.exception)
            self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
            self.assertIn("This rank: SGLANG_CACHE_POLICY sets pin_cost_bonus", msg)
            self.assertIn("--radix-eviction-policy state_cost", msg)
            self.assertFalse(rt.enabled)
        with self.subTest(walk="state_cost"):
            cache = _cache_of("tree")
            cache.components[MAMBA].state_cost = object()
            self.assertTrue(s1("pin_cost_bonus:1e6").attach(cache))
        with self.subTest(walk="lru", key="absent"):
            self.assertTrue(s1("x_s:100").attach(_cache_of("tree")))
        with self.subTest(walk="lru", role="decode"):
            rt = s1("pin_cost_bonus:1e6", stats=False)
            self.assertFalse(rt.attach(_cache_of("tree"), pd_decode=True))
        # The real cache's Mamba component under the default LRU walk.
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                cache, _, _ = _build(backend)
                self.assertIsNone(cache.components[MAMBA].state_cost)
                with self.assertRaises(RuntimeError) as ctx:
                    _rt(pin_cost_bonus=1e6).attach(cache)
                self.assertIn(
                    "This rank: SGLANG_CACHE_POLICY sets pin_cost_bonus",
                    str(ctx.exception),
                )

    def test_every_policy_parameter_names_what_reads_it(self):
        """The inert check of SGLANG_CACHE_POLICY knows what reads every
        `CachePolicyParams` field, so a new field cannot skip it."""
        self.assertEqual(
            set(PARAM_READERS), {f.name for f in dataclasses.fields(CachePolicyParams)}
        )
        for key, readers in PARAM_READERS.items():
            with self.subTest(key=key):
                self.assertTrue(readers)
                self.assertLessEqual(
                    set(readers), {"observer", "dryrun", "state_pin", "mid_states"}
                )

    def test_s1_with_buffer_mode_or_the_linker_stops_at_startup(self):
        """S1 promises a DRAM copy of each pinned GPU-only state, which HiCache
        buffer mode and the external cache linker never issue: S1 with
        either stops the server (PD decode turns S1 off instead). S2/S4
        with them still start."""
        self.addCleanup(reset_cache_policy_for_test, False)
        for attr, text in (
            ("buffer_pipeline", "HiCache buffer mode"),
            ("linker", "external cache linker"),
        ):
            with self.subTest(setup=attr):
                cache = _cache_of("tree")
                setattr(cache, attr, object())
                cache.cache_controller = object()
                rt = reset_cache_policy_for_test(True, state_pin=True)
                with self.assertRaises(RuntimeError) as ctx:
                    rt.attach(cache)
                msg = str(ctx.exception)
                self.assertIn("could not read its SGLANG_CACHE_POLICY", msg)
                self.assertIn(f"This rank: SGLANG_CACHE_POLICY_STATE_PIN (S1)", msg)
                self.assertIn(text, msg)
                rt = reset_cache_policy_for_test(False, state_pin=True)
                self.assertFalse(rt.attach(cache, pd_decode=True))
                rt = _reset_rt(True, role_tokens=ROLES, boundary_kinds=frozenset("m"))
                self.assertTrue(rt.attach(cache))
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                cache, _, _ = _build(backend)
                cache.buffer_pipeline = object()
                rt = _rt()
                with self.assertRaises(RuntimeError) as ctx:
                    rt.attach(cache)
                self.assertIn("HiCache buffer mode", str(ctx.exception))
                cache.buffer_pipeline = None

    def test_the_scheduler_checks_its_tp_and_pp_groups(self):
        """The scheduler hands `attach` its TP and PP CPU
        groups, and no group on an elastic-EP recover joiner (its groups'
        other ranks are already serving and run no startup collective)."""
        from sglang.srt.managers import scheduler as scheduler_module
        from sglang.srt.managers.scheduler import Scheduler

        tp, pp = object(), object()
        sched = SimpleNamespace(tp_cpu_group=tp, pp_group=SimpleNamespace(cpu_group=pp))
        cases = (
            # (is_ep_joiner, is_ep_scale_joiner, groups)
            (False, False, (tp, pp)),
            (True, True, (tp, pp)),
            (True, False, None),
        )
        for joiner, scale, expected in cases:
            with self.subTest(joiner=joiner, scale=scale):
                moe = SimpleNamespace(is_ep_joiner=joiner, is_ep_scale_joiner=scale)
                with patch.object(
                    scheduler_module, "get_exec", lambda: SimpleNamespace(moe=moe)
                ):
                    self.assertEqual(
                        Scheduler.cache_policy_agreement_groups(sched), expected
                    )
                    self.assertEqual(
                        scheduler_module.is_ep_recover_joiner(), expected is None
                    )
        # Attached once chunked prefill is set up, with the
        # server's role and whether chunked prefill is on.
        self.assertRegex(
            inspect.getsource(Scheduler.__init__),
            r"self\.init_chunked_prefill\(\)\n(\s*#[^\n]*\n)*"
            r"\s*get_cache_policy\(\)\.attach\(\s*self\.tree_cache,\s*"
            r"self\.cache_policy_agreement_groups\(\),\s*"
            r'pd_decode=get_disagg\(\)\.disaggregation_mode == "decode",\s*'
            r"chunked_prefill=self\.chunked_prefill_size is not None,\s*"
            r"recover_joiner=is_ep_recover_joiner\(\),\s*\)",
        )
        self.assertEqual(
            inspect.getsource(Scheduler.__init__).count("get_cache_policy().attach("), 1
        )


class TestRankPool(CustomTestCase):
    """The multi-rank harness itself. Runs after every other multi-rank case
    (class and method names keep that order under both unittest and
    pytest), and leaves the pool closed, so its pool restarts cost the file
    one start."""

    def test_a_rank_process_does_not_resolve_the_backends(self):
        """Importing this module in a rank process builds no cache and probes
        no Rust toolchain (`_Backends`); the test process resolved them in
        setUpModule."""
        self.assertEqual(
            _run_two_ranks({0: None, 1: None}, _backends_state_worker),
            {0: ("_Backends", None), 1: ("_Backends", None)},
        )
        self.assertIsNotNone(BACKENDS.resolved)

    def test_a_rank_process_that_dies_fails_the_case_at_once(self):
        """A rank process that died between cases is replaced before the
        next case. One that ends during a case without reporting (a crash,
        the OOM killer) fails that case within seconds, naming the rank and
        its exit code, not after the full case timeout."""
        self.assertEqual(
            _run_two_ranks({0: None, 1: None}, _exit_worker), {0: "ok", 1: "ok"}
        )
        _POOL.procs[1].terminate()
        _POOL.procs[1].join(timeout=10)
        self.assertEqual(
            _run_two_ranks({0: None, 1: None}, _exit_worker), {0: "ok", 1: "ok"}
        )
        t0 = time.monotonic()
        with self.assertRaises(AssertionError) as ctx:
            _run_two_ranks({0: None, 1: 3}, _exit_worker)
        self.assertLess(time.monotonic() - t0, 30)
        self.assertIn("rank process 1 died with exit code 3", str(ctx.exception))
        self.assertIsNone(_POOL)


class TestStatePins(CustomTestCase):
    """S1 on both tree cores."""

    def _two_states(self, backend, slots):
        """States at P (internal) and A (leaf); P is the hotter one; the
        Mamba LRU head is P."""
        rt = _rt(state_pin_slots=slots)
        cache, allocator, pool = _build(backend)
        self.assertTrue(rt.attach(cache))
        _intake(rt, 10.0)
        p = _finish(cache, allocator, pool, P).last_node
        a = _finish(cache, allocator, pool, A).last_node
        _ack_all(cache)
        for _ in range(3):
            _admit(cache, rt, PROBE)
        for _ in range(2):
            _admit(cache, rt, A + [5, 5, 5, 5])
        rt.tick(cache)
        return rt, cache, p, a

    def test_a_pinned_state_survives_the_walk_that_frees_an_unpinned_one(self):
        out = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                # Control: S1 off, the LRU head (P's internal state) goes.
                rt, cache, p, a = self._two_states(backend, slots=1)
                cache.tree_core.set_policy_rules(
                    False, False, 900.0, 2.0, 1.0, 2, 2, 1, 1e12
                )
                cache.evict(EvictParams(mamba_num=1))
                self.assertEqual(
                    (_state(cache, p)[0], _state(cache, a)[0]), (False, True)
                )
                # S1 on: P (value 5 x span 8) is pinned, A (2 x 8) is not.
                rt, cache, p, a = self._two_states(backend, slots=1)
                self.assertTrue(_pinned(cache, p))
                self.assertFalse(_pinned(cache, a))
                self.assertEqual(rt.last_pins[:4], (2, 1, 1, 0))
                cache.evict(EvictParams(mamba_num=1))
                self.assertEqual(
                    (_state(cache, p)[0], _state(cache, a)[0]), (True, False)
                )
                c = _counters(cache)
                self.assertEqual(c["pin_forced_evictions"], 0)
                self.assertEqual(c["pin_evicted_device"], 0)
                out[backend] = (c, _state(cache, p), _state(cache, a), rt.last_pins)
        _assert_parity(self, out)

    def test_an_all_pinned_pool_still_frees_lowest_value_first(self):
        out = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt, cache, p, a = self._two_states(backend, slots=2)
                self.assertTrue(_pinned(cache, p) and _pinned(cache, a))
                cache.evict(EvictParams(mamba_num=1))
                # No assert, no deadlock: A (the lower value) went.
                self.assertEqual(
                    (_state(cache, p)[0], _state(cache, a)[0]), (True, False)
                )
                c = _counters(cache)
                self.assertEqual(c["pin_forced_evictions"], 1)
                self.assertEqual(c["pin_evicted_device"], 1)
                # Again: now P goes too.
                cache.evict(EvictParams(mamba_num=1))
                self.assertFalse(_state(cache, p)[0])
                out[backend] = _counters(cache)
        _assert_parity(self, out)

    def test_the_host_walk_never_takes_a_host_locked_pinned_state(self):
        """P and A are pinned and both have DRAM copies. An
        L3 write holds P's host lock while device pressure tombstones P's GPU
        state, which puts P into the host LRU. Host pressure with only pinned
        states left takes A (pass 2) and must stop at the locked P; after the
        lock is gone, P is taken."""
        out = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt, cache, p, a = self._two_states(backend, slots=2)
                self.assertTrue(_pinned(cache, p) and _pinned(cache, a))
                self.assertEqual(
                    (_state(cache, p), _state(cache, a)), ((True, True), (True, True))
                )
                lock = cache.inc_host_lock_ref(p)
                cache.evict(EvictParams(mamba_num=1))  # A, the lower value
                cache.evict(EvictParams(mamba_num=1))  # P: host-only, locked
                self.assertEqual(
                    (_state(cache, p), _state(cache, a)), ((False, True), (False, True))
                )
                host_frees = []

                def drain(frees):
                    # The fake controller has no host pool: record and drop.
                    host_frees.append({int(ct): len(v) for ct, v in frees.items() if v})
                    frees.clear()

                cache._drain_host_frees = drain
                cache.evict_host(2, MAMBA)
                self.assertEqual(_state(cache, p), (False, True), "locked: kept")
                self.assertEqual(_counters(cache)["pin_forced_evictions"], 3)
                self.assertEqual(_counters(cache)["pin_evicted_host"], 1)
                cache.dec_host_lock_ref(p, lock.to_dec_params())
                cache.evict_host(1, MAMBA)
                # Taken: its state, or the whole node as a host leaf.
                if cache.tree_core.policy_pin_flags(p) is not None:
                    self.assertEqual(
                        _state(cache, p), (False, False), "unlocked: taken"
                    )
                self.assertEqual(_counters(cache)["pin_evicted_host"], 2)
                out[backend] = (_counters(cache), host_frees)
        _assert_parity(self, out)

    def test_a_pinned_gpu_only_state_gets_a_dram_copy(self):
        """The fork sequence of test_mamba_fork_state_backup.py: C's fork
        state lands on a node whose write-through is in flight, so it has no
        DRAM copy. Pinned, it is pending until the ack, then the next
        recompute backs it up (without SGLANG_MAMBA_KEEP_FORK_STATES)."""
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = _rt(f_on=2, f_off=2, y_on=1e9, y_off=1e9)
                cache, allocator, pool = _build(backend)
                rt.attach(cache)
                _intake(rt, 10.0)
                _finish(cache, allocator, pool, D)
                self.assertTrue(cache.ongoing_write_through)
                fork = _finish(cache, allocator, pool, C, tracked_len=len(P)).last_node
                self.assertEqual(_state(cache, fork), (True, False))
                # Two distinct continuations at the fork: pinned by fan-out.
                _admit(cache, rt, P + [7, 7, 7, 7])
                _admit(cache, rt, P + [8, 8, 8, 8])
                rt.tick(cache)
                self.assertTrue(_pinned(cache, fork))
                self.assertEqual(rt.counters["pin_host_pending"], 1)
                self.assertEqual(rt.counters["pin_host_backups"], 0)
                self.assertEqual(_state(cache, fork), (True, False))
                _ack_all(cache)
                self.assertEqual(_state(cache, fork), (True, False))
                _intake(rt, 20.0)  # past pin_period_s
                rt.tick(cache)
                self.assertEqual(rt.counters["pin_host_backups"], 1)
                self.assertEqual(_state(cache, fork), (True, True))
                self.assertEqual(rt.counters["pin_without_host"], 0)
                # Within the period nothing runs again.
                rt.tick(cache)
                self.assertEqual(_counters(cache)["pin_recomputes"], 2)

    def test_without_hicache_s1_pins_only_and_counts_no_missing_copy(self):
        """Without HiCache there is no DRAM tier: S1 pins on GPU only, says so
        once at startup, and does not count the pinned GPU-only states as
        copies that failed (`pin_without_host` stays for real failures)."""
        logger_name = cache_policy_module.logger.name
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = _rt(f_on=2, f_off=2, y_on=1e9, y_off=1e9)
                cache, allocator, pool = _build(backend, hicache=False)
                with self.assertLogs(logger_name, level="INFO") as logs:
                    self.assertTrue(rt.attach(cache))
                self.assertEqual(
                    sum("S1 pins states on GPU only" in line for line in logs.output), 1
                )
                _intake(rt, 10.0)
                _finish(cache, allocator, pool, D)
                fork = _finish(cache, allocator, pool, C, tracked_len=len(P)).last_node
                _admit(cache, rt, P + [7, 7, 7, 7])
                _admit(cache, rt, P + [8, 8, 8, 8])
                rt.tick(cache)
                self.assertTrue(_pinned(cache, fork))
                self.assertEqual(rt.counters["pin_without_host"], 0)
                self.assertEqual(rt.counters["pin_host_backups"], 0)
                # The gauge still reports the pinned state that has no copy.
                self.assertEqual(rt.rules_block()["pins"]["without_host_now"], 1)

    def test_the_path_cap_keeps_a_pinned_fork_state(self):
        """The path-cap case of test_mamba_fork_state_backup.py: cap 1 drops
        the single-child fork's GPU state when D's next turn inserts. S1
        keeps it (a fork, and pinned)."""
        for backend in BACKENDS:
            for state_pin, kept in ((False, False), (True, True)):
                with self.subTest(backend=backend, state_pin=state_pin):
                    rt = _rt(state_pin=state_pin, f_on=2, f_off=2, y_on=1e9, y_off=1e9)
                    cache, allocator, pool = _build(backend, cap=1)
                    rt.attach(cache)
                    _intake(rt, 10.0)
                    _finish(cache, allocator, pool, D)
                    fork = _finish(
                        cache, allocator, pool, C, tracked_len=len(P)
                    ).last_node
                    _ack_all(cache)
                    _admit(cache, rt, P + [7, 7, 7, 7])
                    _admit(cache, rt, P + [8, 8, 8, 8])
                    rt.tick(cache)
                    # The pinned state's DRAM copy holds a write-through lock
                    # until its ack, which alone would keep it from the cap.
                    _ack_all(cache)
                    _finish(cache, allocator, pool, D2)
                    _ack_all(cache)
                    self.assertEqual(_state(cache, fork)[0], kept)
                    if state_pin:
                        self.assertGreaterEqual(_counters(cache)["cap_exempt_skips"], 1)

    def test_hysteresis_and_budget_match_across_cores(self):
        out = {}
        for backend in BACKENDS:
            rt = _rt(state_pin_slots=1, half_life_s=10.0)
            cache, allocator, pool = _build(backend)
            rt.attach(cache)
            _intake(rt, 1.0)
            p = _finish(cache, allocator, pool, P).last_node
            a = _finish(cache, allocator, pool, A).last_node
            trace = []
            for _ in range(3):
                _admit(cache, rt, A + [5, 5, 5, 5])
            rt.tick(cache)  # P and A tie at 3 x 8: node id picks P
            trace.append((_pinned(cache, p), _pinned(cache, a), rt.last_pins))
            _intake(rt, 16.0)  # 1.06: P stays at y_off 1, A cannot join
            rt.tick(cache)
            trace.append((_pinned(cache, p), _pinned(cache, a), rt.last_pins))
            _intake(rt, 31.0)  # 0.375: unpinned
            rt.tick(cache)
            trace.append((_pinned(cache, p), _pinned(cache, a), rt.last_pins))
            out[backend] = trace
            self.assertEqual(
                trace,
                [
                    (True, False, (2, 1, 1, 0, 0)),
                    (True, False, (1, 1, 0, 0, 0)),
                    (False, False, (0, 0, 0, 1, 0)),
                ],
            )
        _assert_parity(self, out)


class TestReleaseTail(CustomTestCase):
    """The prompt-tail class a release stamps feeds only the cache
    observer's output."""

    # GLM chat tokens on the ids of the test prompts: A ends with an
    # observation (class 2), C with a user message (class 1).
    GLM_IDS = {
        "<|system|>": 1,
        "<|user|>": 3,
        "<|assistant|>": 7,
        "<|observation|>": 101,
        "<tool_call>": 5,
    }

    def setUp(self):
        self.addCleanup(reset_cache_policy_for_test, False)
        self.addCleanup(reset_cache_observer_for_test, False)

    def _releases(self, backend, observer_on, ids, reads, writer=False):
        """S1 (a rule, which runs without the observer) on a real cache, on
        a rank that writes the observer's lines or not (``writer``);
        tokenizer.json reads are counted in ``reads``. The attach and two
        releases (A, C) run inside the caller's log check. Returns the
        stamped classes."""
        obs = reset_cache_observer_for_test(observer_on)
        obs._writer = writer

        def read_special_ids():
            reads.append(1)
            return dict(ids)

        with patch.object(cache_observer_module, "read_special_ids", read_special_ids):
            # SGLANG_CACHE_POLICY_STATS unset: S1 turns the statistics on.
            rt = reset_cache_policy_for_test(
                False, observer_on=observer_on, state_pin=True
            )
            cache, allocator, pool = _build(backend)
            self.assertTrue(rt.attach(cache))
            self.assertEqual(len(reads), int(observer_on), "reads at startup")
            _intake(rt, 10.0)
            stamped = []
            for prompt in (A, C):
                req = _finish(cache, allocator, pool, prompt)
                rt.on_release(req)
                stamped.append(cache.tree_core.policy_stats_of(req.last_node)[8])
        return stamped

    def test_the_tail_is_classified_only_for_the_observer(self):
        """Observer off: a release reads no tokenizer.json, logs no CACHEOBS
        warning and stamps class 0. Observer on: every rank reads the chat
        tokens once at startup and never while serving, and stamps the
        prompt's class."""
        for backend in BACKENDS:
            for observer_on in (False, True):
                with self.subTest(backend=backend, observer=observer_on):
                    reads = []
                    with self.assertNoLogs(cache_observer_module.logger, "WARNING"):
                        stamped = self._releases(
                            backend, observer_on, self.GLM_IDS, reads
                        )
                    self.assertEqual(len(reads), int(observer_on))
                    self.assertEqual(stamped, [2, 1] if observer_on else [0, 0])

    def test_a_tokenizer_without_the_glm_tokens_warns_once(self):
        """With the observer on and a tokenizer without the GLM chat tokens,
        the CACHEOBS warning appears once (at startup), not per release, and
        only on the rank that writes the observer's lines: every rank reads
        the tokens, so a server with N ranks would log it N times."""
        for backend in BACKENDS:
            with self.subTest(backend=backend, writer=True):
                reads = []
                with self.assertLogs(cache_observer_module.logger, "WARNING") as logs:
                    stamped = self._releases(backend, True, {}, reads, writer=True)
                self.assertEqual(len(reads), 1)
                self.assertEqual(len(logs.records), 1, logs.output)
                self.assertIn("CACHEOBS prompt tail", logs.output[0])
                self.assertEqual(stamped, [0, 0])
            with self.subTest(backend=backend, writer=False):
                reads = []
                with self.assertNoLogs(cache_observer_module.logger, "WARNING"):
                    stamped = self._releases(backend, True, {}, reads)
                self.assertEqual(len(reads), 1)
                self.assertEqual(stamped, [0, 0])


def _selection_scheduler(cache, calls):
    """The batch selections of the PD prefill and PD decode loops on a bare
    scheduler: the real selection methods and `tick_cache_policy`, the
    steps around them recorded with the pin recompute count they saw."""
    from sglang.srt.disaggregation.decode import SchedulerDisaggregationDecodeMixin
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
    from sglang.srt.managers.schedule_batch import NextBatchPlan

    class _Selection(
        SchedulerDisaggregationPrefillMixin, SchedulerDisaggregationDecodeMixin
    ):
        pass

    def seen(step):
        calls.append((step, _counters(cache)["pin_recomputes"]))

    sched = _Selection.__new__(_Selection)
    sched.scheduler_stage_metrics = None
    sched.tree_cache = cache
    sched.process_pending_chunked_abort = lambda: None
    sched._process_hicache_events = lambda **kwargs: seen("hicache_events")
    sched.resolve_waiting_queue_bootstrap = lambda: None
    sched.process_prefill_chunk = lambda **kwargs: None
    sched.enable_hicache_storage = False

    def get_new_batch_prefill(running_batch):
        seen("prefill_admission")
        return NextBatchPlan(batch_to_run=None, running_batch=running_batch)

    def get_new_prebuilt_batch(running_batch):
        seen("decode_prebuilt")
        return None

    sched.get_new_batch_prefill = get_new_batch_prefill
    sched.get_new_prebuilt_batch = get_new_prebuilt_batch
    sched.dp_attn_adapter = SimpleNamespace(
        maybe_prepare_mlp_sync_batch=lambda batch: batch
    )
    return sched


class TestPinTickInEveryLoop(CustomTestCase):
    """S1's pin recompute runs in the batch selection
    of every scheduler loop, PD prefill and PD decode included, after the
    HiCache events and before admission. (A PD decode
    server never has S1 on, so its call returns at once.)"""

    def _cache(self, backend):
        rt = _rt(state_pin_slots=1)
        cache, allocator, pool = _build(backend)
        self.assertTrue(rt.attach(cache))
        _intake(rt, 10.0)
        p = _finish(cache, allocator, pool, P).last_node
        _finish(cache, allocator, pool, A)
        _ack_all(cache)
        for _ in range(3):
            _admit(cache, rt, PROBE)
        return cache, p

    def test_pd_prefill_and_decode_selection_recompute_the_pins(self):
        out = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                cache, p = self._cache(backend)
                calls = []
                sched = _selection_scheduler(cache, calls)
                running = SimpleNamespace(batch_is_full=True)
                sched.get_next_disagg_prefill_batch_to_run(running, None)
                self.assertEqual(
                    calls, [("hicache_events", 0), ("prefill_admission", 1)]
                )
                self.assertTrue(_pinned(cache, p))
                # The next step, within pin_period_s: nothing again.
                sched.get_next_disagg_prefill_batch_to_run(running, None)
                self.assertEqual(_counters(cache)["pin_recomputes"], 1)
                # The PD decode loop's selection ticks at the same place (a
                # runtime attached as a server that extends).
                cache, p = self._cache(backend)
                calls = []
                sched = _selection_scheduler(cache, calls)
                sched.get_next_disagg_decode_batch_to_run(
                    SimpleNamespace(is_empty=lambda: True)
                )
                self.assertEqual(calls, [("decode_prebuilt", 1)])
                self.assertTrue(_pinned(cache, p))
                out[backend] = _counters(cache)
                # On a PD decode server attach turns S1 off,
                # so its loop's tick is harmless: it recomputes nothing.
                rt = _rt(state_pin_slots=1)
                cache, _, _ = _build(backend)
                self.assertTrue(rt.attach(cache, pd_decode=True))
                self.assertFalse(rt.state_pin)
                calls = []
                sched = _selection_scheduler(cache, calls)
                sched.get_next_disagg_decode_batch_to_run(
                    SimpleNamespace(is_empty=lambda: True)
                )
                self.assertEqual(calls, [("decode_prebuilt", 0)])
        _assert_parity(self, out)

    def test_every_loop_ticks_after_the_hicache_events_and_before_admission(self):
        """The loops that select prefill batches inline (normal and overlap
        through get_next_batch_to_run, and PP PD prefill), read from their
        source: the tick follows the HiCache events and precedes the
        admission."""
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin

        for fn in (
            Scheduler.get_next_batch_to_run,
            SchedulerPPMixin.event_loop_pp_disagg_prefill,
        ):
            with self.subTest(fn=fn.__name__):
                src = inspect.getsource(fn)
                events = src.index("self._process_hicache_events(")
                tick = src.index("tick_cache_policy(self)")
                admission = src.index("self.get_new_batch_prefill(")
                self.assertLess(events, tick)
                self.assertLess(tick, admission)
                self.assertEqual(src.count("tick_cache_policy(self)"), 1)


def _pin_script(backend, mode):
    """A fixed sequence with states, forks, admissions, recomputations and
    eviction pressure; returns a dump of every cache decision."""
    reset_cache_observer_for_test(False)
    if mode == "off":
        rt = reset_cache_policy_for_test(False)
    elif mode == "stats":
        rt = reset_cache_policy_for_test(True)
    else:  # S1 on, but nothing can qualify
        rt = _rt(y_on=1e9, y_off=1e9, f_on=65535, f_off=65535)
    cache, allocator, pool = _build(backend, cap=1)
    rt.attach(cache)
    _intake(rt, 10.0)
    _finish(cache, allocator, pool, D)
    _finish(cache, allocator, pool, C, tracked_len=len(P))
    _ack_all(cache)
    for prompt in (P + [7, 7, 7, 7], P + [8, 8, 8, 8], D + [1, 1, 1, 1]):
        _admit(cache, rt, prompt)
    rt.tick(cache)
    _finish(cache, allocator, pool, D2)
    _ack_all(cache)
    probes = [D, C, D2, P, PROBE]
    dump = []

    def matches():
        return [
            (
                m.device_prefix_len,
                m.host_hit_length,
                m.full_kv_hit_length,
                m.mamba_branching_seqlen,
            )
            for m in (_match(cache, k) for k in probes)
        ]

    dump.append(matches())
    for _ in range(3):
        cache.evict(EvictParams(mamba_num=1))
        dump.append(matches())
    while cache.full_evictable_size() > 0:
        cache.evict(EvictParams(num_tokens=PAGE))
        dump.append((cache.full_evictable_size(), matches()))
    return dump


class TestOffIsIdentical(CustomTestCase):
    def test_off_stats_only_and_unqualified_pins_give_one_dump(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                off = _pin_script(backend, "off")
                self.assertEqual(off, _pin_script(backend, "stats"))
                self.assertEqual(off, _pin_script(backend, "pin-nothing"))


SYS, USER, ASSIST, OBS = 9001, 9002, 9003, 9004
ROLES = (USER, OBS)


class TestBoundaryPositions(CustomTestCase):
    def test_role_token_and_mid_positions_on_a_glm_shaped_prompt(self):
        # [gMASK] <sop> <|system|> tools... <|user|> msg <|assistant|> ... <|observation|> ...
        prompt = (
            [1, 2, SYS]
            + [5] * 40
            + [USER]
            + [6] * 20
            + [ASSIST]
            + [7] * 9
            + [OBS]
            + [8] * 30
            + [ASSIST]
        )
        first_user = prompt.index(USER)  # 43 -> 32
        last_obs = len(prompt) - 32  # the <|observation|> -> 64
        self.assertEqual(prompt[last_obs], OBS)
        self.assertEqual(structural_boundaries(prompt, ROLES, 16, {"h"}), ((32, "h"),))
        self.assertEqual(first_user // 16 * 16, 32)
        self.assertEqual(
            structural_boundaries(prompt, ROLES, 16, {"h", "m"}),
            ((32, "h"), (last_obs // 16 * 16, "m")),
        )
        # S4: every multiple of the interval (floored onto the grid); a
        # position named twice keeps h, then m.
        self.assertEqual(
            structural_boundaries(prompt, ROLES, 16, {"h", "m"}, mid_interval=32),
            ((32, "h"), (64, "m"), (96, "s")),
        )
        self.assertEqual(
            structural_boundaries(prompt, (), 16, (), mid_interval=40),
            ((32, "s"), (64, "s"), (96, "s")),
        )
        # array('q') prompts (the scheduler's) give the same.
        self.assertEqual(
            structural_boundaries(array("q", prompt), ROLES, 16, {"h", "m"}),
            structural_boundaries(prompt, ROLES, 16, {"h", "m"}),
        )
        # No user token, or one inside the first grid unit: nothing.
        self.assertEqual(
            structural_boundaries([1, 2, SYS] + [5] * 40, ROLES, 16, {"h", "m"}), ()
        )
        self.assertEqual(
            structural_boundaries([1, USER] + [5] * 40, ROLES, 16, {"h"}), ()
        )
        self.assertEqual(structural_boundaries([], ROLES, 16, {"h"}), ())

    def test_kinds_parse_strictly(self):
        from sglang.srt.mem_cache.cache_policy import parse_boundary_kinds

        self.assertEqual(parse_boundary_kinds("c,m,h"), frozenset("cmh"))
        self.assertEqual(parse_boundary_kinds(""), frozenset())
        self.assertRegex("c,m,h,p", r"^[A-Za-z0-9._,:-]{0,64}$")
        with self.assertRaises(ValueError):
            parse_boundary_kinds("c,x")

    def _rt(self, kinds="h", **kw):
        rt = _reset_rt(True, boundary_kinds=frozenset(kinds), role_tokens=ROLES, **kw)
        rt.enabled = True
        rt.s2_grid = 16
        return rt

    def test_a_non_final_extend_tracks_its_deepest_position_on_the_chunk_grid(self):
        rt = self._rt("hm")
        req = SimpleNamespace(rid="x", policy_bounds=((32, "h"), (96, "m")))
        self.assertEqual(rt.boundary_in_extend(req, 0, 200, 16), 96)
        self.assertEqual(rt.boundary_in_extend(req, 0, 90, 16), 32)
        self.assertIsNone(rt.boundary_in_extend(req, 32, 96, 16))  # not inside
        self.assertIsNone(rt.boundary_in_extend(req, 41, 90, 16))  # off the chunk grid
        self.assertTrue(rt.is_boundary(req, 96))
        self.assertFalse(rt.is_boundary(req, 64))
        self.assertEqual(rt.counters["s2_tracked_m"], 1)
        rt.boundary_states = False
        self.assertIsNone(
            rt.boundary_in_extend(
                SimpleNamespace(rid="y", policy_bounds=((32, "h"),)), 0, 200, 16
            )
        )
        self.assertFalse(
            rt.is_boundary(SimpleNamespace(rid="z", policy_bounds=((32, "h"),)), 32)
        )

    def test_kind_c_cuts_at_the_branch_point_first(self):
        rt = self._rt("ch")
        req = SimpleNamespace(
            rid="x", policy_bounds=((64, "h"),), mamba_branching_seqlen=48
        )
        cut = rt.truncate_extend(req, 16, 200, (None,), False)
        self.assertEqual(cut, S2Cut(32, 48, "c"))
        # A proposal records nothing; the commit picks and counts.
        self.assertIsNone(getattr(req, "policy_picked", None))
        self.assertEqual(rt.counters["s2_truncations_c"], 0)
        rt.commit_cut(req, cut)
        self.assertEqual(rt.counters["s2_truncations_c"], 1)
        self.assertEqual(req.policy_picked, {48: "c"})
        # The next extend starts at the branch point: h is next.
        self.assertEqual(
            rt.truncate_extend(req, 48, 200, (None,), False), S2Cut(16, 64, "h")
        )
        # Without kind c the branch point is not a cut.
        rt2 = self._rt("h")
        req2 = SimpleNamespace(rid="y", policy_bounds=(), mamba_branching_seqlen=48)
        self.assertIsNone(rt2.truncate_extend(req2, 16, 200, (None,), False))

    def test_s4_positions_follow_the_state_budget(self):
        rt = self._rt(
            "",
            mid_states=True,
            raw_params=json.dumps(
                {"s4_interval": 32, "s4_states_per_s": 0.5, "s4_burst": 1}
            ),
        )
        rt.clock = 10.0  # white box: no tree core behind this runtime
        rt._mark_boundary = lambda node_id: True
        req = SimpleNamespace(rid="x", policy_bounds=((32, "s"), (64, "s")))
        self.assertEqual(rt.boundary_in_extend(req, 0, 100, 16), 64)
        # Picking spends the one state of the bucket, before anything is
        # published, so another request of the same pass cannot take it
        # (the bucket never goes below zero).
        self.assertEqual(rt._s4_tokens, 0.0)
        other = SimpleNamespace(rid="y", policy_bounds=((32, "s"),))
        self.assertIsNone(rt.boundary_in_extend(other, 0, 100, 16))
        self.assertFalse(rt.is_boundary(other, 32))
        self.assertIsNone(rt.truncate_extend(other, 0, 100, (None,), False))
        self.assertGreaterEqual(rt.counters["s4_skipped_budget"], 1)
        rt.on_checkpoint_insert(req, None, 7, 64, existed=False)
        self.assertEqual(rt.counters["s2_published_s"], 1)
        self.assertEqual(rt._s4_tokens, 0.0)
        # A published position is no boundary again; 2 s
        # refill one.
        self.assertFalse(rt.is_boundary(req, 64))
        self.assertEqual(rt._s4_tokens, 0.0)
        rt.clock = 12.0
        self.assertEqual(rt.boundary_in_extend(other, 0, 100, 16), 32)
        self.assertEqual(rt._s4_tokens, 0.0)
        # A pick that publishes nothing gives its state back and is
        # forgotten: the state existed, or no slot was free.
        rt.on_checkpoint_insert(other, None, 8, 32, existed=True)
        self.assertEqual(rt.counters["s2_skipped_exists_s"], 1)
        self.assertEqual(rt._s4_tokens, 1.0)
        self.assertNotIn(32, other.policy_picked)
        third = SimpleNamespace(rid="z", policy_bounds=((32, "s"),))
        self.assertTrue(rt.is_boundary(third, 32))
        self.assertEqual(rt._s4_tokens, 0.0)
        rt.on_no_slot(third, 32)
        self.assertEqual(rt._s4_tokens, 1.0)
        self.assertNotIn(32, third.policy_picked)
        # The slot is asked for again (as mamba.py does: `_defers_checkpoint`
        # asks is_boundary, the no-slot exit calls on_no_slot): picked and
        # spent again, refunded again. Without a pick, nothing is refunded.
        self.assertTrue(rt.is_boundary(third, 32))
        self.assertEqual(rt._s4_tokens, 0.0)
        rt.on_no_slot(third, 32)
        rt.on_no_slot(third, 32)
        self.assertEqual(rt.counters["s2_skipped_no_slot"], 2)
        self.assertEqual(rt._s4_tokens, 1.0)
        # After a no-slot refund, a later checkpoint at the position spends
        # again, so finding the state present refunds that spend only (a
        # second refund of the first spend would raise the bucket to 2).
        rt.params = dataclasses.replace(rt.params, s4_burst=2.0)
        self.assertTrue(rt.is_boundary(third, 32))
        self.assertEqual(rt._s4_tokens, 0.0)
        rt.on_checkpoint_insert(third, None, 9, 32, existed=True)
        rt.on_checkpoint_insert(third, None, 9, 32, existed=True)
        self.assertEqual(rt._s4_tokens, 1.0)
        # A proposed cut spends nothing until it is committed.
        fourth = SimpleNamespace(rid="w", policy_bounds=((32, "s"),))
        cut = rt.truncate_extend(fourth, 0, 100, (None,), False)
        self.assertEqual(cut, S2Cut(32, 32, "s"))
        self.assertEqual(rt._s4_tokens, 1.0)
        self.assertIsNone(getattr(fourth, "policy_picked", None))
        rt.commit_cut(fourth, cut)
        self.assertEqual(rt._s4_tokens, 0.0)
        self.assertEqual(fourth.policy_picked, {32: "s"})
        self.assertEqual(rt.counters["s2_truncations_s"], 1)

    def test_every_no_slot_exit_refunds_the_picked_state(self):
        """A running request's checkpoint at an S4 position
        picks it (spending the state) in `_defers_checkpoint`, before the
        slot allocation. Every exit that then publishes nothing gives the
        state back and forgets the pick: the extra-buffer donate path, and
        the host-only, quantized and non-extra-buffer paths."""
        from sglang.srt.mem_cache.unified_cache.components.mamba import (
            MambaComponent,
        )

        rt = self._rt(
            "",
            mid_states=True,
            raw_params=json.dumps({"s4_interval": 32, "s4_burst": 1}),
        )
        rt.clock = 10.0
        cases = (
            # (exit, host-only, quantized, extra buffer)
            ("host_only_no_source", True, False, False),
            ("quantized_no_slot", False, True, True),
            ("extra_buffer_no_slot", False, False, True),
            ("copy_no_slot", False, False, False),
        )
        for name, host_only, quantized, extra in cases:
            with self.subTest(exit=name):
                rt._s4_clock = None  # a full bucket (1 state)
                rt.counters.clear()
                comp = SimpleNamespace(
                    cache=SimpleNamespace(
                        enable_mamba_extra_buffer=extra, is_swa_enabled=False
                    ),
                    checkpoints_level=2,
                    quantizes_checkpoints=quantized,
                    _mamba_host_only_checkpoint=lambda host_only=host_only: host_only,
                    _try_alloc_mamba_slot=lambda req: None,
                    _checkpoint_found_no_slot=MambaComponent._checkpoint_found_no_slot,
                )
                comp._defers_checkpoint = MethodType(
                    MambaComponent._defers_checkpoint, comp
                )
                req = SimpleNamespace(
                    rid=name,
                    policy_bounds=((32, "s"),),
                    bidir_prefix_len=-1,
                    shares_history=False,
                    mamba_branching_seqlen=None,
                    origin_input_ids=list(range(64)),
                    kv=SimpleNamespace(
                        mamba_last_track_seqlen=32,
                        mamba_pool_idx=torch.tensor([-1]),
                    ),
                )
                cache_len = MambaComponent.prepare_for_caching_req(
                    comp, req, SimpleNamespace(), 32, is_finished=False
                )
                self.assertEqual(cache_len, 0)
                self.assertEqual(rt._s4_tokens, 1.0)
                self.assertNotIn(32, req.policy_picked)
                self.assertEqual(rt.counters["s2_skipped_no_slot"], 1)

    def test_a_no_slot_exit_refunds_only_a_picked_position(self):
        """At checkpoint level 3, on a sliding-window tree
        or at the branching point, `_defers_checkpoint` publishes the
        checkpoint without asking `is_boundary`. When its position is a
        static S4 position that no rule picked and no slot is free, the
        no-slot exit picks nothing, spends nothing and counts nothing (it
        must not pick, spend and refund the state, nor count
        `s2_skipped_no_slot`). A position a cut picked is still refunded."""
        from sglang.srt.mem_cache.unified_cache.components.mamba import (
            MambaComponent,
        )

        rt = self._rt(
            "",
            mid_states=True,
            raw_params=json.dumps({"s4_interval": 32, "s4_burst": 1}),
        )
        rt.clock = 10.0
        cases = (
            # (case, checkpoint level, sliding window, branching seqlen, cut)
            ("level_3", 3, False, None, False),
            ("sliding_window", 2, True, None, False),
            ("branching_point", 2, False, 32, False),
            ("level_3_cut", 3, False, None, True),
        )
        for name, level, swa, branching, cut in cases:
            with self.subTest(case=name):
                rt._s4_clock = None
                self.assertTrue(rt._s4_budget_left())  # a full bucket (1 state)
                rt.counters.clear()
                picks = []
                pick = rt._pick
                comp = SimpleNamespace(
                    cache=SimpleNamespace(
                        enable_mamba_extra_buffer=False, is_swa_enabled=swa
                    ),
                    checkpoints_level=level,
                    quantizes_checkpoints=False,
                    _mamba_host_only_checkpoint=lambda: False,
                    _try_alloc_mamba_slot=lambda req: None,
                    _checkpoint_found_no_slot=MambaComponent._checkpoint_found_no_slot,
                )
                comp._defers_checkpoint = MethodType(
                    MambaComponent._defers_checkpoint, comp
                )
                req = SimpleNamespace(
                    rid=name,
                    policy_bounds=((32, "s"),),
                    bidir_prefix_len=-1,
                    shares_history=False,
                    mamba_branching_seqlen=branching,
                    origin_input_ids=list(range(64)),
                    kv=SimpleNamespace(
                        mamba_last_track_seqlen=32,
                        mamba_pool_idx=torch.tensor([-1]),
                    ),
                )
                if cut:
                    rt.commit_cut(req, S2Cut(32, 32, "s"))
                    self.assertEqual(rt._s4_tokens, 0.0)
                with patch.object(
                    rt, "_pick", side_effect=lambda *a: (picks.append(a), pick(*a))
                ):
                    cache_len = MambaComponent.prepare_for_caching_req(
                        comp, req, SimpleNamespace(), 32, is_finished=False
                    )
                self.assertEqual(cache_len, 0)
                self.assertEqual(picks, [])
                self.assertEqual(rt._s4_tokens, 1.0)
                self.assertFalse(getattr(req, "policy_picked", None))
                self.assertEqual(rt.counters["s2_skipped_no_slot"], int(cut))


class TestPublishedPositions(CustomTestCase):
    """On the runtime alone (no tree core)."""

    def _rt(self, burst=2.0):
        rt = reset_cache_policy_for_test(
            True,
            mid_states=True,
            raw_params=json.dumps(
                {"s4_interval": 32, "s4_states_per_s": 0.0, "s4_burst": burst}
            ),
        )
        rt.enabled = True
        rt.s2_grid = 16
        rt.clock = 10.0
        rt._mark_boundary = lambda node_id: True
        return rt

    def test_a_published_position_is_neither_forced_nor_refunded(self):
        """An S4 cut ends a chunk at 32 and its insert publishes the
        state. A later checkpoint that names 32 (none does today; see
        `test_a_published_s4_state_is_not_refunded_by_the_next_checkpoint`)
        is not forced past the base deferral, and neither the existing state
        nor a missing slot refunds the state the published one spent."""
        rt = self._rt()
        req = SimpleNamespace(rid="x", policy_bounds=((32, "s"),))
        rt.commit_cut(req, S2Cut(32, 32, "s"))
        self.assertEqual(rt._s4_tokens, 1.0)
        rt.on_checkpoint_insert(req, None, 7, 32, existed=False)
        self.assertEqual(rt.counters["s2_published_s"], 1)
        self.assertEqual(req.policy_picked, {})
        self.assertEqual(req.policy_published, {32})
        # The checkpoint at 32 again: deferred as without the policy.
        self.assertFalse(rt.is_boundary(req, 32))
        rt.on_no_slot(req, 32)
        rt.on_checkpoint_insert(req, None, 7, 32, existed=True)
        self.assertEqual(rt._s4_tokens, 1.0)
        self.assertEqual(rt.counters["s2_skipped_exists_s"], 0)
        self.assertEqual(rt.counters["s2_skipped_no_slot"], 0)
        self.assertFalse(rt.extra_state_pending(req, 32))
        # Picked again (a new cut there after a retraction whose state left):
        # spent again, and only that spend is refunded once.
        rt.commit_cut(req, S2Cut(32, 32, "s"))
        self.assertEqual(rt._s4_tokens, 0.0)
        self.assertTrue(rt.is_boundary(req, 32))
        rt.on_checkpoint_insert(req, None, 7, 32, existed=True)
        rt.on_checkpoint_insert(req, None, 7, 32, existed=True)
        self.assertEqual(rt._s4_tokens, 1.0)
        self.assertEqual(rt.counters["s2_skipped_exists_s"], 1)
        # Another request's position is its own.
        other = SimpleNamespace(rid="y", policy_bounds=((32, "s"),))
        self.assertTrue(rt.is_boundary(other, 32))
        self.assertEqual(rt._s4_tokens, 0.0)

    def test_a_budget_skip_counts_once_per_request_and_position(self):
        """Every admission attempt asks for the candidates again; an S4
        position dropped for the budget counts once per request and
        position, as the S2 skips count once per request and reason."""
        rt = self._rt(burst=1.0)
        rt._s4_tokens, rt._s4_clock = 0.0, rt.clock  # an empty bucket
        req = SimpleNamespace(rid="x", policy_bounds=((32, "s"), (64, "s")))
        for _ in range(5):
            self.assertIsNone(rt.truncate_extend(req, 0, 100, (None,), False))
            self.assertIsNone(rt.boundary_in_extend(req, 0, 100, 16))
        self.assertEqual(rt.counters["s4_skipped_budget"], 2)
        other = SimpleNamespace(rid="y", policy_bounds=((32, "s"),))
        rt.truncate_extend(other, 0, 100, (None,), False)
        rt.truncate_extend(other, 0, 100, (None,), False)
        self.assertEqual(rt.counters["s4_skipped_budget"], 3)


def _unfinished_checkpoint(
    cache, allocator, pool, prompt, computed, tracked, branch=None, before=None
):
    """A running PD prefill request whose extend covered prompt[:computed] and
    tracked a state at `tracked`, checkpointed into the tree (a non-final
    chunk); returns it for the final insert."""
    req = _new_req(prompt)
    acquire_rows(pool, pool.state, [req])
    req.output_ids = array("q")
    req.refresh_fill_ids()
    req.kv.kv_committed_len = computed
    req.kv.kv_allocated_len = computed
    req.kv.cache_protected_len = 0
    req.kv.mamba_last_track_seqlen = tracked
    pool.write((req.kv.req_pool_idx, slice(0, computed)), allocator.alloc(computed))
    req.last_node = cache.root_node_handle()
    req.lock = None
    req.extend_end = computed
    req.mamba_branching_seqlen = branch
    if before is not None:
        before(req)
    # What the adder leases for this checkpoint, priced before it runs.
    req.test_lease = cache.components[MAMBA].checkpoint_takes_state_slot(req)
    cache.checkpoint(req, up_to=computed)
    return req


def _finish_running(cache, allocator, pool, req):
    prompt = list(req.origin_input_ids)
    n = len(prompt)
    start = req.kv.kv_allocated_len
    pool.write((req.kv.req_pool_idx, slice(start, n)), allocator.alloc(n - start))
    req.kv.kv_committed_len = n
    req.kv.kv_allocated_len = n
    req.kv.mamba_last_track_seqlen = n
    req.extend_end = n
    req.finished_reason = FINISH_LENGTH(length=0)
    cache.checkpoint(req, up_to=n)
    cache.unlock(req.lock)
    cache.flush_pending_backups()  # the scheduler flushes after each batch
    req.lock = None
    return req


# A 32-token prompt whose user token sits at index 13: boundary 12 on the
# 4-token grid of the fixture.
S2_PROMPT = [1, 2, SYS] + list(range(500, 510)) + [USER] + list(range(600, 618))
S2_OTHER = S2_PROMPT[:13] + [USER] + list(range(700, 718))


class TestBoundaryStates(CustomTestCase):
    def _run(self, backend, kinds, mid=False, tracked=12, extra_l3=False, hicache=True):
        rt = _reset_rt(
            True,
            boundary_kinds=frozenset(kinds),
            role_tokens=ROLES,
            mid_states=mid,
            extra_states_l3=extra_l3,
            # s4_interval only with S4, which alone reads it.
            raw_params=json.dumps({"s4_interval": 8}) if mid else None,
        )
        cache, allocator, pool = _build(backend, hicache=hicache)
        self.assertTrue(rt.attach(cache))
        _intake(rt, 1.0)
        req = _unfinished_checkpoint(
            cache, allocator, pool, S2_PROMPT, computed=24, tracked=tracked
        )
        lease = req.test_lease
        mid_node = req.last_node
        _finish_running(cache, allocator, pool, req)
        other = _match(cache, S2_OTHER)
        full = _match(cache, S2_PROMPT)
        return rt, cache, mid_node, lease, other, full

    def test_a_non_final_checkpoint_at_a_boundary_is_published(self):
        out = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt, cache, mid, lease, other, full = self._run(backend, "h")
                self.assertTrue(lease, "the boundary checkpoint leases its slot")
                self.assertEqual(rt.counters["s2_published_h"], 1)
                flags = cache.tree_core.policy_pin_flags(mid)
                self.assertTrue(flags & PIN_BOUNDARY)
                self.assertEqual(
                    cache.tree_core.policy_stats_of(mid)[7], CLASS_POLICY_BOUNDARY
                )
                # A second session with the same system part restores the
                # boundary state instead of recomputing it.
                self.assertEqual(other.device_prefix_len + other.host_hit_length, 12)
                # The final insert still published the prompt end.
                self.assertEqual(full.device_prefix_len + full.host_hit_length, 32)
                # The extra state stays out of L3 by default (KV still goes).
                self.assertTrue(rt.skip_l3_state(cache.tree_core, mid))
                self.assertFalse(
                    rt.skip_l3_state(cache.tree_core, full.last_device_node)
                )
                out[backend] = (
                    other.full_kv_hit_length,
                    full.full_kv_hit_length,
                    rt.counters["s2_published_h"],
                )
        _assert_parity(self, out)

    def _l3_pools(self, cache, node_id):
        """The pools `write_backup_storage` sends for ``node_id`` to a fake
        storage controller."""
        sent = []

        class _Controller:
            def write_storage(
                self, host, token_ids, hashes, prefix_keys, extra_pools=None
            ):
                sent.append(
                    sorted(
                        str(getattr(x.name, "value", x.name))
                        for x in (extra_pools or [])
                    )
                )
                return len(sent)

        _ack_all(cache)
        cache.enable_storage = True
        cache.cache_controller = _Controller()
        cache.hicache_storage_pass_prefix_keys = False
        # The fixture stubs the instance's L3 write; call the real one.
        type(cache).write_backup_storage(cache, node_id)
        for op in list(cache.ongoing_backup):
            nid, lock = cache.ongoing_backup.pop(op)
            cache.dec_host_lock_ref(nid, lock)
        self.assertEqual(len(sent), 1)
        return sent[0]

    def test_extra_states_stay_out_of_l3_unless_asked(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt, cache, mid, _, _, full = self._run(backend, "h")
                self.assertNotIn("mamba", self._l3_pools(cache, mid))
                self.assertEqual(rt.counters["l3_state_skipped"], 1)
                rt, cache, mid, _, _, _ = self._run(backend, "h", extra_l3=True)
                self.assertFalse(rt.skip_l3_state(cache.tree_core, mid))
                self.assertIn("mamba", self._l3_pools(cache, mid))

    def test_the_mark_leaves_with_the_state(self):
        """Once the extra state is gone from GPU and DRAM,
        its node is no longer marked, so a later state there (a fork) goes
        to L3 and under the path cap as an ordinary one."""
        out = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt, cache, mid, _, _, _ = self._run(backend, "h", hicache=False)
                self.assertTrue(cache.tree_core.policy_pin_flags(mid) & PIN_BOUNDARY)
                self.assertTrue(rt.skip_l3_state(cache.tree_core, mid))
                cache.evict(EvictParams(mamba_num=1))  # the LRU state: mid's
                self.assertIsNone(
                    cache.tree_core.get_component_device_value(mid, MAMBA)
                )
                self.assertEqual(cache.tree_core.policy_pin_flags(mid), 0)
                self.assertNotEqual(
                    cache.tree_core.policy_stats_of(mid)[7], CLASS_POLICY_BOUNDARY
                )
                self.assertFalse(rt.skip_l3_state(cache.tree_core, mid))
                out[backend] = cache.tree_core.policy_stats_of(mid)[7]
        _assert_parity(self, out)

    def test_buffer_mode_leaves_the_extra_state_out_of_l3(self):
        """Buffer-mode HiCache writes a node pool by pool;
        the Mamba write of an extra state is not queued, and one queued
        before the node was marked is dropped at launch. KV still goes."""
        for backend in BACKENDS:
            for extra_l3 in (False, True):
                with self.subTest(backend=backend, extra_l3=extra_l3):
                    rt, cache, mid, _, _, _ = self._run(backend, "h", extra_l3=extra_l3)
                    pipeline = self._buffer_pipeline(cache, mid)
                    pipeline.enqueue_backup_intent(mid)
                    queued = [i.pool for i in pipeline.pending_write_queue]
                    if extra_l3:
                        self.assertEqual(queued, [PoolName.KV, PoolName.MAMBA])
                        continue
                    self.assertEqual(queued, [PoolName.KV])
                    self.assertEqual(rt.counters["l3_state_skipped"], 1)
                    # Queued before the mark (the insert queues, then marks).
                    pipeline.pending_write_queue = deque(
                        [
                            _UnifiedBackupIntent(
                                snapshot=self._snapshot(mid),
                                pool=PoolName.MAMBA,
                                keys=["k"],
                            )
                        ]
                    )
                    pipeline.inflight_backup_pools = {mid: {PoolName.MAMBA}}
                    pipeline._launch_transfers = MagicMock(
                        side_effect=AssertionError("launched")
                    )
                    pipeline.flush_pending_writes()
                    self.assertFalse(pipeline.pending_write_queue)
                    self.assertFalse(pipeline.inflight_backup_pools.get(mid))
                    # The same node's state: counted once.
                    self.assertEqual(rt.counters["l3_state_skipped"], 1)

    def test_each_left_out_state_is_counted_once(self):
        """Buffer mode asks again at every hit that queues the
        node (a state left out is never believed stored), and at launch for an
        intent queued before the mark; l3_state_skipped counts the node once,
        as the cache-mode write and the linker do."""
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt, cache, mid, _, _, _ = self._run(backend, "h")
                pipeline = self._buffer_pipeline(cache, mid)
                for _ in range(3):  # three hits, each its own insert walk
                    pipeline.pending_write_queue.clear()
                    pipeline.inflight_backup_pools = {}
                    pipeline.enqueue_backup_intent(mid)
                    self.assertEqual(
                        [i.pool for i in pipeline.pending_write_queue], [PoolName.KV]
                    )
                pipeline.pending_write_queue = deque(
                    [
                        _UnifiedBackupIntent(
                            snapshot=self._snapshot(mid),
                            pool=PoolName.MAMBA,
                            keys=["k"],
                        )
                    ]
                )
                pipeline.inflight_backup_pools = {mid: {PoolName.MAMBA}}
                pipeline._launch_transfers = MagicMock(
                    side_effect=AssertionError("launched")
                )
                pipeline.flush_pending_writes()
                self.assertFalse(pipeline.pending_write_queue)
                self.assertEqual(rt.counters["l3_state_skipped"], 1)
                # The cache-mode write of the same node does not count it again.
                self.assertNotIn("mamba", self._l3_pools(cache, mid))
                self.assertEqual(rt.counters["l3_state_skipped"], 1)

    def test_the_count_once_set_drops_unmarked_nodes(self):
        """The set behind the count holds about the marked
        nodes. When it reaches its bound, nodes whose mark is gone are
        dropped, so a later extra state there counts again; a still-marked
        node is not counted twice."""
        self.addCleanup(reset_cache_policy_for_test, False)
        rt = _reset_rt(True, boundary_kinds=frozenset("h"), role_tokens=ROLES)
        rt.enabled = True
        flags = {1: PIN_BOUNDARY, 2: PIN_BOUNDARY, 3: PIN_BOUNDARY}
        core = SimpleNamespace(policy_pin_flags=flags.get)
        rt._l3_skipped_prune_at = 2
        self.assertTrue(rt.skip_l3_state(core, 1))
        self.assertTrue(rt.skip_l3_state(core, 1))
        self.assertTrue(rt.skip_l3_state(core, 2))
        self.assertEqual(rt.counters["l3_state_skipped"], 2)
        flags[1] = 0  # node 1's extra state left
        self.assertFalse(rt.skip_l3_state(core, 1))
        self.assertTrue(rt.skip_l3_state(core, 3))  # prunes 1, keeps 2
        self.assertEqual(rt._l3_skipped_nodes, {2, 3})
        flags[1] = PIN_BOUNDARY  # a new extra state at node 1
        self.assertTrue(rt.skip_l3_state(core, 1))
        self.assertTrue(rt.skip_l3_state(core, 2))
        self.assertEqual(rt.counters["l3_state_skipped"], 4)

    @staticmethod
    def _snapshot(node_id):
        return SimpleNamespace(
            node_id=node_id,
            key=list(range(12)),
            parent_node_id=None,
            parent_is_root=True,
            parent_last_hash=None,
        )

    def _buffer_pipeline(self, cache, node_id):
        """A pipeline over the real tree's marks; the rest stubbed."""
        tree_core = SimpleNamespace(
            snapshot_buffer_backup=lambda nid, pass_prefix_keys: self._snapshot(nid),
            policy_pin_flags=cache.tree_core.policy_pin_flags,
        )
        pipeline = BufferModePipeline.__new__(BufferModePipeline)
        pipeline._cache = SimpleNamespace(
            tree_core=tree_core,
            enable_storage=True,
            page_size=PAGE,
            hicache_storage_pass_prefix_keys=False,
            enable_storage_metrics=False,
            cache_controller=SimpleNamespace(
                mem_pool_host=SimpleNamespace(size=1024),
                prefetch_tokens_occupied=0,
                start_writing=lambda: None,
            ),
        )
        pipeline._walk_admitted = None
        pipeline.inflight_backup_pools = {}
        pipeline._queued_span_refs = {}
        pipeline.write_backlog_tokens_ = 0
        pipeline.write_backlog_cap = 1 << 30
        pipeline.write_staged_tokens_ = 0
        pipeline.pending_write_queue = deque()
        pipeline._write_intents = lambda snapshot: [
            (PoolName.KV, ["k1", "k2", "k3"]),
            (PoolName.MAMBA, ["k3"]),
        ]
        pipeline._backup_parent_covered = lambda state, nid: True
        pipeline._backup_oversize = lambda *args: False
        pipeline._retain_queued_span = lambda intent: None
        pipeline._release_queued_span = lambda intent: None
        pipeline._refresh_pending_backup_intents = lambda: {node_id: None}
        return pipeline

    def test_the_linker_leaves_the_extra_state_out_of_l3(self):
        """The external linker offloads during the insert,
        before the node is marked; the checkpoint's end names the node then,
        and the mark names it afterwards. KV still goes."""
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt, cache, mid, _, _, full = self._run(backend, "h")
                end = full.last_device_node
                sent = []
                marks = {"on": True}

                def pin_flags(node_id):
                    return (
                        cache.tree_core.policy_pin_flags(node_id) if marks["on"] else 0
                    )

                wrapper = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
                wrapper.cache = SimpleNamespace(
                    tree_core=SimpleNamespace(
                        build_external_linker_offload_transfers=lambda nid: [
                            PoolTransfer(name=PoolName.KV, keys=["k"]),
                            PoolTransfer(name=PoolName.MAMBA, keys=["k"]),
                        ],
                        policy_pin_flags=pin_flags,
                        collect_path_info=cache.tree_core.collect_path_info,
                    )
                )
                wrapper._skipped_windows = ()
                wrapper.kv_sharded = False
                wrapper.offload_skip_prefix_len = 0
                wrapper.withhold_state_path_end = 0
                wrapper._offload_node = lambda nid, transfers: sent.append(
                    (nid, [t.name for t in transfers])
                )
                wrapper.offload_nodes([mid, end])
                self.assertEqual(
                    sent, [(mid, [PoolName.KV]), (end, [PoolName.KV, PoolName.MAMBA])]
                )
                # During the insert: not marked yet, named by its end.
                marks["on"] = False
                sent.clear()
                with wrapper.withhold_state_at(12):
                    wrapper.offload_nodes([mid, end])
                self.assertEqual(
                    sent, [(mid, [PoolName.KV]), (end, [PoolName.KV, PoolName.MAMBA])]
                )
                self.assertEqual(wrapper.withhold_state_path_end, 0)
                # mid's state was left out twice, counted once.
                self.assertEqual(rt.counters["l3_state_skipped"], 1)
                # The cache names the end only for a pending extra state.
                cache.linker = SimpleNamespace(
                    withhold_state_at=lambda e: ("withhold", e)
                )
                req = SimpleNamespace(policy_picked={12: "h", 20: "c"})
                self.assertEqual(
                    cache._linker_withhold_extra_state(req, 12, False), ("withhold", 12)
                )
                self.assertNotIsInstance(
                    cache._linker_withhold_extra_state(req, 12, True), tuple
                )
                self.assertNotIsInstance(
                    cache._linker_withhold_extra_state(req, 20, False), tuple
                )
                cache.linker = None

    def test_an_l3_lookup_ends_at_the_last_stored_state(self):
        """Pages whose L3 file holds KV only
        (an extra state kept out of L3) are not part of a hybrid prefetch:
        the rank-agreed hit ends at the last page with a stored state, so the
        loaded span the guard compares with is restorable and nothing is
        looked up again."""
        controller = SimpleNamespace(
            prefetch_hits_sync_groups=[],
            mem_pool_host=SimpleNamespace(
                entry_map=dict.fromkeys((PoolName.KV, PoolName.MAMBA))
            ),
            _host_pool_schemas=[],
            page_size=PAGE,
            _all_reduce=lambda values, *args: None,
        )
        controller._host_pool_schema = MethodType(
            HybridCacheController._host_pool_schema, controller
        )
        controller._lease_agreed_prefix = MethodType(
            HybridCacheController._lease_agreed_prefix, controller
        )
        operation = SimpleNamespace(
            pool_transfers=[
                PoolTransfer(
                    name=PoolName.MAMBA,
                    keys=["p3"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ],
            token_ids=list(range(3 * PAGE)),
            # KV on 3 pages; a state only behind page 1.
            pool_storage_result=SimpleNamespace(restorable_prefix_pages=[1]),
            query_pool_hit_pages={PoolName.KV: 3},
            kv_event_metadata_builder=None,
        )
        hit = HybridCacheController._sync_prefetch_hit_query(
            controller, operation, 3 * PAGE
        )
        self.assertEqual(hit, PAGE)
        self.assertEqual(operation.obs_agreed_pages, 1)

    def test_a_linker_lookup_ends_at_the_last_stored_state(self):
        """An external linker's hit also ends at
        the last page with a stored state, so pages whose L3 object holds KV
        only (an extra state the linker withheld) are never part of it. The
        Mamba component asks for one trailing state page; both direct
        linkers' stores keep a prefix length only when that page's state
        exists; the ranks agree on the deepest common length."""
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )
        from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
            UMBPDirectLinker,
        )

        cache, _, _ = _build("python")
        mamba = next(c for c in cache._components_tuple if c.component_type == MAMBA)
        keys = ["p0", "p1", "p2"]
        lookup = mamba.build_external_linker_transfer(
            LinkerTransferPhase.LOOKUP, None, keys
        )
        self.assertEqual(
            (lookup.hit_policy, lookup.keys), (PoolHitPolicy.TRAILING_PAGES, ["p2"])
        )
        kv = PoolTransfer(
            name=PoolName.KV, keys=list(keys), hit_policy=PoolHitPolicy.ALL_PAGES
        )
        # KV on 3 pages; a state only behind page 2 (pages 1 and 3 withheld).
        stored = {"p0_kv", "p1_kv", "p2_kv", "p1_mamba"}

        store = SimpleNamespace(
            mem_pool_host=SimpleNamespace(kv_buffer=object()),
            batch_exists=lambda page_keys, extra_info=None: 3,
            _get_hybrid_page_component_keys=lambda page_keys, t: (
                [
                    f"{k}_{'kv' if t.name == PoolName.KV else 'mamba'}"
                    for k in page_keys
                ],
                1,
            ),
            _tag_keys=lambda ks: ks,
            request_context=lambda **kwargs: contextlib.nullcontext(),
            _request_context_from_extra_info=lambda extra_info: {},
            _batch_exist=lambda ks: [int(k in stored) for k in ks],
            use_probe_key=False,
        )
        store._batch_exist_pool_pages = MethodType(
            MooncakeStore._batch_exist_pool_pages, store
        )
        result = MooncakeStore.batch_exists_v2(store, keys, [kv, lookup])
        self.assertEqual(result.restorable_prefix_pages, [2])
        page_exists = [f"{k}_mamba" in stored for k in keys]
        self.assertEqual(
            UMBPDirectLinker._apply_hit_policy([1, 2, 3], page_exists, lookup), [2]
        )

        wrapper = UnifiedCacheLinkerWrapper.__new__(UnifiedCacheLinkerWrapper)
        wrapper.cache = SimpleNamespace(_all_reduce_attn_groups=lambda mask, op: None)
        common, _ = wrapper._sync_restorable_prefix(
            [2], num_pages=3, device_hit_pages=0
        )
        self.assertEqual(common, 2)

    def test_an_s4_chunk_end_is_published(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                # S4 every 8 tokens: the chunk tracked 16 (a mid position).
                rt, cache, mid, lease, _, full = self._run(
                    backend, "", mid=True, tracked=16
                )
                self.assertTrue(lease)
                self.assertEqual(rt.counters["s2_published_s"], 1)
                self.assertTrue(cache.tree_core.policy_pin_flags(mid) & PIN_BOUNDARY)
                m = _match(cache, S2_PROMPT[:16] + [1, 1, 1, 1])
                self.assertEqual(m.device_prefix_len + m.host_hit_length, 16)

    def test_a_published_s4_state_is_not_refunded_by_the_next_checkpoint(self):
        """On both cores: an S4 cut ends the first chunk at
        16 and its insert publishes the state.

        In this sequence the next checkpoint never names 16: publishing
        clears the tracked position, and a final chunk shorter than the
        checkpoint grid tracks nothing (`prefill_checkpoint_boundary` is
        None, so no new boundary is set), so the next checkpoint publishes
        no state at all. The no-refund rule is checked where a checkpoint
        still names 16 (the tracked position set back to 16 by hand): it is
        deferred as without the policy, with no slot, no insert of the state
        and no refund, and the cache ends as with one checkpoint there."""
        out = {}
        for backend in BACKENDS:
            for named in (False, True):
                with self.subTest(backend=backend, checkpoint_names_16=named):
                    rt = reset_cache_policy_for_test(
                        True,
                        mid_states=True,
                        raw_params=json.dumps(
                            {"s4_interval": 8, "s4_states_per_s": 0.0, "s4_burst": 2}
                        ),
                    )
                    cache, allocator, pool = _build(backend)
                    self.assertTrue(rt.attach(cache))
                    _intake(rt, 1.0)
                    req = _unfinished_checkpoint(
                        cache,
                        allocator,
                        pool,
                        S2_PROMPT,
                        computed=16,
                        tracked=16,
                        before=lambda r: rt.commit_cut(r, S2Cut(16, 16, "s")),
                    )
                    self.assertTrue(req.test_lease)
                    mid = req.last_node
                    self.assertEqual(rt.counters["s2_published_s"], 1)
                    self.assertEqual(rt._s4_tokens, 1.0)
                    # Publishing cleared the tracked position.
                    self.assertIsNone(req.kv.mamba_last_track_seqlen)
                    # The final chunk [16, 20) tracks nothing deeper.
                    pool.write((req.kv.req_pool_idx, slice(16, 20)), allocator.alloc(4))
                    req.kv.kv_committed_len = req.kv.kv_allocated_len = 20
                    req.extend_end = 20
                    if named:
                        req.kv.mamba_last_track_seqlen = 16
                    self.assertFalse(
                        cache.components[MAMBA].checkpoint_takes_state_slot(req)
                    )
                    cache.checkpoint(req, up_to=20)
                    self.assertEqual(rt._s4_tokens, 1.0)
                    self.assertEqual(rt.counters["s2_skipped_exists_s"], 0)
                    self.assertEqual(rt.counters["s2_skipped_no_slot"], 0)
                    self.assertEqual(rt.counters["s2_published_s"], 1)
                    _finish_running(cache, allocator, pool, req)
                    self.assertTrue(
                        cache.tree_core.policy_pin_flags(mid) & PIN_BOUNDARY
                    )
                    m = _match(cache, S2_PROMPT[:16] + [1, 1, 1, 1])
                    full = _match(cache, S2_PROMPT)
                    self.assertEqual(m.device_prefix_len + m.host_hit_length, 16)
                    self.assertEqual(full.full_kv_hit_length, 32)
                    self.assertEqual(full.device_prefix_len + full.host_hit_length, 32)
                    out[(backend, named)] = (
                        m.device_prefix_len,
                        full.full_kv_hit_length,
                        rt._s4_tokens,
                    )
        if "rust" not in BACKENDS:
            self.skipTest(RUST_MISSING)
        for named in (False, True):
            self.assertEqual(out[("python", named)], out[("rust", named)])

    def test_a_cut_at_the_branch_point_inserts_the_whole_prompt(self):
        """S2 c: C forks from D at P. Today its single extend tracks the
        branch and the insert stops there, so C's own KV is lost. Cut at the
        branch point, the first extend publishes the branch state and the
        second publishes C's prompt end with the whole prompt inserted."""
        out = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = reset_cache_policy_for_test(True, boundary_kinds=frozenset("c"))
                cache, allocator, pool = _build(backend)
                rt.attach(cache)
                _intake(rt, 1.0)
                _finish(cache, allocator, pool, D)
                _ack_all(cache)
                # Today's single extend: the insert is cut at the branch.
                today = _finish(cache, allocator, pool, C, tracked_len=len(P))
                self.assertEqual(_match(cache, C).full_kv_hit_length, len(P))
                # The cut: [0, |P|) then [|P|, |C|) for another fork C3.
                c3 = P + list(range(300, 308))
                # The adder's cut picked the branch point (`truncate_extend`).
                req = _unfinished_checkpoint(
                    cache,
                    allocator,
                    pool,
                    c3,
                    computed=len(P),
                    tracked=len(P),
                    branch=len(P),
                    before=lambda r: rt._pick(r, len(P), "c"),
                )
                self.assertTrue(req.test_lease)
                _finish_running(cache, allocator, pool, req)
                m = _match(cache, c3)
                self.assertEqual(m.full_kv_hit_length, len(c3))
                self.assertEqual(m.device_prefix_len + m.host_hit_length, len(c3))
                self.assertEqual(
                    rt.counters["s2_skipped_exists_c"] + rt.counters["s2_published_c"],
                    1,
                )
                out[backend] = (
                    m.full_kv_hit_length,
                    m.device_prefix_len,
                    today.last_node is not None,
                )
        _assert_parity(self, out)

    def test_off_defers_the_checkpoint_as_before(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt, cache, mid, lease, other, full = self._run(backend, "")
                self.assertFalse(lease)
                self.assertEqual(other.device_prefix_len + other.host_hit_length, 0)
                self.assertEqual(other.full_kv_hit_length, 12)
                self.assertEqual(full.device_prefix_len + full.host_hit_length, 32)
                # The same KV either way: only the state at 12 differs.
                _, _, _, _, other_on, full_on = self._run(backend, "h")
                self.assertEqual(
                    (other.full_kv_hit_length, full.full_kv_hit_length),
                    (other_on.full_kv_hit_length, full_on.full_kv_hit_length),
                )


class TestBoundaryTruncation(CustomTestCase):
    """The adder's voluntary cut, on the mock cache of test_prefill_adder."""

    def setUp(self):
        from sglang.srt.server_args import (
            ServerArgs,
            set_global_server_args_for_scheduler,
        )

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.rt = _reset_rt(
            True,
            boundary_kinds=frozenset("cmh"),
            boundary_truncate=True,
            role_tokens=ROLES,
        )
        # White box: the runtime as attach leaves it on a grid-4 cache.
        self.rt.enabled = True
        self.rt.s2_grid = 4

    def _adder(self, rem_chunk_tokens=1000):
        from sglang.srt.mem_cache.base_prefix_cache import (
            DecLockRefResult,
            IncLockRefResult,
            TreeLock,
        )
        from sglang.srt.mem_cache.prefill_budget import PrefillBudget

        tree_cache = MagicMock()
        tree_cache.full_evictable_size.return_value = 0
        tree_cache.window_evictable_size.return_value = 0
        tree_cache.evictable_size.return_value = 0
        tree_cache.disable = False
        tree_cache.inc_lock_ref.return_value = IncLockRefResult()
        tree_cache.dec_lock_ref.return_value = DecLockRefResult()
        tree_cache.lock.side_effect = lambda node: TreeLock(
            node, tree_cache.inc_lock_ref(node).to_dec_params()
        )
        tree_cache.unlock.side_effect = lambda lock: (
            lock is not None and tree_cache.dec_lock_ref(lock.node, lock.receipt)
        )
        tree_cache.buffer_pipeline = None
        tree_cache.window_checkpoint_interval.return_value = 0
        tree_cache.logical_page_size = 1
        tree_cache.supports_mamba.return_value = False
        tree_cache.supports_prefix_sharing.return_value = False
        tree_cache.transfers_in_flight.return_value = False
        allocator = MagicMock()
        allocator.pools_share_memory = False
        allocator.has_window_pool = False
        allocator.full_available_size.return_value = 0
        allocator.swa_available_size.return_value = 0
        allocator.available_size.return_value = 32768
        allocator.size_swa = 1_000_000
        allocator.swa_req_ring = False
        allocator.request_slot_reserve.return_value = 0
        allocator.create_prefill_budget.side_effect = lambda tree_cache, **kwargs: (
            PrefillBudget(allocator, tree_cache, **kwargs)
        )
        allocator.page_size = 4
        batch = MagicMock()
        batch.reqs = []
        return PrefillAdder(
            page_size=4,
            tree_cache=tree_cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=batch,
            new_token_ratio=1.0,
            rem_input_tokens=10000,
            rem_chunk_tokens=rem_chunk_tokens,
            num_mixed_decode_tokens=0,
            priority_scheduling_preemption_threshold=0,
        )

    def _req(self, rid, n, bounds):
        from sglang.srt.managers.req import ReqKvInfo
        from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle

        req = MagicMock(spec=Req)
        req.bidir_prefix_len = -1
        req.pp_linker_verdict_pending = False
        req.input_embeds = None
        req.kv = ReqKvInfo()
        req.rid = str(rid)
        req.cache_request_handle = CacheRequestHandle(req.rid, 0)
        req.priority = 0
        req.prefix_len = 0
        type(req).extend_len = Req.extend_len
        req.extend_end = None
        req.full_untruncated_fill_ids = list(range(n))
        req.output_ids = []
        req.sampling_params = SimpleNamespace(max_new_tokens=4, ignore_eos=False)
        req.time_stats = SimpleNamespace(wait_queue_entry_time=0)
        req.arrival_processed_tokens = 0
        req.retracted_stain = False
        req.host_hit_length = 0
        req.window_host_hit_lengths = {}
        req.mamba_host_hit_length = 0
        req.storage_hit_length = 0
        req.storage_hit_start = None
        req.host_hit_is_storage = False
        req.host_loaded_length = 0
        req.materialized_host_hit_len.return_value = 0
        req.fulfilled_storage_hit_len.return_value = 0
        req.finished.return_value = False
        req.needs_host_load_back.return_value = False
        req.beam_group = None
        req.last_node = MagicMock()
        req.policy_bounds = bounds
        req.policy_admitted = True  # skip the statistics hook
        return req

    def test_the_final_extend_is_cut_once_per_pass(self):
        """The cut waits for the end of admission: every request is admitted
        whole, then the first one that crosses a position is cut, and the
        others count the slot the cut took (not a chunked request's busy
        skip)."""
        adder = self._adder()
        first = self._req("first", 300, ((128, "h"),))
        adder.add_one_req(first, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(first.extend_len, 300)
        self.assertIsNone(adder.new_chunked_req)
        small = self._req("small", 100, ())
        adder.add_one_req(small, has_chunked_req=False, truncation_align_size=None)
        second = self._req("second", 200, ((64, "h"),))
        adder.add_one_req(second, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(self.rt.counters["s2_truncations_h"], 0)
        self.assertIs(adder.cut_after_admission(has_chunked_req=False), first)
        self.assertEqual(
            (first.extend_len, small.extend_len, second.extend_len), (128, 100, 200)
        )
        self.assertIs(adder.new_chunked_req, first)
        self.assertEqual(first.policy_picked, {128: "h"})
        self.assertEqual(self.rt.counters["s2_truncations_h"], 1)
        self.assertEqual(self.rt.counters["s2_skipped_slot_used_by_cut_h"], 1)
        self.assertEqual(self.rt.counters["s2_skipped_chunk_busy_h"], 0)
        self.assertEqual(self.rt.counters["s2_cut_tokens_removed_h"], 300 - 128)
        self.assertEqual(second.policy_s2_skip, "s2_skipped_slot_used_by_cut_h")
        # The logged input tokens follow the cut.
        self.assertEqual(adder.log_input_tokens, 128 + 100 + 200)
        self.assertEqual(adder.reprocessed_log_input_tokens, 0)
        # Nothing is left to cut.
        self.assertIsNone(adder.cut_after_admission(has_chunked_req=False))

    def test_a_cut_of_a_retracted_request_follows_in_the_reprocessed_tokens(self):
        """A retracted request's extend is logged twice, as input and as
        reprocessed input (`_update_prefill_budget`); a cut takes the removed
        tokens off both. A request that was not retracted leaves the
        reprocessed tokens alone."""
        adder = self._adder()
        first = self._req("retracted", 300, ((128, "h"),))
        first.retracted_stain = True
        adder.add_one_req(first, has_chunked_req=False, truncation_align_size=None)
        other = self._req("fresh", 100, ())
        adder.add_one_req(other, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(
            (adder.log_input_tokens, adder.reprocessed_log_input_tokens),
            (300 + 100, 300),
        )
        self.assertIs(adder.cut_after_admission(has_chunked_req=False), first)
        self.assertEqual(first.extend_len, 128)
        self.assertEqual(
            (adder.log_input_tokens, adder.reprocessed_log_input_tokens),
            (128 + 100, 128),
        )
        self.assertEqual(self.rt.counters["s2_cut_tokens_removed_h"], 300 - 128)

    def test_the_cut_tokens_and_the_slot_skip_are_counted_per_kind(self):
        """``s2_cut_tokens_removed_<kind>`` adds up the tokens each cut
        removes, per kind of the position cut at, across passes. A candidate
        after a cut counts ``s2_skipped_slot_used_by_cut_<kind>``, with the
        kind of its own first position; a pass whose slot a chunked request
        holds counts only the busy skip and removes nothing."""
        adder = self._adder()
        h_req = self._req("h", 300, ((128, "h"),))
        adder.add_one_req(h_req, has_chunked_req=False, truncation_align_size=None)
        later = self._req("later", 200, ((64, "m"),))
        adder.add_one_req(later, has_chunked_req=False, truncation_align_size=None)
        self.assertIs(adder.cut_after_admission(has_chunked_req=False), h_req)
        self.assertEqual(self.rt.counters["s2_cut_tokens_removed_h"], 172)
        self.assertEqual(self.rt.counters["s2_skipped_slot_used_by_cut_m"], 1)
        self.assertEqual(later.extend_len, 200)
        # A later pass cuts at m: the m tokens add up apart from the h ones.
        adder = self._adder()
        m_req = self._req("m", 400, ((96, "m"),))
        adder.add_one_req(m_req, has_chunked_req=False, truncation_align_size=None)
        after = self._req("after", 200, ((32, "h"),))
        adder.add_one_req(after, has_chunked_req=False, truncation_align_size=None)
        self.assertIs(adder.cut_after_admission(has_chunked_req=False), m_req)
        self.assertEqual(self.rt.counters["s2_cut_tokens_removed_m"], 400 - 96)
        self.assertEqual(self.rt.counters["s2_cut_tokens_removed_h"], 172)
        self.assertEqual(self.rt.counters["s2_skipped_slot_used_by_cut_h"], 1)
        self.assertEqual(self.rt.counters["s2_skipped_slot_used_by_cut_m"], 1)
        self.assertEqual(self.rt.counters["s2_truncations_m"], 1)
        self.assertEqual(self.rt.counters["s2_skipped_chunk_busy_h"], 0)
        self.assertEqual(self.rt.counters["s2_skipped_chunk_busy_m"], 0)
        # A pass with a chunked request: the busy skip only, nothing removed.
        self.rt.counters.clear()
        adder = self._adder()
        busy = self._req("busy", 300, ((128, "h"),))
        adder.add_one_req(busy, has_chunked_req=True, truncation_align_size=None)
        self.assertIsNone(adder.cut_after_admission(has_chunked_req=True))
        self.assertEqual(self.rt.counters["s2_skipped_chunk_busy_h"], 1)
        self.assertEqual(self.rt.counters["s2_skipped_slot_used_by_cut_h"], 0)
        self.assertEqual(self.rt.counters["s2_cut_tokens_removed_h"], 0)

    def test_a_request_that_needs_a_chunk_goes_before_a_cut(self):
        """A cut taken while admitting held the pass's one chunked slot, so
        the next request that needed a chunk was refused (OTHER) and ended
        admission: the pass ran short of its chunk budget and long prompts
        waited behind every cut. A request that needs a chunk now takes the
        slot in the same pass, and the request a cut would have shortened
        runs whole."""
        adder = self._adder()
        first = self._req("first", 300, ((128, "h"),))
        adder.add_one_req(first, has_chunked_req=False, truncation_align_size=None)
        big = self._req("big", 2000, ())
        adder.add_one_req(big, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(adder.can_run_list, [first, big])
        self.assertIs(adder.new_chunked_req, big)
        # The pass is full: the chunk takes all the budget the first left.
        self.assertEqual(first.extend_len + big.extend_len, 1000)
        self.assertIsNone(adder.cut_after_admission(has_chunked_req=False))
        self.assertEqual(first.extend_len, 300)
        self.assertIs(adder.new_chunked_req, big)
        self.assertEqual(self.rt.counters["s2_truncations_h"], 0)
        self.assertEqual(self.rt.counters["s2_skipped_chunk_busy_h"], 1)
        self.assertEqual(self.rt.counters["s2_skipped_slot_used_by_cut_h"], 0)
        self.assertEqual(self.rt.counters["s2_cut_tokens_removed_h"], 0)
        self.assertEqual(getattr(first, "policy_picked", None) or {}, {})
        # The scheduler's own pass: the long request becomes the chunked
        # request beside the whole one; with no long request, the cut runs.
        for waiting in ("long", "short"):
            with self.subTest(waiting=waiting):
                self.rt.counters.clear()
                adder = self._adder()
                first = self._req(f"first{waiting}", 300, ((128, "h"),))
                other = self._req(waiting, 2000 if waiting == "long" else 40, ())
                batch, s = self._scheduler_pass(adder, None, [first, other])
                self.assertEqual(batch, [first, other])
                self.assertEqual(list(s.waiting_queue), [])
                if waiting == "long":
                    self.assertEqual(first.extend_end, 300)
                    self.assertEqual(list(s.chunked_reqs), [other])
                    self.assertEqual(list(s.prefill_launched_reqs), [first])
                    self.assertEqual(self.rt.counters["s2_truncations_h"], 0)
                else:
                    self.assertEqual(first.extend_end, 128)
                    self.assertEqual(list(s.chunked_reqs), [first])
                    self.assertEqual(list(s.prefill_launched_reqs), [other])
                    self.assertEqual(self.rt.counters["s2_truncations_h"], 1)

    def test_no_cut_beside_a_chunked_request_off_grid_or_when_off(self):
        adder = self._adder()
        req = self._req("busy", 300, ((128, "h"),))
        adder.add_one_req(req, has_chunked_req=True, truncation_align_size=None)
        self.assertIsNone(adder.cut_after_admission(has_chunked_req=True))
        self.assertEqual(req.extend_len, 300)
        self.assertEqual(self.rt.counters["s2_skipped_chunk_busy_h"], 1)
        adder = self._adder()
        req = self._req("align", 300, ((128, "h"),))
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=96)
        self.assertIsNone(adder.cut_after_admission(has_chunked_req=False))
        self.assertEqual(req.extend_len, 300)
        self.assertEqual(self.rt.counters["s2_skipped_unaligned_h"], 1)
        self.rt.boundary_truncate = False
        adder = self._adder()
        req = self._req("off", 300, ((128, "h"),))
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertIsNone(adder.cut_after_admission(has_chunked_req=False))
        self.assertEqual(req.extend_len, 300)
        self.assertIsNone(adder.new_chunked_req)

    def test_a_continuing_request_is_cut_at_a_boundary_in_its_last_chunk(self):
        adder = self._adder()
        req = self._req("cont", 300, ((256, "s"),))
        req.prefix_len = 200
        # Its last chunk joins whole; the cut comes after admission.
        self.assertIsNone(adder.add_chunked_req(req))
        self.assertEqual(req.extend_end, 300)
        self.assertEqual(adder.log_input_tokens, 100)
        self.assertIs(adder.cut_after_admission(has_chunked_req=False), req)
        self.assertEqual((req.prefix_len, req.extend_end), (200, 256))
        self.assertIs(adder.new_chunked_req, req)
        self.assertEqual(self.rt.counters["s2_truncations_s"], 1)
        # The logged input tokens (`#new-token`) follow the cut chunk.
        self.assertEqual(adder.log_input_tokens, 56)
        self.assertEqual(adder.reprocessed_log_input_tokens, 0)
        self.assertEqual(self.rt.counters["s2_cut_tokens_removed_s"], 44)

    def test_a_continuation_cut_keeps_the_chunk_alignment(self):
        """The continuing request's cut keeps the scheduler's
        truncation_align_size, as the new-admission cuts do: the next chunk
        starts at the cut. A cut off the alignment is skipped and counted;
        the scheduler hands add_chunked_req its alignment."""
        cases = (
            # (align, cut after admission, extend_end, cut, skipped)
            (8, True, 256, 1, 0),  # 56 tokens, a multiple of 8
            (16, False, 300, 0, 1),  # 56 % 16 = 8: no cut, the last chunk runs
        )
        for align, unfinished, end, cut, skipped in cases:
            with self.subTest(align=align):
                self.rt.counters.clear()
                adder = self._adder()
                req = self._req(f"align{align}", 300, ((256, "h"),))
                req.prefix_len = 200
                self.assertIsNone(adder.add_chunked_req(req, align))
                self.assertIs(
                    adder.cut_after_admission(has_chunked_req=False),
                    req if unfinished else None,
                )
                self.assertEqual(req.extend_end, end)
                self.assertEqual(self.rt.counters["s2_truncations_h"], cut)
                self.assertEqual(self.rt.counters["s2_skipped_unaligned_h"], skipped)
                self.assertIs(adder.new_chunked_req, req if cut else None)
                self.assertEqual(
                    getattr(req, "policy_picked", None) or {}, {256: "h"} if cut else {}
                )
        from sglang.srt.managers import scheduler as scheduler_module

        self.assertRegex(
            inspect.getsource(scheduler_module),
            r"adder\.add_chunked_req\(resumed_req, self\.truncation_align_size\) is None:",
        )

    def _scheduler_pass(self, adder, resumed, waiting):
        """One `Scheduler._get_new_batch_prefill_raw` pass on the scaffold of
        managers/test_scheduler_held_row_admission.py, with ``adder`` (a real
        PrefillAdder) as the pass's adder, ``resumed`` between two chunks
        (or None) and ``waiting`` queued. Returns the batch's requests and the
        scheduler."""
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.scheduler_components.request_list import (
            IndexedReqList,
            KeyedReqList,
            ListKind,
            move,
        )
        from sglang.srt.runtime_context import get_context

        for req in (r for r in (resumed, *waiting) if r is not None):
            # A fresh request double is in no list yet (lists are joined only
            # through `move`, below).
            req.configure_mock(
                owner_list=None, token_indices_to_pool=None, lora_id=None
            )
        s = Scheduler.__new__(Scheduler)
        s.grammar_manager = SimpleNamespace(has_waiting_grammars=lambda: False)
        s.enable_priority_preemption = False
        s.is_hybrid_swa = False
        s.waiting_queue = IndexedReqList(ListKind.WAITING)
        move(waiting, s.waiting_queue)
        s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
        if resumed is not None:
            move([resumed], s.chunked_reqs)
        s.min_free_slots_delayer = None
        s.invariant_checker = MagicMock()
        s.schedule_planner = MagicMock(
            bounded_lpm_active=False,
            calc_priority=lambda waiting, *args, **kwargs: list(waiting),
        )
        s.schedule_planner.chunked_req_limit.return_value = None
        s.processed_tokens_counter = 0
        s.chunked_prefill_size = adder.rem_chunk_tokens
        s.dynamic_chunk_sizer = None
        s.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
        )
        s.get_prefill_adder_class = lambda: lambda *args, **kwargs: adder
        s.request_retirer = None
        s.page_size = 4
        s.tree_cache = SimpleNamespace(
            buffer_pipeline=None, storage_prefetch_retries=None
        )
        s.token_to_kv_pool_allocator = SimpleNamespace(
            state_slots=None, pools_share_memory=False
        )
        s.new_token_ratio_tracker = SimpleNamespace(current=1.0)
        s.max_prefill_tokens = 10000
        s.is_mixed_chunk = False
        s.priority_scheduling_preemption_threshold = 0
        s.max_prefill_bs = 0
        s.max_running_requests = 8
        s.dllm_config = None
        s.enable_lora = False
        s.disagg_prefill_bootstrap_queue = None
        s.disagg_prefill_transfer_queue = []
        s.enable_hicache_storage = False
        s.enable_lmcache = False
        s.enable_unified_cache_external_linker = False
        s.truncation_align_size = None
        s.model_config = None
        s.enable_overlap = False
        s.spec_algorithm = None
        s.req_to_token_pool = SimpleNamespace(available_size=lambda: 7)
        s.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda batch: 0, pending_member_rows_of=lambda reqs: 0
        )
        s.running_reqs = KeyedReqList(ListKind.DECODING)
        s.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)

        class _Built(Exception):
            pass

        def capture(can_run_list, *args, **kwargs):
            raise _Built(list(can_run_list))

        with (
            get_context().override_server_args(pp_max_micro_batch_size=8),
            patch.object(ScheduleBatch, "init_new", side_effect=capture),
            patch("sglang.srt.managers.scheduler.set_time_batch"),
        ):
            with self.assertRaises(_Built) as built:
                s._get_new_batch_prefill_raw(None, ScheduleBatch(reqs=[]))
        return built.exception.args[0], s

    def test_the_scheduler_keeps_a_cut_continuation_chunked(self):
        """The scheduler's own pass with a resumed chunked request whose last
        chunk crosses a position. With a long request waiting, the long
        request takes the chunked slot and the resumed request's last chunk
        runs whole. With only a short request waiting, the resumed request
        is cut once admission is over: it moves back to chunked_reqs (not
        launched as a finished prefill), as `new_chunked_req`, while the
        `assert self.chunked_req is None` before taking one holds."""
        for waiting in ("long", "short"):
            with self.subTest(waiting=waiting):
                self.rt.counters.clear()
                adder = self._adder()
                resumed = self._req(f"cont{waiting}", 300, ((256, "h"),))
                resumed.prefix_len = 200
                short = self._req(f"short{waiting}", 40, ())
                queue = [short]
                if waiting == "long":
                    long = self._req("long", 2000, ())
                    queue.append(long)
                batch, s = self._scheduler_pass(adder, resumed, queue)
                self.assertEqual(list(s.waiting_queue), [])
                if waiting == "long":
                    self.assertEqual(batch, [resumed, short, long])
                    self.assertEqual(resumed.extend_end, 300)
                    self.assertIs(adder.new_chunked_req, long)
                    self.assertEqual(list(s.chunked_reqs), [long])
                    self.assertEqual(list(s.prefill_launched_reqs), [resumed, short])
                    self.assertEqual(self.rt.counters["s2_truncations_h"], 0)
                    self.assertEqual(self.rt.counters["s2_skipped_chunk_busy_h"], 1)
                else:
                    self.assertEqual(batch, [resumed, short])
                    self.assertEqual(resumed.extend_end, 256)
                    self.assertIs(adder.new_chunked_req, resumed)
                    self.assertEqual(list(s.chunked_reqs), [resumed])
                    self.assertEqual(list(s.prefill_launched_reqs), [short])
                    self.assertEqual(self.rt.counters["s2_truncations_h"], 1)
                    # `#new-token`: the resumed request's cut chunk, not
                    # its whole last chunk, beside the short request.
                    self.assertEqual(adder.log_input_tokens, 56 + 40)
                    self.assertEqual(self.rt.counters["s2_cut_tokens_removed_h"], 44)

    def test_off_refuses_a_second_new_chunked_request(self):
        """The guard that keeps one new chunked request per
        pass is behind no switch. With the policy off, a request the budget
        chunked below rem_chunk_tokens leaves chunk budget open; a second
        request that needs a chunk is refused (OTHER) instead of becoming
        chunked and replacing new_chunked_req (the base would then run the
        first request's unfinished prompt as its last chunk)."""
        rt = reset_cache_policy_for_test(False)
        self.assertFalse(rt.enabled)
        self.assertFalse(rt.s2_truncate_allowed(1000))
        adder = self._adder(rem_chunk_tokens=1000)
        check = adder._check_prefill_budget

        def check_capped(req, **kwargs):
            # A budget that chunks at 256 (e.g. a window or memory cap),
            # below the pass's 1000 chunk tokens.
            can_admit, limit = check(req, **kwargs)
            return can_admit, 256 if limit is None else min(limit, 256)

        adder._check_prefill_budget = check_capped
        first = self._req("first", 2000, ())
        self.assertEqual(
            adder.add_one_req(first, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.CONTINUE,
        )
        self.assertEqual(first.extend_len, 256)
        self.assertIs(adder.new_chunked_req, first)
        self.assertEqual(adder.rem_chunk_tokens, 1000 - 256)
        second = self._req("second", 2000, ())
        self.assertEqual(
            adder.add_one_req(
                second, has_chunked_req=False, truncation_align_size=None
            ),
            AddReqResult.OTHER,
        )
        self.assertIs(adder.new_chunked_req, first)
        self.assertEqual(adder.can_run_list, [first])
        # A request that fits whole in the budget left is still admitted.
        small = self._req("small", 100, ())
        adder.add_one_req(small, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(small.extend_len, 100)
        self.assertIs(adder.new_chunked_req, first)

    def test_a_branch_point_cut_keeps_the_prompt_end(self):
        """S2 c: a single extend with a branch point inside is cut there."""
        adder = self._adder()
        req = self._req("branch", 300, ())
        req.mamba_branching_seqlen = 96
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertIs(adder.cut_after_admission(has_chunked_req=False), req)
        self.assertEqual(req.extend_len, 96)
        self.assertIs(adder.new_chunked_req, req)
        self.assertEqual(self.rt.counters["s2_truncations_c"], 1)

    def test_no_cut_without_chunked_prefill(self):
        """Without chunked prefill (rem_chunk_tokens None) a cut would make a
        chunked request whose next pass sizes its chunk from None and raises
        in the scheduler. No extend is cut, a resumed request's last chunk
        included."""
        adder = self._adder(rem_chunk_tokens=None)
        req = self._req("nochunk", 300, ((128, "h"),))
        req.mamba_branching_seqlen = 96
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertIsNone(adder.cut_after_admission(has_chunked_req=False))
        self.assertEqual(req.extend_len, 300)
        self.assertIsNone(adder.new_chunked_req)
        self.assertTrue(self.rt._warned_no_chunking)
        self.assertFalse(self.rt.s2_truncate_allowed(None))
        self.assertTrue(self.rt.s2_truncate_allowed(1000))
        # A resumed request: the budget is stubbed past the None it cannot
        # size (no chunked request exists without chunked prefill).
        adder = self._adder(rem_chunk_tokens=None)
        adder.memory_budget.available_chunk_tokens = lambda limit: 1000
        cont = self._req("cont", 300, ((256, "s"),))
        cont.prefix_len = 200
        self.assertIsNone(adder.add_chunked_req(cont))
        self.assertIsNone(adder.cut_after_admission(has_chunked_req=False))
        self.assertEqual((cont.prefix_len, cont.extend_end), (200, 300))
        self.assertEqual(self.rt.counters["s2_truncations_s"], 0)

    def test_a_load_that_exposes_more_moves_the_cut_past_it(self):
        """A load-back that delivers more FULL than promised shifts the
        extend's start. The cut, taken after admission, ends at the first
        position past the loaded prefix; with none left inside, the request
        runs whole and is not chunked."""
        cases = (
            # (delivered, bounds, expected (prefix, extend_end), cut kind)
            (96, ((128, "h"),), (96, 128), "h"),
            (160, ((128, "h"), (192, "m")), (160, 192), "m"),
            (160, ((128, "h"),), (160, 300), None),
        )
        for delivered, bounds, expected, kind in cases:
            with self.subTest(delivered=delivered, bounds=bounds):
                self.rt.counters.clear()
                adder = self._adder()
                req = self._req(f"load{delivered}{len(bounds)}", 300, bounds)
                req.host_hit_length = 64
                req.needs_host_load_back.return_value = True
                req.best_match_node = MagicMock()
                req.kv.cache_protected_len = 0
                adder.tree_cache.init_load_back.side_effect = lambda params: (
                    delivered,
                    req.last_node,
                )
                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                adder.cut_after_admission(has_chunked_req=False)
                self.assertEqual(adder.can_run_list, [req])
                self.assertEqual((req.prefix_len, req.extend_end), expected)
                for k in "hm":
                    self.assertEqual(
                        self.rt.counters[f"s2_truncations_{k}"], int(k == kind)
                    )
                self.assertEqual(
                    getattr(req, "policy_picked", None) or {},
                    {expected[1]: kind} if kind else {},
                )
                self.assertIs(adder.new_chunked_req, req if kind else None)

    def test_a_rejected_admission_picks_nothing(self):
        """A request whose admission is rejected is no cut candidate: it
        leaves no pick and spends no S4 state. The S4 state is spent once,
        when the cut is committed after admission."""
        self.rt.mid_states = True
        self.rt.boundary_states = True
        self.rt.params = dataclasses.replace(self.rt.params, s4_burst=1.0)

        def run(reject):
            self.rt.counters.clear()
            # A full bucket (1 state), filled now: a rejected request is no
            # cut candidate, so nothing below may touch the bucket.
            self.rt._s4_clock = None
            self.rt._s4_budget_left()
            adder = self._adder()
            req = self._req(f"s4{reject}", 300, ((128, "s"),))
            if reject == "delayer":
                adder.prefill_delayer_single_pass = MagicMock()
                adder.prefill_delayer_single_pass.negotiate_should_allow_prefill.return_value = False
            elif reject == "tile":
                adder._check_prefill_tile_budget = lambda tokens: AddReqResult.OTHER
            elif reject == "load_back":
                req.host_hit_length = 64
                req.needs_host_load_back.return_value = True
                req.best_match_node = MagicMock()
                req.kv.cache_protected_len = 0
                adder.tree_cache.init_load_back.side_effect = lambda params: None
            result = adder.add_one_req(
                req, has_chunked_req=False, truncation_align_size=None
            )
            adder.cut_after_admission(has_chunked_req=False)
            return adder, req, result

        for reject in ("delayer", "tile", "load_back"):
            with self.subTest(reject=reject):
                adder, req, result = run(reject)
                self.assertEqual(result, AddReqResult.OTHER)
                self.assertEqual(adder.can_run_list, [])
                self.assertEqual(getattr(req, "policy_picked", None) or {}, {})
                self.assertEqual(self.rt._s4_tokens, 1.0)
                self.assertEqual(self.rt.counters["s2_truncations_s"], 0)
        with self.subTest(reject=None):
            adder, req, result = run(None)
            self.assertEqual(adder.can_run_list, [req])
            self.assertEqual(req.extend_len, 128)
            self.assertEqual(req.policy_picked, {128: "s"})
            self.assertEqual(self.rt._s4_tokens, 0.0)
            self.assertEqual(self.rt.counters["s2_truncations_s"], 1)

    def test_a_waiting_continuation_counts_no_cut(self):
        """A continuation whose last chunk finds no room waits; it is no cut
        candidate: nothing is counted and nothing is picked."""
        adder = self._adder()
        adder._request_slot_reserve_for_req = lambda req, extend_input_len=None: 1
        adder.memory_budget.can_allocate_prefill = lambda **kwargs: False
        req = self._req("wait", 300, ((256, "s"),))
        req.prefix_len = 200
        self.assertIs(adder.add_chunked_req(req), req)
        self.assertNotIn(req, adder.can_run_list)
        self.assertTrue(adder.chunked_req_waits)
        self.assertIsNone(adder.cut_after_admission(has_chunked_req=True))
        self.assertEqual(self.rt.counters["s2_truncations_s"], 0)
        self.assertNotIn(256, getattr(req, "policy_picked", None) or {})


class TestBoundaryEndToEnd(CustomTestCase):
    """One request through the scheduler's own steps on
    both tree cores. The adder cuts its final extend at h,
    ScheduleBatch's extend tracks the cut's end, the chunk is checkpointed
    (published and marked), the next pass continues the request and its
    final insert publishes the prompt end. The final tree equals the uncut
    one plus the extra state."""

    PROBES = (S2_PROMPT, S2_OTHER, S2_PROMPT[:12] + [1, 1, 1, 1], S2_PROMPT[:24])

    def _extend(self, cache, allocator, pool, req):
        """What prepare_for_extend and the forward leave for the tree: the
        extend's KV rows and its tracked state (the real tracker)."""
        if req.kv.req_pool_idx is None:
            acquire_rows(pool, pool.state, [req])
        start, end = req.prefix_len, req.extend_end
        pool.write(
            (req.kv.req_pool_idx, slice(start, end)), allocator.alloc(end - start)
        )
        req.kv.kv_committed_len = end
        req.kv.kv_allocated_len = end
        batch = ScheduleBatch(reqs=[req])
        batch.token_to_kv_pool_allocator = allocator
        batch.req_to_token_pool = pool
        batch.tree_cache = cache
        batch.model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(mamba_chunk_size=PAGE)
        )
        with patch(
            "sglang.srt.managers.schedule_batch.get_parallel",
            return_value=SimpleNamespace(dcp_enabled=False),
        ):
            entry = batch._mamba_radix_cache_v2_req_prepare_for_extend(req)
        self.assertTrue(entry.track_mask)
        return req.kv.mamba_last_track_seqlen

    def _serve(self, backend, kinds):
        rt = _reset_rt(True, boundary_kinds=frozenset(kinds), role_tokens=ROLES)
        cache, allocator, pool = _build(backend)
        self.assertTrue(rt.attach(cache))
        _intake(rt, 1.0)
        req = _new_req(S2_PROMPT)
        req.output_ids = array("q")
        req.init_next_round_input(cache)
        steps = []
        chunked = False
        while True:
            adder = PrefillAdder(
                page_size=PAGE,
                tree_cache=cache,
                token_to_kv_pool_allocator=allocator,
                running_batch=None,
                new_token_ratio=1.0,
                rem_input_tokens=1000,
                rem_chunk_tokens=1000,
            )
            if chunked:
                adder.add_chunked_req(req)
                adder.cut_after_admission(has_chunked_req=False)
            else:
                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                adder.cut_after_admission(has_chunked_req=False)
                cut = req.extend_end < len(S2_PROMPT)
                self.assertIs(adder.new_chunked_req, req if cut else None)
            self.assertEqual(adder.can_run_list, [req])
            tracked = self._extend(cache, allocator, pool, req)
            steps.append((req.prefix_len, req.extend_end, tracked))
            if req.extend_end < len(S2_PROMPT):
                checkpoint_kv_cache(req, cache)
                chunked = True
                continue
            req.finished_reason = FINISH_LENGTH(length=0)
            cache.checkpoint(req, up_to=len(S2_PROMPT))
            cache.unlock(req.lock)
            req.lock = None
            break
        tree = [
            (m.device_prefix_len + m.host_hit_length, m.full_kv_hit_length)
            for m in (_match(cache, k) for k in self.PROBES)
        ]
        return rt, cache, steps, tree

    def test_a_cut_request_leaves_the_uncut_tree_plus_its_state(self):
        out = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                _, _, steps, uncut = self._serve(backend, "")
                self.assertEqual(steps, [(0, 32, 32)])
                rt, cache, steps, cut = self._serve(backend, "h")
                # The cut at h (12), its tracked state, then the prompt end.
                self.assertEqual(steps, [(0, 12, 12), (12, 32, 32)])
                self.assertEqual(rt.counters["s2_truncations_h"], 1)
                self.assertEqual(rt.counters["s2_published_h"], 1)
                # The same KV everywhere; a state at 12 only in the cut tree.
                self.assertEqual([kv for _, kv in cut], [kv for _, kv in uncut])
                self.assertEqual([st for st, _ in uncut], [32, 0, 0, 0])
                self.assertEqual([st for st, _ in cut], [32, 12, 12, 12])
                node = _match(cache, S2_OTHER).last_device_node
                self.assertTrue(cache.tree_core.policy_pin_flags(node) & PIN_BOUNDARY)
                out[backend] = (steps, uncut, cut)
        _assert_parity(self, out)


class TestHookErrors(CustomTestCase):
    """Output-only bookkeeping (the writer rank's eviction
    drain, counters, histograms) never stops the scheduler; a tree-core call
    (rank-replicated state) still raises, on every rank alike."""

    def test_an_output_error_is_counted_and_a_tree_error_raises(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = reset_cache_policy_for_test(True)
                cache, allocator, pool = _build(backend)
                self.assertTrue(rt.attach(cache))
                _intake(rt, 1.0)
                rt.export_evictions = True  # as on the observer's writer rank
                rt.drain_evictions = MagicMock(side_effect=RuntimeError("drain"))
                rt.counters["releases"] = 63  # the next release drains
                req = _finish(cache, allocator, pool, P)
                rt.on_release(req)
                rt.drain_evictions.assert_called_once()
                self.assertEqual(rt.counters["policy_errors"], 1)
                # The release itself was recorded before the drain.
                self.assertEqual(
                    cache.tree_core.policy_stats_of(req.last_node)[7], CLASS_PROMPT_END
                )
                rt._count_admission = MagicMock(side_effect=ValueError("hist"))
                admitted = _admit(cache, rt, P + [5, 5, 5, 5])
                self.assertIsNotNone(admitted.policy_admission)
                self.assertEqual(rt.counters["policy_errors"], 2)
                rt._record_release = MagicMock(side_effect=RuntimeError("tree"))
                with self.assertRaisesRegex(RuntimeError, "tree"):
                    rt.on_release(req)


class TestCores(CustomTestCase):
    def test_the_rust_core_runs(self):
        """Visible when the parity tests compare nothing: a skip here means
        every tree test ran on the Python core only."""
        if "rust" not in BACKENDS:
            self.skipTest(RUST_MISSING)
        from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore

        cache, _, _ = _build("rust")
        self.assertEqual(cache._tree_core_backend, "rust")
        self.assertIsInstance(cache.tree_core, RustUnifiedTreeCore)


if __name__ == "__main__":
    unittest.main()
