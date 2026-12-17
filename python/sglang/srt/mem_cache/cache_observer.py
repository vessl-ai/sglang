"""Cache observation lines for tier and reuse studies (SGLANG_CACHE_OBS=1).

Writes one ``CACHEOBS {json}`` line to the engine log per finished request and
a summary line every SGLANG_CACHE_OBS_SUMMARY_S seconds, on the first rank of
the server only (tree decisions are rank-identical). Nothing is sent to the
client and no request field changes. Off, every hook returns at its first
line.

Per request (``kind=req``):
  dev/host/l3     tokens reused from GPU memory, DRAM and SSD (L3)
  recomp          input tokens the prefill computed
  kv_tree         longest prefix with KV in GPU memory or DRAM, ignoring the
                  Mamba state (MatchResult.full_kv_hit_length)
  state_miss      kv_tree - reused: KV was there but no state at or after it,
                  so those tokens were computed again
  l3_kv/l3_rest   L3 pages with KV / with KV and a state at the end (the hit),
                  l3_state_miss = (l3_kv - l3_rest) * page
  pf              this request's L3 prefetch outcome
  prev            the earlier request whose prompt ends at the node this one
                  matched first (same radix path), its end time and gap_s
  tail            prompt tail: role of the last message (observation = a
                  tool result, user, ...) and whether the assistant message
                  before it called a tool
  fork            requests with a branch only: at the last match before
                  admission, whether the node the KV walk ended on (anchor)
                  held a GPU state (dev) or a DRAM-only state (host), and
                  whether that node ends at the branch depth (at_branch)
  branch_tracked  the branch depth an extend tracked instead of its own
                  checkpoint (`branch_checkpoint`), if any
  fork_pub        a request that tracked its branch: the node its insert put
                  the branch state on, its depth, and whether that state has
                  a GPU copy (dev) and a DRAM copy (host) right after the
                  insert; dev without host means the insert skipped the
                  incremental backup (the node's write-through was pending)
                  and the state will not reach L3 unless
                  SGLANG_MAMBA_KEEP_FORK_STATES backs it up at the ack
Summary counters added by INF-1099 N1/N2: late_state_backup (fork states
backed up at a write-through ack), loaded_span_requery (L3-loaded spans looked
up again after their host nodes were evicted), loaded_span_lost (the same,
past the re-issue cap, so recomputed).
On decode the line carries finish (stop/length/abort), output length and
whether the output holds the tool-call token; join with prefill by ``room``.

With SGLANG_CACHE_POLICY_STATS=1 (INF-1099 stage 1) the prefill req line has
a ``reuse`` block (the admission's credit: anchor node, its depth, nodes
credited, whether the prompt continued past it, fan-out, admission count,
decayed count, and the gap since an earlier release stamped it) and the
summary has ``nodestats`` and ``policy`` blocks; see mem_cache/cache_policy.py.

Host eviction (summary ``evict``): for every node whose host KV is freed,
size (tokens), age (s since its pages reached DRAM), idle (s since their last
DRAM -> GPU load or arrival) and host_loads (DRAM -> GPU loads), as log2
histograms. Kept per host page, since the Rust tree core does not export node
statistics.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
from collections import OrderedDict, defaultdict
from typing import Any, Optional

import numpy as np
import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_TAIL_SCAN_TOKENS = 65536
_LEAF_INDEX_CAP = 200_000
_ROLE_TOKENS = ("<|system|>", "<|user|>", "<|assistant|>", "<|observation|>")
_TOOL_CALL_TOKENS = ("<tool_call>",)


def read_special_ids() -> dict[str, int]:
    """The role and tool-call token ids in the served model's tokenizer.json
    (``--tokenizer-path``, else ``--model-path``). Raises when the file cannot
    be read; `CacheObserver.special_ids` is the observer's best-effort form,
    and the cache policy calls this one, since a rule it needs must not turn
    off quietly (`cache_policy.glm_role_tokens`)."""
    from sglang.srt.runtime_context import get_server_args

    args = get_server_args()
    path = os.path.join(args.tokenizer_path or args.model_path, "tokenizer.json")
    try:
        with open(path) as f:
            added = json.load(f).get("added_tokens", [])
        wanted = set(_ROLE_TOKENS) | set(_TOOL_CALL_TOKENS)
        return {
            tok["content"]: int(tok["id"])
            for tok in added
            if tok.get("content") in wanted
        }
    except Exception as e:
        raise RuntimeError(f"cannot read {path}: {type(e).__name__}: {e}") from e


def _never_raises(fn):
    """Observation must never fail a cache path: log the first error, count
    the rest, and carry on."""

    def wrapper(self, *args, **kwargs):
        if not self.enabled:
            return None
        try:
            return fn(self, *args, **kwargs)
        except Exception:
            self.counters["obs_errors"] += 1
            if self.counters["obs_errors"] == 1:
                logger.exception("CACHEOBS hook %s failed", fn.__name__)
            return None

    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


def _log2_bin(x: float) -> int:
    if x <= 0:
        return -1
    return int(math.floor(math.log2(x)))


class _Hist:
    def __init__(self):
        self.bins: dict[int, int] = defaultdict(int)
        self.weighted: dict[int, int] = defaultdict(int)

    def add(self, value: float, weight: int = 1) -> None:
        b = _log2_bin(value)
        self.bins[b] += 1
        self.weighted[b] += weight

    def dump(self) -> dict:
        return {
            "n": {str(k): v for k, v in sorted(self.bins.items())},
            "tokens": {str(k): v for k, v in sorted(self.weighted.items())},
        }


class CacheObserver:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self._writer: Optional[bool] = None
        self._role: Optional[str] = None
        self.page_size = 1
        self.summary_s = float(envs.SGLANG_CACHE_OBS_SUMMARY_S.get())
        self._last_summary = time.time()
        self._special: Optional[dict[str, int]] = None
        self.leaf_index: "OrderedDict[Any, dict]" = OrderedDict()
        # Host KV page shadow: arrival time, last DRAM->GPU load, load count.
        self._born: Optional[np.ndarray] = None
        self._last_use: Optional[np.ndarray] = None
        self._uses: Optional[np.ndarray] = None
        self.ev_size = _Hist()
        self.ev_age = _Hist()
        self.ev_idle = _Hist()
        self.ev_uses: dict[int, int] = defaultdict(int)
        self.counters: dict[str, int] = defaultdict(int)
        # rid -> its L3 prefetch outcome, until the request is released.
        self._pending_pf: "OrderedDict[str, dict]" = OrderedDict()
        self.prefetch_stats_fn = None
        # Callables returning extra summary blocks (the cache policy's
        # nodestats/policy blocks, INF-1099 stage 1).
        self.summary_hooks: list = []

    # ---- setup ----

    def writer(self) -> bool:
        if self._writer is None:
            try:
                self._writer = (
                    not torch.distributed.is_initialized()
                    or torch.distributed.get_rank() == 0
                )
            except Exception:
                self._writer = True
        return self._writer

    def role(self) -> str:
        if self._role is None:
            try:
                from sglang.srt.runtime_context import get_disagg

                self._role = str(get_disagg().disaggregation_mode or "null")
            except Exception:
                self._role = "null"
        return self._role

    def attach_host_pool(self, num_tokens: int, page_size: int) -> None:
        if not self.enabled:
            return
        self.page_size = max(1, int(page_size))
        pages = int(num_tokens) // self.page_size + 1
        self._born = np.zeros(pages, dtype=np.float64)
        self._last_use = np.zeros(pages, dtype=np.float64)
        self._uses = np.zeros(pages, dtype=np.int32)

    def special_ids(self) -> dict[str, int]:
        if self._special is not None:
            return self._special
        ids: dict[str, int] = {}
        try:
            ids = read_special_ids()
        except Exception as e:  # observation only: never fail the engine
            logger.info("CACHEOBS special tokens unavailable: %s", e)
        self._special = ids
        return ids

    def emit(self, record: dict) -> None:
        if self.writer():
            logger.info(
                "CACHEOBS %s", json.dumps(record, separators=(",", ":"), default=str)
            )

    # ---- prompt tail ----

    def classify_tail(self, token_ids) -> dict:
        """Role of the last message before the generation prompt and whether
        the assistant message before that one holds a tool call."""
        sp = self.special_ids()
        if not sp or token_ids is None or len(token_ids) == 0:
            return {"last": None, "prev_tool_call": None}
        n = len(token_ids)
        start = max(0, n - _TAIL_SCAN_TOKENS)
        if hasattr(token_ids, "itemsize") and not isinstance(token_ids, list):
            arr = np.frombuffer(token_ids, dtype=np.int64)[start:]
        else:
            arr = np.asarray(token_ids[start:], dtype=np.int64)
        role_of = {
            sp[t]: t.strip("<|>") for t in _ROLE_TOKENS if t in sp
        }
        tool_ids = [sp[t] for t in _TOOL_CALL_TOKENS if t in sp]
        role_pos = np.nonzero(np.isin(arr, list(role_of)))[0]
        if len(role_pos) == 0:
            return {"last": None, "prev_tool_call": None}
        # The prompt ends with the generation prompt "<|assistant|>"; skip it.
        roles = [role_of[int(arr[p])] for p in role_pos]
        i = len(roles) - 1
        if roles[i] == "assistant":
            i -= 1
        if i < 0:
            return {"last": None, "prev_tool_call": None}
        last = roles[i]
        prev_tool = None
        # Walk back to the assistant message before the last message.
        j = i - 1
        while j >= 0 and roles[j] != "assistant":
            j -= 1
        if j >= 0 and tool_ids:
            seg = arr[role_pos[j] : role_pos[j + 1]]
            prev_tool = bool(np.isin(seg, tool_ids).any())
        return {"last": last, "prev_tool_call": prev_tool}

    # ---- request hooks ----

    @_never_raises
    def count(self, name: str, n: int = 1) -> None:
        if not self.enabled:
            return
        self.counters[name] += n

    @_never_raises
    def on_match(self, req, match_result, tree_cache=None) -> None:
        if not self.enabled:
            return
        req.obs_match = (
            int(match_result.full_kv_hit_length),
            match_result.last_visited_node_id,
            match_result.best_match_node,
        )
        branch = match_result.mamba_branching_seqlen
        anchor = match_result.last_visited_node_id
        if branch is None or anchor is None or tree_cache is None:
            req.obs_fork = None
            return
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

        tree_core = tree_cache.tree_core
        mamba = ComponentType.MAMBA
        req.obs_fork = {
            "dev": tree_core.get_component_device_value(anchor, mamba) is not None,
            "host": bool(tree_core.component_has_host_value_only(anchor, mamba)),
            "at_branch": int(match_result.full_kv_hit_length) == int(branch),
        }

    @_never_raises
    def on_branch_track(self, req, branch: int) -> None:
        if not self.enabled:
            return
        req.obs_branch_tracked = int(branch)

    @_never_raises
    def on_fork_publish(self, req, tree_cache, node_id, depth: int) -> None:
        """After a branch-tracking request's insert: where its branch state
        went and whether it has a DRAM copy."""
        if not self.enabled or getattr(req, "obs_branch_tracked", None) is None:
            return
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

        tree_core = tree_cache.tree_core
        mamba = ComponentType.MAMBA
        dev = tree_core.get_component_device_value(node_id, mamba) is not None
        if dev:
            # The backup spec carries a Mamba transfer only while the state has
            # no host copy.
            _, comp_xfers = tree_core.build_backup_spec(node_id)
            host = mamba not in comp_xfers
        else:
            host = bool(tree_core.component_has_host_value_only(node_id, mamba))
        req.obs_fork_pub = {
            "node": node_id,
            "depth": int(depth),
            "dev": dev,
            "host": host,
        }
        self.counters["fork_pub"] += 1
        if dev and not host:
            self.counters["fork_pub_without_host"] += 1

    @_never_raises
    def on_admit(self, req) -> None:
        """First extend of a request: the tier split is final here."""
        if not self.enabled or getattr(req, "obs_admit", None) is not None:
            return
        full_kv, anchor, _ = getattr(req, "obs_match", (0, None, None))
        now = time.time()
        prev = None
        if anchor is not None:
            prev = self.leaf_index.get(anchor)
        req.obs_admit = {
            "t_admit": now,
            "input": len(req.origin_input_ids),
            "reused": int(req.prefix_len),
            "dev": int(req.cached_tokens_device),
            "host": int(req.cached_tokens_host),
            "l3": int(req.cached_tokens_storage),
            "kv_tree": full_kv,
            "branch": req.mamba_branching_seqlen,
            "anchor": anchor,
            "fork": getattr(req, "obs_fork", None),
            "prev": (
                None
                if prev is None
                else {
                    "rid": prev["rid"],
                    "gap_s": round(now - prev["t_release"], 3),
                    "input": prev["input"],
                    "tail": prev["tail"],
                }
            ),
        }
        self.counters["admitted"] += 1
        if prev is not None:
            self.counters["prev_found"] += 1

    @_never_raises
    def on_prefetch(self, rid: str, info: dict) -> None:
        if not self.enabled:
            return
        self.counters["pf_" + info.get("outcome", "unknown")] += 1
        self._pending_pf[rid] = info
        if len(self._pending_pf) > 100_000:
            self._pending_pf.popitem(last=False)

    @_never_raises
    def on_release(self, req) -> None:
        if not self.enabled or not req.finished():
            return
        now = time.time()
        role = self.role()
        rec: dict[str, Any] = {
            "kind": "req",
            "role": role,
            "rid": req.rid,
            "room": req.bootstrap_room,
            "t_release": round(now, 3),
        }
        try:
            fr = req.finished_reason.to_json() if req.finished_reason else {}
            rec["finish"] = fr.get("type")
        except Exception:
            rec["finish"] = None
        if role == "decode":
            sp = self.special_ids()
            out = req.output_ids
            rec["output"] = len(out)
            tool_ids = [sp[t] for t in _TOOL_CALL_TOKENS if t in sp]
            if tool_ids and len(out):
                arr = np.frombuffer(out, dtype=np.int64)
                rec["tool_call"] = bool(np.isin(arr, tool_ids).any())
            self.emit(rec)
            self._maybe_summary()
            return
        adm = getattr(req, "obs_admit", None)
        tail = self.classify_tail(req.origin_input_ids)
        # The cache policy's release hook reads it instead of classifying again.
        req.obs_tail = tail
        if adm is not None:
            reused = adm["reused"]
            rec.update(
                {
                    "t_admit": round(adm["t_admit"], 3),
                    "input": adm["input"],
                    "dev": adm["dev"],
                    "host": adm["host"],
                    "l3": adm["l3"],
                    "recomp": adm["input"] - reused,
                    "kv_tree": adm["kv_tree"],
                    "state_miss": max(0, adm["kv_tree"] - reused),
                    "branch": adm["branch"],
                    "anchor": adm["anchor"],
                    "prev": adm["prev"],
                }
            )
            if adm.get("fork") is not None:
                rec["fork"] = adm["fork"]
            tracked = getattr(req, "obs_branch_tracked", None)
            if tracked is not None:
                rec["branch_tracked"] = tracked
            fork_pub = getattr(req, "obs_fork_pub", None)
            if fork_pub is not None:
                rec["fork_pub"] = fork_pub
            self.counters["input_tokens"] += adm["input"]
            self.counters["state_miss_tokens"] += rec["state_miss"]
        pf = self._pending_pf.pop(req.rid, None)
        if pf is not None:
            rec["pf"] = pf
            if "l3_kv_pages" in pf:
                rec["l3_kv"] = pf["l3_kv_pages"]
                rec["l3_rest"] = pf["l3_restorable_pages"]
                rec["l3_state_miss"] = max(
                    0, (pf["l3_kv_pages"] - pf["l3_restorable_pages"]) * self.page_size
                )
                self.counters["l3_state_miss_tokens"] += rec["l3_state_miss"]
        reuse = getattr(req, "policy_admission", None)
        if reuse is not None:
            from sglang.srt.mem_cache.cache_policy import CachePolicyRuntime

            rec["reuse"] = CachePolicyRuntime.req_block(req)
        leaf = getattr(req, "last_node", None)
        rec["leaf"] = leaf
        rec["tail"] = tail
        if leaf is not None:
            try:
                hash(leaf)
                self.leaf_index[leaf] = {
                    "rid": req.rid,
                    "t_release": now,
                    "input": len(req.origin_input_ids),
                    "tail": tail,
                }
                self.leaf_index.move_to_end(leaf)
                while len(self.leaf_index) > _LEAF_INDEX_CAP:
                    self.leaf_index.popitem(last=False)
            except TypeError:
                pass
        self.emit(rec)
        self._maybe_summary()

    # ---- host page shadow ----

    def _pages(self, host_indices: torch.Tensor) -> Optional[np.ndarray]:
        if self._born is None or host_indices is None or host_indices.numel() == 0:
            return None
        idx = host_indices.reshape(-1)[:: self.page_size].cpu().numpy() // self.page_size
        return idx[(idx >= 0) & (idx < len(self._born))]

    @_never_raises
    def on_host_write(self, host_indices: torch.Tensor) -> None:
        if not self.enabled:
            return
        pages = self._pages(host_indices)
        if pages is None:
            return
        now = time.time()
        self._born[pages] = now
        self._last_use[pages] = now
        self._uses[pages] = 0
        self.counters["host_write_tokens"] += int(host_indices.numel())

    @_never_raises
    def on_host_load(self, host_indices: torch.Tensor) -> None:
        if not self.enabled:
            return
        pages = self._pages(host_indices)
        if pages is None:
            return
        self._last_use[pages] = time.time()
        self._uses[pages] += 1
        self.counters["host_load_tokens"] += int(host_indices.numel())

    @_never_raises
    def on_host_kv_free(self, host_values) -> None:
        if not self.enabled:
            return
        now = time.time()
        for hv in host_values:
            pages = self._pages(hv)
            if pages is None or len(pages) == 0:
                continue
            size = int(hv.numel())
            born = self._born[pages]
            known = born > 0
            if known.any():
                age = now - float(born[known].min())
                idle = now - float(self._last_use[pages][known].max())
                uses = int(self._uses[pages].max())
            else:
                age, idle, uses = -1.0, -1.0, -1
            self.ev_size.add(size, size)
            self.ev_age.add(age, size)
            self.ev_idle.add(idle, size)
            self.ev_uses[min(uses, 16)] += size
            self.counters["host_evicted_nodes"] += 1
            self.counters["host_evicted_tokens"] += size
            self._born[pages] = 0
            self._uses[pages] = 0
        self._maybe_summary()

    # ---- summary ----

    def _maybe_summary(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_summary < self.summary_s:
            return
        self._last_summary = now
        rec = {
            "kind": "summary",
            "role": self.role(),
            "t": round(now, 3),
            "counters": dict(self.counters),
            "evict": {
                "size": self.ev_size.dump(),
                "age_s": self.ev_age.dump(),
                "idle_s": self.ev_idle.dump(),
                "host_loads_tokens": {str(k): v for k, v in sorted(self.ev_uses.items())},
            },
        }
        if self.prefetch_stats_fn is not None:
            try:
                rec["prefetch"] = dict(self.prefetch_stats_fn())
            except Exception:
                pass
        for hook in self.summary_hooks:
            try:
                rec.update(hook())
            except Exception:
                self.counters["obs_errors"] += 1
                if self.counters["obs_errors"] == 1:
                    logger.exception("CACHEOBS summary hook failed")
        self.emit(rec)


_OBSERVER: Optional[CacheObserver] = None


def get_cache_observer() -> CacheObserver:
    global _OBSERVER
    if _OBSERVER is None:
        _OBSERVER = CacheObserver(bool(envs.SGLANG_CACHE_OBS.get()))
    return _OBSERVER


def reset_cache_observer_for_test(enabled: bool) -> CacheObserver:
    global _OBSERVER
    _OBSERVER = CacheObserver(enabled)
    _OBSERVER._writer = True
    return _OBSERVER
