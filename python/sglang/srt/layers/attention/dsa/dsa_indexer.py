from __future__ import annotations

import base64
import contextlib
import datetime
import hashlib
import itertools
import json
import logging
import os
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Tuple, Union

import torch
from einops import rearrange

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.ops.attention.dsa.fp8_fused_writer_hip import (
    aiter_fused_fp8_qk_write,
    aiter_fused_fp8_writer_available,
    fused_fp8_writer_geometry_supported,
    prepare_aiter_rope_caches,
)
from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
from sglang.kernels.ops.attention.dsa.litetopk_prefill import (
    fp8_indexer_topk,
    is_fp8_indexer_supported,
)
from sglang.kernels.ops.attention.topk_page_table import topk_page_table_transform_
from sglang.kernels.ops.kvcache.dsa_fused_store_index_cache import (
    can_use_dsa_fused_store,
    fused_store_index_k_cache,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, is_fp8_fnuz
from sglang.srt.compilation.compilation_config import register_split_op
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_dcp import (
    dcp_all_gather_rows_,
    dcp_split_rows,
)
from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
    dcp_gather_request_rows,
    dcp_local_topk,
)
from sglang.srt.layers.attention.dsa import hc_order_replay as _hc_order
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import (
    BaseIndexerMetadata,
    DSAIndexerMetadata,
)
from sglang.srt.layers.attention.dsa.dsa_npu_indexer import DSANPUIndexerMixin
from sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph import (
    GRAPH_WEIGHTS_PROJ_LORA_ERROR,
    _is_in_piecewise_or_breakable_cuda_graph,
    bcg_dsa_indexer_prefill_split,
    pcg_dsa_indexer_prefill_split,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import (
    DSAPagedMQALogitsBackend,
)
from sglang.srt.layers.attention.dsa.utils import (
    aiter_can_use_preshuffle_paged_mqa,
    fp8_mqa_logits_bf16,
    gfx950_fused_indexer_runtime_ok,
    gfx950_model_shape_supported,
    hadamard_preserved,
    is_dsa_enable_prefill_cp,
    is_graph_dsa_split_op_surface,
    resolve_fp8_mqa_logits_fn,
    resolve_fp8_paged_mqa_logits_fn,
    resolve_num_sms,
    resolve_paged_mqa_logits_metadata_fn,
    use_bf16_indexer_logits,
)
from sglang.srt.layers.attention.graph_variants import DSA_DENSE
from sglang.srt.layers.attention.mqa_logits_utils import (
    MQA_LOGITS_BYTES_PER_ELEM,
    MQA_LOGITS_STATIC_SKIP_ELEMS,
    mqa_logits_budget_bytes,
    mqa_logits_free_mem_fraction,
    mqa_logits_should_chunk,
    mqa_logits_static_budget_bytes,
)
from sglang.srt.layers.layernorm import LayerNorm, RMSNorm
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.runtime_context import (
    get_device,
    get_exec,
    get_parallel,
    get_platform,
    get_schedule,
)
from sglang.srt.state_capturer.indexer_topk import (
    maybe_capture_indexer_topk,
)
from sglang.srt.utils import (
    ceil_align,
    is_cuda,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_npu,
    is_xpu,
    print_info_once,
)
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)
_FUSED_FP8_WRITER_LOGGED = False

_is_cuda = is_cuda()
_is_hip = is_hip()

# Every per-call decline in _gfx950_fused_decode falls through to the standard
# path, which is silent by construction. Without a trace, a config that turns
# the feature off -- rows past the row cap is the easy one to hit -- looks
# identical to one where it is on, and an A/B measures two identical arms.
_FUSED_DECLINE_LOGGED: set = set()


def _decline_fused(reason: str) -> None:
    """Log the first occurrence of each distinct decline reason, then stay quiet."""
    if reason not in _FUSED_DECLINE_LOGGED:
        _FUSED_DECLINE_LOGGED.add(reason)
        logger.info("gfx950 fused DSA indexer declined this call: %s", reason)


_is_npu = is_npu()
_is_xpu = is_xpu()

if not _is_npu:
    from sglang.kernels.ops.attention.dsa import (
        aiter_paged_mqa_logits,
        cutedsl_paged_mqa_logits,
        deepgemm_paged_mqa_logits_native,
        deepgemm_paged_mqa_logits_split,
    )
else:
    aiter_paged_mqa_logits = None
    cutedsl_paged_mqa_logits = None
    deepgemm_paged_mqa_logits_native = None
    deepgemm_paged_mqa_logits_split = None

if _is_cuda:
    from sglang.kernels.ops.attention.dsa import pick_dsl_expand
else:
    pick_dsl_expand = None

_use_aiter = envs.SGLANG_USE_AITER.get() and _is_hip
_is_fp8_fnuz = is_fp8_fnuz()
_is_gfx95_supported = is_gfx95_supported()
_use_aiter_gfx95 = _use_aiter and _is_gfx95_supported
_is_gfx1250_supported = is_gfx1250_supported()
# Whether the aiter preshuffle paged-MQA path (page_size=64 + Preshuffle=True +
# KVBlockSize=64) can be used. Falls back to the legacy page_size=1 / KVBlockSize=1
# path when the gluon kernel is unavailable (Triton<3.5 and no AOT bundle).
_use_aiter_preshuffle = aiter_can_use_preshuffle_paged_mqa()
if _use_aiter and not _use_aiter_preshuffle:
    logger.warning(
        "ROCm DSA indexer: aiter preshuffle paged-MQA path is unavailable "
        "(needs Triton>=3.5.0 or AITER_ENABLE_AOT_GLUON_PA_MQA_LOGITS=1); "
        "falling back to legacy page_size=1 / KVBlockSize=1 path."
    )
if _is_xpu:
    from sgl_kernel import fp8_mqa_logits as sgl_fp8_mqa_logits
    from sgl_kernel import fp8_paged_mqa_logits as sgl_fp8_paged_mqa_logits

if _use_aiter:
    from aiter.ops.cache import indexer_k_quant_and_cache
if _is_gfx95_supported:
    from sglang.srt.layers.attention.dsa import dsa_indexer_hip

from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.dcp.layout import dsa_shards_index_k, get_dcp_lens
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.rotary_embedding import get_rope_wrapper
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner import get_is_capture_mode

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool


DUAL_STREAM_TOKEN_THRESHOLD = 1024 if _is_cuda else 0
# decode rows up to which the merged [wk | weights_proj] GEMM uses tiny_gemm
# (cuBLAS beyond: same at 32 rows, faster at 48+ on B300)
_MERGED_K_GATE_MAX_M = 16

# --- hc INF-958 top-k compare (begin) ---
# Diagnostic, off unless SGLANG_HC_TOPK_COMPARE_DIR names a directory. Each
# process appends JSON lines to <dir>/rank<r>-pid<pid>.jsonl: per forward, which prefill
# top-k path (sampled-threshold lite top-k or the dense DeepGEMM path) each DSA
# layer took; on chosen layers that took the lite path, the keys it selected
# checked against DeepGEMM logits of sampled rows (test_fp8_indexer_topk's rule).
HC_TOPK_COMPARE_DIR_ENV = "SGLANG_HC_TOPK_COMPARE_DIR"
HC_TOPK_COMPARE_LAYERS_ENV = "SGLANG_HC_TOPK_COMPARE_LAYERS"
# Dense path only, also needs SGLANG_HC_TOPK_COMPARE_DIR: per request of an EXTEND call
# of a chosen layer whose length after the chunk is at least ROW_MIN_LEN, the scores of
# the request's last row just before top-k selection and what the selection returned.
HC_TOPK_ROW_MIN_LEN_ENV = "SGLANG_HC_TOPK_ROW_MIN_LEN"
HC_TOPK_ROW_LAYERS_ENV = "SGLANG_HC_TOPK_ROW_LAYERS"
HC_TOPK_ROW_MAX_ENV = "SGLANG_HC_TOPK_ROW_MAX"
HC_TOPK_ROW_MAX_DEFAULT = 16
HC_TOPK_TOL_REL = 1e-5  # of the row's max |finite logit|, as in the kernel test
HC_TOPK_TAIL_ROWS = 32
HC_TOPK_SPREAD_ROWS = 32
HC_TOPK_CHUNK_ROWS = 16


def hc_sample_rows(num_rows: int) -> List[int]:
    """The last HC_TOPK_TAIL_ROWS rows and HC_TOPK_SPREAD_ROWS rows evenly spaced
    over the rest; every row when there are at most their sum."""
    if num_rows <= HC_TOPK_TAIL_ROWS + HC_TOPK_SPREAD_ROWS:
        return list(range(num_rows))
    head = num_rows - HC_TOPK_TAIL_ROWS
    spread = [i * head // HC_TOPK_SPREAD_ROWS for i in range(HC_TOPK_SPREAD_ROWS)]
    return spread + list(range(head, num_rows))


def hc_topk_check(
    logits: torch.Tensor,
    selected: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Checks selected keys against reference logits, per row.

    ``logits`` fp32 ``[rows, keys]`` (-inf outside ``[ks, ke)``), ``selected``
    int ``[rows, topk]`` absolute key indices with -1 past
    ``n = min(topk, ke - ks)``. A row violates when a slot below ``n`` is
    outside ``[ks, ke)``, a slot at or past ``n`` is not -1, a key repeats, a
    selected key's logit is below the n-th largest minus ``tol``, or a key above
    the n-th largest plus ``tol`` is not selected, with ``tol`` = 1e-5 x the
    row's max |finite logit|. Returns per row: violating (bool), the number of
    selected keys outside the exact top-n (int64), and the largest distance from
    the n-th logit of a key in either set but not both, over ``tol`` (fp32, 0
    when the sets match)."""
    rows, keys = logits.shape
    device = logits.device
    sel = selected.long()
    ks = ks.long()[:, None]
    ke = ke.long()[:, None]
    n = (ke - ks).clamp(min=0, max=topk)
    slot = torch.arange(topk, device=device)[None, :]
    valid = slot < n
    inside = (sel >= ks) & (sel < ke)
    bad = (valid & ~inside).any(1) | (~valid & (sel != -1)).any(1)
    srt = torch.where(valid, sel, torch.full_like(sel, -1)).sort(dim=1).values
    bad |= ((srt[:, 1:] == srt[:, :-1]) & (srt[:, 1:] >= 0)).any(1)

    finite = torch.isfinite(logits)
    tol = HC_TOPK_TOL_REL * logits.masked_fill(~finite, 0).abs().amax(1, keepdim=True)
    k = min(topk, keys)
    ref_vals, ref_idx = logits.topk(k, dim=1)
    if k < topk:
        pad = topk - k
        ref_vals = torch.cat([ref_vals, ref_vals.new_full((rows, pad), -float("inf"))], 1)
        ref_idx = torch.cat([ref_idx, ref_idx.new_zeros((rows, pad))], 1)
    kth = ref_vals.gather(1, (n - 1).clamp(min=0))
    sel_ok = valid & inside
    safe = torch.where(sel_ok, sel, torch.zeros_like(sel))
    got = torch.where(
        sel_ok,
        logits.gather(1, safe),
        torch.full(sel.shape, float("inf"), dtype=logits.dtype, device=device),
    )
    bad |= ((got < kth - tol) & sel_ok).any(1)
    above = (finite & (logits > kth + tol)).sum(1)
    bad |= ((got > kth + tol) & sel_ok).sum(1) != above
    has_keys = n[:, 0] > 0

    ref_in = valid & has_keys[:, None]
    ref_safe = torch.where(ref_in, ref_idx, torch.zeros_like(ref_idx))
    # Membership by counting: masked-out slots add 0 at key 0 instead of overwriting it.
    ref_mask = torch.zeros((rows, keys), dtype=torch.int32, device=device)
    ref_mask.scatter_add_(1, ref_safe, ref_in.int())
    sel_mask = torch.zeros((rows, keys), dtype=torch.int32, device=device)
    sel_mask.scatter_add_(1, safe, sel_ok.int())
    sel_out = sel_ok & (ref_mask.gather(1, safe) == 0)
    ref_out = ref_in & (sel_mask.gather(1, ref_safe) == 0)
    swapped = sel_out.sum(1)
    zero = torch.zeros_like(got)
    gap = torch.maximum(
        torch.where(sel_out, (got - kth).abs(), zero).amax(1),
        torch.where(ref_out, (ref_vals - kth).abs(), zero).amax(1),
    )
    gap_over_tol = gap / tol[:, 0].clamp(min=torch.finfo(torch.float32).tiny)
    return bad, swapped, gap_over_tol


def _hc_finite_or_none(x: float) -> Optional[float]:
    return x if x == x and abs(x) != float("inf") else None


class _HcForward:
    __slots__ = ("seq", "key", "last_layer", "max_seq_len", "extend_rows", "num_keys", "lite", "dense", "rids")

    def __init__(self, seq: int, key: int, rids: List[str]):
        self.seq, self.key, self.rids = seq, key, rids
        self.last_layer = -1
        self.max_seq_len = self.extend_rows = self.num_keys = 0
        self.lite = self.dense = 0


class HcTopkCompare:
    """Per-process recorder; built once at import from the environment."""

    def __init__(self, directory: str, layers_env: Optional[str], lite_env: Optional[str],
                 row_min_len: Optional[int] = None, row_layers_env: Optional[str] = None,
                 row_max: int = HC_TOPK_ROW_MAX_DEFAULT):
        self.directory = directory
        self.layers_env = layers_env
        self.lite_env = lite_env
        self.row_min_len = row_min_len
        self.row_layers_env = row_layers_env
        self.row_max = row_max
        self.row_layers: Optional[frozenset] = None
        self.row_records = 0  # row and row_skipped lines asked for so far
        self.row_done = False
        self.dsa_layers: List[int] = []  # layer ids of the Indexers built in this process
        self.compare_layers: Optional[frozenset] = None
        self.last_dsa_layer: Optional[int] = None
        self.index_topk: Optional[int] = None
        self.stopped = False
        self.extra_meta: Dict[str, Any] = {}  # more keys for the meta line (hc INF-1074 split record)
        self._file = None
        self._seq = 0
        self._fwd: Optional[_HcForward] = None
        self._fwd_info = (0, 0, 0)  # forward_seq, max_seq_len, num_keys of the last call

    @classmethod
    def from_env(cls) -> Optional["HcTopkCompare"]:
        directory = os.environ.get(HC_TOPK_COMPARE_DIR_ENV)
        if not directory:
            return None
        return cls(
            directory,
            os.environ.get(HC_TOPK_COMPARE_LAYERS_ENV),
            os.environ.get("SGLANG_OPT_USE_PREFILL_LITE_TOPK"),
            cls._int_env(HC_TOPK_ROW_MIN_LEN_ENV, None),
            os.environ.get(HC_TOPK_ROW_LAYERS_ENV),
            cls._int_env(HC_TOPK_ROW_MAX_ENV, HC_TOPK_ROW_MAX_DEFAULT),
        )

    @staticmethod
    def _int_env(name: str, default: Optional[int]) -> Optional[int]:
        raw = os.environ.get(name)
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            logger.warning("%s=%r is not an integer: ignored", name, raw)
            return default

    def register_layer(self, layer_id: int) -> None:
        self.dsa_layers.append(layer_id)

    def _resolve_compare_layers(self) -> frozenset:
        if self.layers_env:
            return frozenset(int(x) for x in self.layers_env.replace(",", " ").split())
        layers = sorted(set(self.dsa_layers))
        if not layers:
            return frozenset()
        return frozenset((layers[0], layers[len(layers) // 2], layers[-1]))

    def _resolve_row_layers(self) -> frozenset:
        if self.row_min_len is None:
            return frozenset()
        if self.row_layers_env:
            try:
                return frozenset(int(x) for x in self.row_layers_env.replace(",", " ").split())
            except ValueError:
                logger.warning("%s=%r is not a list of layer numbers: no row records",
                               HC_TOPK_ROW_LAYERS_ENV, self.row_layers_env)
                return frozenset()
        return frozenset(sorted(set(self.dsa_layers))[:1])

    @staticmethod
    def _rank_info() -> Dict[str, Any]:
        """Every rank and size this process reads locally (no collectives). A
        read that raises is None, with the exception's repr in rank_errors."""
        info: Dict[str, Any] = {}
        errors: Dict[str, str] = {}

        def read(name, fn):
            try:
                info[name] = fn()
            except Exception as exc:
                info[name] = None
                errors[name] = repr(exc)

        def dist():
            if not torch.distributed.is_initialized():
                raise RuntimeError("torch.distributed is not initialized")
            return torch.distributed

        def tp():
            from sglang.srt.distributed import (
                get_tensor_model_parallel_rank,
                get_tensor_model_parallel_world_size,
            )

            return get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        read("global_rank", lambda: dist().get_rank())
        read("world_size", lambda: dist().get_world_size())
        read("tp_rank", lambda: tp()[0]())
        read("tp_size", lambda: tp()[1]())
        read("attn_tp_rank", lambda: get_parallel().attn_tp_rank)
        read("attn_tp_size", lambda: get_parallel().attn_tp_size)
        read("dcp_rank", lambda: get_parallel().attn_dcp_rank)
        read("dcp_size", lambda: get_parallel().attn_dcp_size)
        info["pid"] = os.getpid()
        info["rank_errors"] = errors
        return info

    def _open(self) -> None:
        info = self._rank_info()
        if info["global_rank"] is not None:
            rank, source = info["global_rank"], "global"
        elif info["tp_rank"] is not None:
            rank, source = info["tp_rank"], "tp"
        else:
            rank, source = None, "none"
        os.makedirs(self.directory, exist_ok=True)
        name = f"rank{'x' if rank is None else rank}-pid{info['pid']}.jsonl"
        path = os.path.join(self.directory, name)
        self._file = open(path, "a", encoding="utf-8")
        self._file.write(json.dumps({
            "kind": "meta",
            "t": self._now(),
            "rank": rank,
            "tp_size": info["tp_size"],
            "index_topk": self.index_topk,
            "dsa_layers": sorted(set(self.dsa_layers)),
            "compare_layers": sorted(self.compare_layers or ()),
            "lite_env": self.lite_env,
            "pid": info["pid"],
            "global_rank": info["global_rank"],
            "world_size": info["world_size"],
            "tp_rank": info["tp_rank"],
            "attn_tp_rank": info["attn_tp_rank"],
            "attn_tp_size": info["attn_tp_size"],
            "dcp_rank": info["dcp_rank"],
            "dcp_size": info["dcp_size"],
            "rank_errors": info["rank_errors"],
            "rank_source": source,
            "row_min_len": self.row_min_len,
            "row_layers": None if self.row_min_len is None else sorted(self.row_layers or ()),
            "row_max": None if self.row_min_len is None else self.row_max,
            "order_replay": _hc_order.ENABLED,
            **self.extra_meta,
        }) + "\n")
        logger.info(
            "%s applied: prefill top-k paths of global_rank %s tp_rank %s pid %d go to %s%s",
            HC_TOPK_COMPARE_DIR_ENV, info["global_rank"], info["tp_rank"], info["pid"], path,
            f" rank_errors {info['rank_errors']}" if info["rank_errors"] else "",
        )

    def _write(self, record: dict) -> None:
        if self.stopped:
            return
        try:
            if self._file is None:
                self._open()
            self._file.write(json.dumps(record) + "\n")
            self._file.flush()
        except Exception as exc:
            self.stopped = True
            logger.warning("%s: recording stopped: %r", HC_TOPK_COMPARE_DIR_ENV, exc)

    @staticmethod
    def _now() -> str:
        return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")

    def _flush_forward(self) -> None:
        f, self._fwd = self._fwd, None
        if f is None:
            return
        self._write({
            "kind": "forward",
            "t": self._now(),
            "forward_seq": f.seq,
            "max_seq_len": f.max_seq_len,
            "extend_rows": f.extend_rows,
            "num_keys": f.num_keys,
            "lite_calls": f.lite,
            "dense_calls": f.dense,
            "rids": f.rids,
        })

    def on_call(self, forward_batch, layer_id: int, lite: bool, max_seq_len: int,
                q_offset: int, k_offset: int, index_topk: int) -> bool:
        """Counts one EXTEND top-k call; True when this call should be compared."""
        if _hc_order.ENABLED:
            _hc_order.set_link(None)  # a link never outlives the call it came from
        if self.stopped or get_is_capture_mode():
            return False
        if self.compare_layers is None:
            self.compare_layers = self._resolve_compare_layers()
            self.row_layers = self._resolve_row_layers()
            self.last_dsa_layer = max(self.dsa_layers) if self.dsa_layers else None
            self.index_topk = index_topk
        key = id(forward_batch)
        f = self._fwd
        if f is not None and (f.key != key or layer_id <= f.last_layer):
            self._flush_forward()
            f = None
        if f is None:
            self._seq += 1
            f = self._fwd = _HcForward(self._seq, key, list(getattr(forward_batch, "rids", None) or []))
        f.last_layer = layer_id
        f.max_seq_len = max(f.max_seq_len, int(max_seq_len))
        f.extend_rows = max(f.extend_rows, int(q_offset))
        f.num_keys = max(f.num_keys, int(k_offset))
        if lite:
            f.lite += 1
        else:
            f.dense += 1
        compare = lite and layer_id in self.compare_layers
        self._fwd_info = (f.seq, int(max_seq_len), int(k_offset))
        if layer_id == self.last_dsa_layer:
            self._flush_forward()
        return compare

    def _row_skipped(self, reason: str, **fields) -> None:
        self._write({"kind": "row_skipped", "t": self._now(), "forward_seq": self._fwd_info[0],
                     "reason": reason, **fields})

    def row_targets(self, forward_batch, metadata, layer_id: int, lite: bool, q_offset: int,
                    unsupported: bool = False) -> Optional["_HcRowCapture"]:
        """Called right after on_call. The capture of this dense call's target rows, or None."""
        if (self.row_min_len is None or self.stopped or self.row_layers is None
                or layer_id not in self.row_layers or get_is_capture_mode()):
            return None
        if self.row_done:
            if _hc_order.ENABLED:
                self._link_after_done(forward_batch, layer_id, q_offset)
            return None
        try:
            extend = forward_batch.extend_seq_lens_cpu
            prefix = forward_batch.extend_prefix_lens_cpu
            if extend is None or prefix is None or len(extend) != len(prefix) or sum(extend) != q_offset:
                self.row_done = True
                self._row_skipped("layout", layer=layer_id, q_offset=q_offset)
                return None
            rids = list(getattr(forward_batch, "rids", None) or [])
            targets = []
            capped = False
            first_row = 0
            for i, (pre, ext) in enumerate(zip(prefix, extend)):
                qpos = pre + ext - 1
                if ext > 0 and qpos + 1 >= self.row_min_len:
                    if self.row_records >= self.row_max:
                        self.row_done = True
                        self._row_skipped("max", layer=layer_id, row_max=self.row_max)
                        capped = True
                        break
                    self.row_records += 1
                    targets.append({
                        "rid": rids[i] if i < len(rids) else None, "row": first_row + ext - 1,
                        "qpos": qpos, "seq_len": qpos + 1, "extend_prefix_len": pre,
                        "extend_len": ext, "input_offset": first_row,
                    })
                first_row += ext
            if not targets:
                if capped and _hc_order.ENABLED:
                    _hc_order.set_link(_hc_order.Link(self, self._fwd_info[0], layer_id, self.index_topk, [
                        _hc_order.Target(None, -1, -1, None, None, "row record skipped: max")]))
                return None
            skip = "lite" if lite else "non_cuda" if unsupported else None
            if skip is not None:
                for t in targets:
                    self._row_skipped(skip, layer=layer_id, rid=t["rid"], row=t["row"],
                                      qpos=t["qpos"], seq_len=t["seq_len"])
                if _hc_order.ENABLED:
                    _hc_order.set_link(_hc_order.Link(self, self._fwd_info[0], layer_id, self.index_topk, [
                        _hc_order.Target(t["rid"], t["row"], t["qpos"], None, None, f"row record skipped: {skip}")
                        for t in targets]))
                return None
            for t in targets:
                ids = forward_batch.input_ids[t["input_offset"]: t["input_offset"] + t["extend_len"]]
                t["input_sha256"] = hashlib.sha256(
                    ids.detach().to(torch.int64).cpu().contiguous().numpy().tobytes()
                ).hexdigest()
            return _HcRowCapture(self, self._fwd_info[0], layer_id, targets, metadata, self.index_topk)
        except Exception as exc:
            self._row_failed(exc)
            return None

    def _link_after_done(self, forward_batch, layer_id: int, q_offset: int) -> None:
        """Row recording has ended (cap or failure): a call that would have had a target says so."""
        try:
            extend, prefix = forward_batch.extend_seq_lens_cpu, forward_batch.extend_prefix_lens_cpu
            if extend is None or prefix is None or len(extend) != len(prefix) or sum(extend) != q_offset:
                return
            rids = list(getattr(forward_batch, "rids", None) or [])
            first_row, targets = 0, []
            for i, (pre, ext) in enumerate(zip(prefix, extend)):
                if ext > 0 and pre + ext >= self.row_min_len:
                    targets.append(_hc_order.Target(
                        rids[i] if i < len(rids) else None, first_row + ext - 1, pre + ext - 1, None, None,
                        "row record ended before this call"))
                first_row += ext
            if targets:
                _hc_order.set_link(_hc_order.Link(self, self._fwd_info[0], layer_id, self.index_topk, targets))
        except Exception:
            pass

    def _row_failed(self, exc: Exception) -> None:
        self.row_done = True
        self._row_skipped("error", error=repr(exc))

    def compare(self, indexer, layer_id: int, q_fp8, weights, k_fp8, k_scale,
                ks, ke, metadata, out: torch.Tensor) -> None:
        """``out`` is the lite path's top-k rows of this call (read only)."""
        seq, max_seq_len, k_offset = self._fwd_info
        rows_list = hc_sample_rows(out.shape[0])
        if not rows_list:
            return
        try:
            paged = metadata.topk_transform_method == TopkTransformMethod.PAGED
            rows = torch.tensor(rows_list, dtype=torch.long, device=out.device)
            q, w = q_fp8[rows], weights[rows]
            ks_r, ke_r = ks[rows], ke[rows]
            mismatch = None
            if paged:
                # The output went through the page table, which does not invert:
                # select the sampled rows again (the kernel works per row), map
                # them the same way, and count rows whose keys differ from the output.
                raw = fp8_indexer_topk(q, w, k_fp8, k_scale, ks_r, ke_r, indexer.index_topk)
                mapped = raw.clone()
                topk_page_table_transform_(
                    mapped,
                    metadata.get_page_table_64(),
                    metadata.get_token_to_batch_idx()[rows],
                    metadata.attn_metadata.page_size,
                )
                mismatch = (mapped.sort(dim=1).values != out[rows].sort(dim=1).values).any(1).sum()
                raw = raw.long()
            else:
                raw = out[rows].long()
                offsets = metadata.attn_metadata.topk_indices_offset
                if offsets is not None:
                    raw = torch.where(raw >= 0, raw - offsets[rows].long()[:, None], raw)
            selected = torch.where(raw >= 0, raw + ks_r.long()[:, None], raw)
            q_pad, w_pad, _ = indexer._pad_heads_for_deep_gemm(q, w)
            parts = []
            # A few rows at a time: logits and key masks are [rows, keys].
            for lo in range(0, len(rows_list), HC_TOPK_CHUNK_ROWS):
                hi = lo + HC_TOPK_CHUNK_ROWS
                logits = resolve_fp8_mqa_logits_fn()(
                    q_pad[lo:hi], (k_fp8, k_scale), w_pad[lo:hi], ks_r[lo:hi], ke_r[lo:hi],
                    clean_logits=True,
                ).float()
                parts.append(hc_topk_check(
                    logits, selected[lo:hi], ks_r[lo:hi], ke_r[lo:hi], indexer.index_topk
                ))
                del logits
            bad, swapped, gap = (torch.cat(x) for x in zip(*parts))
            stats = torch.stack([
                bad.sum().float(),
                (swapped > 0).sum().float(),
                swapped.max().float(),
                gap.max().float(),
                (mismatch if mismatch is not None else bad.new_zeros(())).float(),
            ]).tolist()
        except Exception as exc:
            self.compare_layers = frozenset()
            logger.warning("%s: compare failed, no more compares: %r", HC_TOPK_COMPARE_DIR_ENV, exc)
            return
        self._write({
            "kind": "compare",
            "t": self._now(),
            "forward_seq": seq,
            "layer": layer_id,
            "rows_checked": len(rows_list),
            "rows_violating": int(stats[0]),
            "rows_swapped": int(stats[1]),
            "swapped_max": int(stats[2]),
            "max_gap_over_tol": _hc_finite_or_none(stats[3]),
            "num_keys": k_offset,
            "max_seq_len": max_seq_len,
            # PAGED only: rows whose re-selected keys, page-mapped, differ from the output.
            "rows_output_mismatch": int(stats[4]) if paged else None,
        })


def _hc_fn_name(fn) -> Dict[str, Any]:
    return {"module": getattr(fn, "__module__", None), "qualname": getattr(fn, "__qualname__", None)}


def _hc_logits_fn_name() -> Dict[str, Any]:
    """The function the CUDA branch's Indexer._mqa_logits calls."""
    return _hc_fn_name(fp8_mqa_logits_bf16 if use_bf16_indexer_logits() else resolve_fp8_mqa_logits_fn())


def _hc_topk_cfg(metadata) -> Dict[str, Any]:
    """What chooses the top-k kernel, each read on its own so one failure keeps the rest."""
    cfg: Dict[str, Any] = {}
    reads = {
        "topk_backend": lambda: metadata.topk_backend.value,
        "force_unfused_topk": lambda: metadata.force_unfused_topk,
        "packed_extend_topk": lambda: metadata.packed_extend_topk,
        "dsa_fuse_topk": lambda: envs.SGLANG_DSA_FUSE_TOPK.get(),
        "use_topk_v2": lambda: envs.SGLANG_OPT_USE_TOPK_V2.get(),
        "topk_v2_mode": lambda: envs.SGLANG_TOPK_V2_MODE.get(),
        "flashinfer_deterministic": lambda: envs.SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC.get(),
        "flashinfer_tie_break": lambda: envs.SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK.get(),
        "topk_offsets_rows": lambda: int(metadata.attn_metadata.topk_indices_offset.shape[0]),
    }
    for name, read in reads.items():
        try:
            cfg[name] = read()
        except Exception as exc:
            cfg[name] = {"error": repr(exc)}
    return cfg


class _HcRowCapture:
    """The target rows of one dense call of a row layer. before() copies the scores
    of the rows this rank computes (after masking, before top-k selection), after()
    reads the selection, finish() writes one row line per target. A failure in any
    step is written once as row_skipped/error and ends row recording; it never
    reaches the forward."""

    def __init__(self, rec: HcTopkCompare, seq: int, layer: int, targets: List[dict], metadata,
                 index_topk: Optional[int]):
        self.rec, self.seq, self.layer, self.targets = rec, seq, layer, targets
        self.index_topk = index_topk
        self.method = getattr(metadata.topk_transform_method, "name", str(metadata.topk_transform_method))
        self.offsets = metadata.attn_metadata.topk_indices_offset
        self.metadata = metadata
        try:  # the unfused top-k returns window positions, the fused one adds topk_indices_offset
            self.unfused = bool(metadata.force_unfused_topk) or not envs.SGLANG_DSA_FUSE_TOPK.get()
        except Exception:
            self.unfused = False
        self.error: Optional[Exception] = None
        self.split = False
        self.row_lo = self.row_hi = 0
        self.need_chunk = False
        self.snap: Dict[int, dict] = {}  # row -> what this rank saw of it

    def _guard(self, fn, *args) -> None:
        if self.error is not None:
            return
        try:
            fn(*args)
        except Exception as exc:
            self.error = exc

    def layout(self, split: bool, row_lo: int, row_hi: int, need_chunk: bool) -> None:
        self.split, self.row_lo, self.row_hi, self.need_chunk = split, row_lo, row_hi, need_chunk

    def before(self, logits: torch.Tensor, ks: torch.Tensor, lengths: torch.Tensor, lo: int) -> None:
        """``logits`` holds global rows [lo, lo + len); call after masking, before the top-k."""
        self._guard(self._before, logits, ks, lengths, lo)

    def _before(self, logits, ks, lengths, lo) -> None:
        for t in self.targets:
            i = t["row"] - lo
            if 0 <= i < logits.shape[0]:
                start = int(ks[i])
                end = min(start + int(lengths[i]), logits.shape[1])
                v = logits[i, start:end].detach().contiguous()
                self.snap[t["row"]] = {
                    "valid_lo": start, "valid_hi": end, "dtype": str(v.dtype).replace("torch.", ""),
                    "bytes": v.view(torch.uint8).cpu().numpy().tobytes(),
                    "chunk_start": lo, "chunk_end": lo + logits.shape[0],
                    "logits_shape": list(logits.shape), "logits_stride": list(logits.stride()),
                }

    def after(self, raw: torch.Tensor, lo: int) -> None:
        """``raw`` is what topk_transform returned for global rows [lo, lo + len)."""
        self._guard(self._after, raw, lo)

    def _after(self, raw, lo) -> None:
        for t in self.targets:
            s = self.snap.get(t["row"])
            if s is None or "out_raw" in s or not lo <= t["row"] < lo + raw.shape[0]:
                continue
            out = raw[t["row"] - lo].tolist()
            s["out_raw"] = out
            s["out_logical"], s["out_logical_reason"] = self._to_logical(out, t["row"])

    def _to_logical(self, out: List[int], row: int) -> Tuple[Optional[List[int]], Optional[str]]:
        """The returned keys of ``row`` as positions in the request, and why not when they cannot be."""
        if self.unfused:
            return list(out), "unfused"
        if self.method != "RAGGED":
            return None, "paged"
        if self.offsets is None:
            return None, "no_offsets"
        off = int(self.offsets[row])
        return [x - off if x >= 0 else x for x in out], None

    def finish(self, topk_result: torch.Tensor) -> None:
        """``topk_result`` is the call's result for rows [0, q_offset), after any gather."""
        self._guard(self._finish, topk_result)
        if self.error is not None:
            self.rec._row_failed(self.error)

    def _finish(self, topk_result) -> None:
        common = {
            "split": self.split, "row_lo": self.row_lo, "row_hi": self.row_hi,
            "need_chunk": self.need_chunk, "logits_fn": _hc_logits_fn_name(), "method": self.method,
            "topk_env": {k: v for k, v in sorted(os.environ.items()) if "TOPK" in k},
            "topk_cfg": _hc_topk_cfg(self.metadata), "index_topk": self.index_topk,
        }
        for t in self.targets:
            s = self.snap.get(t["row"])
            owner = s is not None
            raw = s["bytes"] if owner else None
            self.rec._write({
                "kind": "row", "t": self.rec._now(), "forward_seq": self.seq, "layer": self.layer,
                **{k: v for k, v in t.items() if k != "input_offset"},
                **common,
                "chunk_start": s["chunk_start"] if owner else None,
                "chunk_end": s["chunk_end"] if owner else None,
                "owner": owner,
                "valid_lo": s["valid_lo"] if owner else None,
                "valid_hi": s["valid_hi"] if owner else None,
                "keys": s["valid_hi"] - s["valid_lo"] if owner else None,
                "scores_dtype": s["dtype"] if owner else None,
                "scores_b64": base64.b64encode(raw).decode("ascii") if owner else None,
                "scores_sha256": hashlib.sha256(raw).hexdigest() if owner else None,
                "logits_shape": s["logits_shape"] if owner else None,
                "logits_stride": s["logits_stride"] if owner else None,
                "out_raw": s.get("out_raw") if owner else None,
                "out_logical": s.get("out_logical") if owner else None,
                "out_logical_reason": s.get("out_logical_reason") if owner else None,
                # Only the chunked paths return through topk_result: the one-shot path's result is out_raw.
                "out_gathered": topk_result[t["row"]].tolist() if self.split else None,
            })
        if _hc_order.ENABLED:
            self._link_targets(topk_result)

    def _link_targets(self, topk_result) -> None:
        """Hands each target's request-position order to this layer's attention call. Every rank
        has the gathered rows, so a split call converts them the way out_logical is converted."""
        targets = []
        for t in self.targets:
            s = self.snap.get(t["row"])
            if self.split:
                order, why = self._to_logical(topk_result[t["row"]].tolist(), t["row"])
            else:
                order, why = (s["out_logical"], s["out_logical_reason"]) if s is not None else (None, "no snapshot")
            offset = 0
            if order is not None and not self.unfused and self.offsets is not None:
                offset = int(self.offsets[t["row"]])
            targets.append(_hc_order.Target(
                t["rid"], t["row"], t["qpos"], t["input_sha256"], order,
                None if order is not None else
                f"unsupported: the top-k method is {self.method}" if why == "paged" else f"no logical order: {why}",
                offset))
        _hc_order.set_link(_hc_order.Link(self.rec, self.seq, self.layer, self.index_topk, targets))


_HC_TOPK_COMPARE: Optional[HcTopkCompare] = HcTopkCompare.from_env()
# --- hc INF-958 top-k compare (end) ---

# --- hc INF-1074 split record (begin) ---
# Diagnostic on top of the INF-958 recorder: with SGLANG_HC_TOPK_COMPARE_DIR and
# SGLANG_HC_DSA_SPLIT_LAYERS (layer numbers) set, each dense prefill call of a listed
# layer whose batch holds at least SGLANG_HC_DSA_SPLIT_MIN_REQS requests appends one
# "split" line to the rank file: the requests in batch order, this rank's row range of
# the attn-TP split, the logits budget it used and the chunks it actually ran. Only
# values already on the host are read; nothing is synchronized and no result changes.
HC_DSA_SPLIT_LAYERS_ENV = "SGLANG_HC_DSA_SPLIT_LAYERS"
HC_DSA_SPLIT_MIN_REQS_ENV = "SGLANG_HC_DSA_SPLIT_MIN_REQS"
HC_DSA_SPLIT_MAX_ENV = "SGLANG_HC_DSA_SPLIT_MAX"
HC_DSA_SPLIT_MIN_REQS_DEFAULT = 2
HC_DSA_SPLIT_MAX_DEFAULT = 32


def _hc_split_reads(reads: Dict[str, Any]) -> Dict[str, Any]:
    """Each value read on its own, so one failure keeps the rest."""
    out: Dict[str, Any] = {}
    for name, read in reads.items():
        try:
            out[name] = read()
        except Exception as exc:
            out[name] = {"error": repr(exc)}
    return out


def _hc_split_reason(indexer, forward_batch, q_offset: int) -> str:
    """Why Indexer._indexer_tp_split returned None, tested in its order."""
    if not (_is_cuda or _is_gfx95_supported):
        return "not_cuda"
    if indexer.tp_split_min_rows is None:
        return "no_min_rows"
    if indexer.dsa_enable_prefill_cp or is_cp_active(forward_batch):
        return "prefill_cp"
    if (get_is_capture_mode() and not _is_gfx95_supported) or (
        torch.cuda.is_current_stream_capturing()
    ):
        return "capture"
    group = get_parallel().attn_tp_group
    tp = group.world_size
    if tp <= 1:
        return "tp1"
    if q_offset < max(tp, indexer.tp_split_min_rows):
        return "few_rows"
    return "no_pynccl"


class HcSplitCall:
    """One recorded call: begin() fills the header, chunk() adds each chunk the call
    ran, finish() writes the line."""

    def __init__(self, rec: "HcSplitRecord", header: Dict[str, Any]):
        self.rec, self.header = rec, header
        self.chunks: List[list] = []
        self.path: Optional[str] = None
        self.max_rows: Optional[int] = None

    def route(self, path: str, max_rows: Optional[int]) -> None:
        self.path, self.max_rows = path, max_rows

    def chunk(self, start: int, end: int, logits: torch.Tensor) -> None:
        if self.rec.done:
            return
        try:
            self.chunks.append([start, end, str(logits.dtype), int(logits.shape[0]),
                                int(logits.shape[1]), int(logits.stride(0))])
        except Exception as exc:
            self.rec.fail(exc)

    def finish(self) -> None:
        self.rec.finish(self)


class HcSplitRecord:
    """Per-process state of the split record; built once at import from the environment."""

    def __init__(self, compare: HcTopkCompare, layers: frozenset, min_reqs: int, max_lines: int):
        self.compare, self.layers = compare, layers
        self.min_reqs, self.max_lines = min_reqs, max_lines
        self.call_seq: Dict[int, int] = {}
        self.lines = 0
        self.done = False  # the cap was reached or a record failed: nothing more is written

    @classmethod
    def from_env(cls, compare: HcTopkCompare) -> Tuple[Optional["HcSplitRecord"], Dict[str, Any]]:
        """The recorder (None when off) and the keys it adds to the meta line."""
        meta: Dict[str, Any] = {
            "dsa_split_layers": None, "dsa_split_min_reqs": None, "dsa_split_max": None}
        raw = os.environ.get(HC_DSA_SPLIT_LAYERS_ENV)
        if not raw:
            return None, meta
        try:
            layers = frozenset(int(x) for x in raw.replace(",", " ").split())
        except ValueError:
            logger.warning("%s=%r is not a list of layer numbers: no split records",
                           HC_DSA_SPLIT_LAYERS_ENV, raw)
            meta["dsa_split_error"] = f"{HC_DSA_SPLIT_LAYERS_ENV}={raw!r} is not a list of layer numbers"
            return None, meta
        min_reqs = HcTopkCompare._int_env(HC_DSA_SPLIT_MIN_REQS_ENV, HC_DSA_SPLIT_MIN_REQS_DEFAULT)
        max_lines = HcTopkCompare._int_env(HC_DSA_SPLIT_MAX_ENV, HC_DSA_SPLIT_MAX_DEFAULT)
        meta.update(dsa_split_layers=sorted(layers), dsa_split_min_reqs=min_reqs,
                    dsa_split_max=max_lines)
        return cls(compare, layers, min_reqs, max_lines), meta

    def fail(self, exc: Exception) -> None:
        if self.done:
            return
        self.done = True
        self.compare._write({"kind": "split_skipped", "t": self.compare._now(),
                             "reason": "error", "error": repr(exc)})

    def begin(self, indexer, forward_batch, metadata, layer_id: int, batch_size: int,
              q_offset: int, k_offset: int, device_index: int, tp_split, row_lo: int, row_hi: int,
              need_chunk: bool, budget_bytes: int, hip_dcp_split: bool) -> Optional[HcSplitCall]:
        """Called once the call's rows and budget are known; None when not recorded."""
        if layer_id not in self.layers or batch_size < self.min_reqs or self.done:
            return None
        if self.compare.stopped or get_is_capture_mode():
            return None
        seq = self.call_seq.get(layer_id, 0)
        self.call_seq[layer_id] = seq + 1
        if self.lines >= self.max_lines:
            self.done = True
            self.compare._write({"kind": "split_skipped", "t": self.compare._now(),
                                 "reason": "max", "layer": layer_id, "max": self.max_lines})
            return None
        try:
            return HcSplitCall(self, self._header(
                indexer, forward_batch, metadata, layer_id, seq, q_offset, k_offset, device_index,
                tp_split, row_lo, row_hi, need_chunk, budget_bytes, hip_dcp_split))
        except Exception as exc:
            self.fail(exc)
            return None

    def _header(self, indexer, forward_batch, metadata, layer_id, seq, q_offset, k_offset,
                device_index, tp_split, row_lo, row_hi, need_chunk, budget_bytes,
                hip_dcp_split) -> Dict[str, Any]:
        n = len(forward_batch.extend_seq_lens_cpu)
        rids = list(getattr(forward_batch, "rids", None) or [])
        indexer_lens = metadata.get_indexer_seq_len_cpu()
        reqs = [{
            "rid": rids[i] if i < len(rids) else None,
            "extend_len": int(forward_batch.extend_seq_lens_cpu[i]),
            "seq_len": int(forward_batch.seq_lens_cpu[i]),
            "indexer_seq_len": int(indexer_lens[i]),
        } for i in range(n)]
        bounds = sizes = reason = None
        if tp_split is not None:
            bounds = indexer._indexer_tp_split_bounds(
                seq_lens_cpu=forward_batch.seq_lens_cpu,
                extend_lens=forward_batch.extend_seq_lens_cpu,
                q_offset=q_offset,
                tp=tp_split.group.world_size,
            )
            sizes = list(tp_split.rows_per_rank)
        elif hip_dcp_split:
            reason = "hip_dcp"
        else:
            reason = _hc_split_reason(indexer, forward_batch, q_offset)
        cached = indexer._mqa_logits_budget_bytes.get(device_index)
        fwd_seq = self.compare._fwd_info[0]
        header: Dict[str, Any] = {
            "kind": "split", "layer": layer_id, "call_seq": seq,
            "forward_seq": fwd_seq if fwd_seq else None,
            **_hc_split_reads({
                "rank": lambda: get_parallel().attn_tp_group.rank_in_group,
                "tp": lambda: get_parallel().attn_tp_group.world_size,
                "global_rank": lambda: torch.distributed.get_rank(),
                "dcp_size": lambda: get_parallel().attn_dcp_size,
                "dcp_rank": lambda: get_parallel().attn_dcp_rank,
                "shards_index_k": lambda: dsa_shards_index_k(),
            }),
            "reqs": reqs,
            "q_offset": q_offset, "k_offset": k_offset, "index_topk": indexer.index_topk,
            "bytes_per_elem": indexer._MQA_LOGITS_BYTES_PER_ELEM,
            "static_skip_elems": MQA_LOGITS_STATIC_SKIP_ELEMS,
            "tp_split": tp_split is not None, "bounds": bounds, "sizes": sizes,
            "tp_split_reason": reason, "tp_split_min_rows": indexer.tp_split_min_rows,
            "row_lo": row_lo, "row_hi": row_hi,
            "need_chunk": need_chunk, "budget_bytes": budget_bytes, "budget_cached": cached,
            **_hc_split_reads({
                "static_budget_bytes": lambda: mqa_logits_static_budget_bytes(device_index=device_index),
                "total_memory": lambda: torch.cuda.get_device_properties(device_index).total_memory,
                "mem_fraction_static": lambda: get_schedule().mem_fraction_static,
                "free_mem_fraction": lambda: mqa_logits_free_mem_fraction(),
            }),
            "logits_fn": _hc_split_reads({"fn": _hc_logits_fn_name})["fn"],
            "topk_method": getattr(metadata.topk_transform_method, "name",
                                   str(metadata.topk_transform_method)),
            "topk_fused": _hc_split_reads({"v": lambda: envs.SGLANG_DSA_FUSE_TOPK.get()})["v"],
            "topk_env": {k: v for k, v in sorted(os.environ.items()) if "TOPK" in k},
            **_hc_split_reads({
                "topk_backend": lambda: type(metadata.topk_backend).__name__,
                "topk_backend_value": lambda: metadata.topk_backend.value,
            }),
        }
        return header

    def finish(self, call: HcSplitCall) -> None:
        if self.done:
            return
        try:
            self.compare._write({
                **call.header, "t": self.compare._now(),
                "max_rows": call.max_rows, "path": call.path, "chunks": call.chunks})
            self.lines += 1
        except Exception as exc:
            self.fail(exc)


_HC_SPLIT: Optional[HcSplitRecord] = None
if _HC_TOPK_COMPARE is not None:
    _HC_SPLIT, _meta = HcSplitRecord.from_env(_HC_TOPK_COMPARE)
    _HC_TOPK_COMPARE.extra_meta.update(_meta)
    del _meta
# --- hc INF-1074 split record (end) ---

# --- hc INF-1074 split replay (begin) ---
# Diagnostic on top of the split record: with SGLANG_HC_DSA_SPLIT_REPLAY=base|full, the first
# SGLANG_HC_DSA_SPLIT_REPLAY_MAX recorded attn-TP split calls are replayed from their live
# inputs once the real result is final: the real row split first (base), then, for "full", the
# same split with the boundary of the slowest rank moved toward its faster neighbour (cand),
# between two more runs of the real split (base1, base2). The replay writes only its own
# buffers and reads the real dst / topk_result; its collectives run in the same order on every
# rank even when a rank fails. The forward that holds a replayed call is slowed by the replay:
# its server time is not a measurement.
import time as _hc_time

HC_DSA_SPLIT_REPLAY_ENV = "SGLANG_HC_DSA_SPLIT_REPLAY"
HC_DSA_SPLIT_REPLAY_MAX_ENV = "SGLANG_HC_DSA_SPLIT_REPLAY_MAX"
HC_DSA_SPLIT_REPLAY_WARMUP_ENV = "SGLANG_HC_DSA_SPLIT_REPLAY_WARMUP"
HC_REPLAY_MODES = ("base", "full")
HC_REPLAY_MAX_DEFAULT = 4
HC_REPLAY_WARMUP_DEFAULT = 1
HC_REPLAY_MAX_CHUNKS = 64  # chunk times one rank can hand to the timing gather


def hc_replay_chunk_plan(bytes_per_elem: int, lo: int, hi: int, k_offset: int, q_offset: int,
                         get_budget_bytes, rocm: bool) -> Dict[str, Any]:
    """The need_chunk / budget / max_rows / chunk list of rows [lo, hi), by the rule of the
    real _get_topk_ragged loop."""
    need_chunk, budget_bytes = mqa_logits_should_chunk(
        num_rows=hi - lo, num_cols=k_offset, get_budget_bytes=get_budget_bytes, rocm=rocm)
    max_rows = max(1, hi - lo)
    if need_chunk:
        max_rows = max(1, int(budget_bytes // max(k_offset * bytes_per_elem, 1)))
        max_rows = min(max_rows, q_offset)
    chunks = [[s, min(s + max_rows, hi)] for s in range(lo, hi, max_rows)]
    return {"need_chunk": need_chunk, "budget_bytes": budget_bytes, "max_rows": max_rows,
            "chunks": chunks}


def hc_replay_row_kv(reqs: List[Tuple[int, int]]) -> List[int]:
    """Valid keys of every row, rows in batch order: seq_len - extend_len + position + 1, at least 1."""
    return [max(1, seq_len - extend_len + j + 1)
            for seq_len, extend_len in reqs for j in range(extend_len)]


def hc_replay_move(ready_ms: List[float], bounds: List[int], row_kv: List[int]) -> Dict[str, Any]:
    """Move the boundary between the slowest rank and its faster neighbour by the rows that cost
    about half of their ready-time difference. Pure host arithmetic: every rank gets the same."""
    tp = len(ready_ms)
    slow = max(range(tp), key=lambda r: (ready_ms[r], -r))
    neighbours = [r for r in (slow - 1, slow + 1) if 0 <= r < tp]
    near = min(neighbours, key=lambda r: (ready_ms[r], r))
    delta_ms = (ready_ms[slow] - ready_ms[near]) / 2
    lo, hi = bounds[slow], bounds[slow + 1]
    keys = sum(row_kv[lo:hi])
    ms_per_key = ready_ms[slow] / keys if keys else 0.0
    rows = row_kv[lo:hi] if near < slow else row_kv[lo:hi][::-1]  # from the neighbour's end
    best_m, best_gap, acc = 0, abs(delta_ms), 0.0
    for m in range(1, len(rows)):
        acc += rows[m - 1] * ms_per_key
        gap = abs(acc - delta_ms)
        if gap < best_gap:
            best_m, best_gap = m, gap
    cand = list(bounds)
    boundary = max(slow, near)
    cand[boundary] += best_m if near < slow else -best_m
    return {"slow": slow, "neighbor": near, "delta_ms": delta_ms, "ms_per_key": ms_per_key,
            "moved_rows": best_m, "moved_boundary": boundary, "cand_bounds": cand}


def hc_replay_classes(real: torch.Tensor, rep: torch.Tensor):
    """(idx, pad, dup, key): the rows where two same-shaped int32 top-k results differ and, over
    those rows, the masks of the cause each one is sorted into (the rest is order_only)."""
    idx = (real != rep).any(dim=1).nonzero().flatten()
    a, b = real[idx].sort(dim=1).values, rep[idx].sort(dim=1).values

    def has_dup(s):
        return ((s[:, 1:] == s[:, :-1]) & (s[:, 1:] != -1)).any(dim=1)

    pad = (real[idx] == -1).sum(dim=1) != (rep[idx] == -1).sum(dim=1)
    dup = (has_dup(a) | has_dup(b)) & ~pad
    key = (a != b).any(dim=1) & ~pad & ~dup
    return idx, pad, dup, key


def hc_replay_diff(real: torch.Tensor, rep: torch.Tensor, max_rows: Optional[int] = None) -> Dict[str, Any]:
    """Rows where two same-shaped int32 top-k results differ, sorted into one cause each:
    pad_diff (a different number of -1), dup (a key twice in a row), key_diff (another key set),
    order_only (the same keys in another order). With max_rows (the key diff diagnostic) the
    first max_rows rows of the first three causes are listed too, as key_rows, dup_rows, pad_rows."""
    idx, pad, dup, key = hc_replay_classes(real, rep)
    out = {"rows": int(idx.numel()), "first": idx[:8].tolist(),
           "order_only": 0, "key_diff": 0, "dup": 0, "pad_diff": 0}
    if max_rows is not None:
        out.update(key_rows=idx[key][:max_rows].tolist(), dup_rows=idx[dup][:max_rows].tolist(),
                   pad_rows=idx[pad][:max_rows].tolist())
    if out["rows"] == 0:
        return out
    out["pad_diff"], out["dup"], out["key_diff"] = int(pad.sum()), int(dup.sum()), int(key.sum())
    out["order_only"] = out["rows"] - out["pad_diff"] - out["dup"] - out["key_diff"]
    return out


def hc_replay_rows_ok(bounds: List[int], q_offset: int) -> bool:
    """The ranks' rows run from 0 to q_offset without a gap or overlap, one row at least each."""
    return bounds[0] == 0 and bounds[-1] == q_offset and all(b > a for a, b in zip(bounds[:-1], bounds[1:]))


def hc_replay_checksum(out: torch.Tensor) -> int:
    rows = torch.arange(1, out.shape[0] + 1, device=out.device, dtype=torch.int64)
    # below 2**52 so the float64 gather keeps it exact
    return int((out.to(torch.int64).sum(dim=1) * rows).sum()) % (1 << 52)


class HcReplayInput:
    """What the real call hands the replay: live tensors and the values it used."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class HcSplitReplay:
    """Per-process state of the replay; built once at import from the environment."""

    def __init__(self, split: HcSplitRecord, mode: str, max_calls: int, warmup: int):
        self.split, self.mode, self.max_calls, self.warmup = split, mode, max_calls, warmup
        self.keydiff: Optional["HcKeydiffCfg"] = None  # set by from_env: the key diff diagnostic
        self.calls = 0
        self.seq: Dict[int, int] = {}
        self.halted = False  # decided from gathered values only, so every rank agrees

    @classmethod
    def from_env(cls, split: Optional[HcSplitRecord]) -> Tuple[Optional["HcSplitReplay"], Dict[str, Any]]:
        replay, meta = cls._replay_from_env(split)
        meta["dsa_replay_keydiff"] = None
        if os.environ.get(HC_DSA_REPLAY_KEYDIFF_ENV) == "1":
            if replay is None:
                meta["dsa_replay_keydiff_error"] = f"{HC_DSA_REPLAY_KEYDIFF_ENV} needs a running replay"
            else:
                rows = max(0, HcTopkCompare._int_env(HC_DSA_REPLAY_KEYDIFF_ROWS_ENV, HC_KEYDIFF_ROWS_DEFAULT))
                mb = max(0, HcTopkCompare._int_env(HC_DSA_REPLAY_KEYDIFF_MB_ENV, HC_KEYDIFF_MB_DEFAULT))
                replay.keydiff = HcKeydiffCfg(rows, mb << 20)
                meta["dsa_replay_keydiff"] = {"rows": rows, "mb": mb}
        return replay, meta

    @classmethod
    def _replay_from_env(cls, split: Optional[HcSplitRecord]) -> Tuple[Optional["HcSplitReplay"], Dict[str, Any]]:
        meta: Dict[str, Any] = {"dsa_replay": None, "dsa_replay_max": None, "dsa_replay_warmup": None}
        raw = os.environ.get(HC_DSA_SPLIT_REPLAY_ENV)
        if not raw:
            return None, meta
        if raw not in HC_REPLAY_MODES:
            logger.warning("%s=%r is not one of %s: no replay", HC_DSA_SPLIT_REPLAY_ENV, raw, HC_REPLAY_MODES)
            meta["dsa_replay_error"] = f"{HC_DSA_SPLIT_REPLAY_ENV}={raw!r} is not one of {list(HC_REPLAY_MODES)}"
            return None, meta
        if split is None:
            meta["dsa_replay_error"] = f"{HC_DSA_SPLIT_REPLAY_ENV} needs a valid {HC_DSA_SPLIT_LAYERS_ENV}"
            return None, meta
        max_calls = HcTopkCompare._int_env(HC_DSA_SPLIT_REPLAY_MAX_ENV, HC_REPLAY_MAX_DEFAULT)
        warmup = HcTopkCompare._int_env(HC_DSA_SPLIT_REPLAY_WARMUP_ENV, HC_REPLAY_WARMUP_DEFAULT)
        meta.update(dsa_replay=raw, dsa_replay_max=max_calls, dsa_replay_warmup=warmup)
        return cls(split, raw, max_calls, warmup), meta

    def wants(self, layer_id: int, batch_size: int) -> bool:
        """Only values that are the same on every rank: a rank-local condition here would let
        one rank enter a collective the others skip."""
        return (not self.halted and self.calls < self.max_calls
                and layer_id in self.split.layers and batch_size >= self.split.min_reqs
                and not get_is_capture_mode())

    def keydiff_begin(self, row_lo, row_hi, q_fp8, weights, kv_fp8, ks, ke, seq_lens_expanded, offsets):
        """What one side (the real call, then base0) keeps of rows [row_lo, row_hi) for the key diff
        diagnostic, with the fingerprints of the inputs this rank is about to compute from; None
        when the diagnostic is off."""
        if self.keydiff is None:
            return None
        try:
            keep = _HcKeep(row_lo, row_hi, self.keydiff.limit_bytes)
            keep.fp = hc_keydiff_inputs(row_lo, row_hi, q_fp8, weights, kv_fp8, ks, ke, seq_lens_expanded, offsets)
        except Exception as exc:  # the real forward never sees a diagnostic's failure
            keep = _HcKeep(0, 0, 0)
            keep.status, keep.error = "error", repr(exc)
        return keep

    def run(self, indexer, hc_split: Optional[HcSplitCall], layer_id: int, inp: HcReplayInput) -> None:
        self.calls += 1
        own_seq = self.seq.get(layer_id, 0)
        self.seq[layer_id] = own_seq + 1
        compare = self.split.compare
        line: Dict[str, Any] = {
            "kind": "split_replay", "layer": layer_id,
            "call_seq": hc_split.header["call_seq"] if hc_split is not None else own_seq,
            "forward_seq": compare._fwd_info[0] if compare._fwd_info[0] else None,
            "mode": self.mode, "warmup": self.warmup, "stop": None, "sets": {}, "calib": None,
            **_hc_split_reads({
                "rank": lambda: inp.group.rank_in_group, "tp": lambda: inp.group.world_size,
                "global_rank": lambda: torch.distributed.get_rank()}),
        }
        failed = False
        try:
            _HcReplayRun(self, indexer, inp, line).go()
            failed = line["stop"] == "error"
            if not failed:
                line.pop("stage", None)
        except Exception as exc:  # a bug in the replay: every collective after it is still this one
            line.update(stop="error", error=repr(exc), stage=line.get("stage", "run"))
            failed = True
        inp.keep_orig = None  # the real call's kept scores live as long as its replay
        try:
            compare._write({**line, "t": compare._now()})
        except Exception as exc:
            failed = True
            try:
                compare._write({"kind": "split_replay_skipped", "t": compare._now(), "reason": "error",
                                "error": repr(exc)})
            except Exception:
                pass
        try:
            flag = inp.group.all_reduce(torch.tensor([int(failed)], dtype=torch.int32, device=inp.device))
            # all_reduce sums, so "any rank failed" is a positive sum (a max over 0/1 flags)
            self.halted = bool(int(flag[0]) > 0)
        except Exception:
            self.halted = True


class _HcReplayRun:
    """One replay: the stages in order, each a local step then one agreed gather."""

    def __init__(self, rep: HcSplitReplay, indexer, inp: HcReplayInput, line: Dict[str, Any]):
        self.rep, self.indexer, self.inp, self.line = rep, indexer, inp, line
        self.group, self.tp, self.rank = inp.group, inp.group.world_size, inp.group.rank_in_group
        self.device = inp.device
        self.bounds = list(inp.bounds)
        self.budget_all: List[int] = []

    # --- collectives: one call each, so every rank issues the same sequence ---
    def gather(self, values: List[float], dtype=torch.float64) -> List[List[float]]:
        t = torch.tensor(values, dtype=dtype, device=self.device)
        out = self.group.all_gather(t, dim=0)
        return out.view(self.tp, -1).tolist()

    def plan(self, rank: int, bounds: List[int], budget: int) -> Dict[str, Any]:
        inp = self.inp
        return hc_replay_chunk_plan(
            self.indexer._MQA_LOGITS_BYTES_PER_ELEM, bounds[rank], bounds[rank + 1], inp.k_offset,
            inp.q_offset, lambda: budget or 1 << 62, inp.rocm)  # 0: no budget was ever asked, no chunking

    def plans(self, bounds: List[int]) -> List[Dict[str, Any]]:
        return [self.plan(r, bounds, self.budget_all[r]) for r in range(self.tp)]

    def go(self) -> None:
        inp, line = self.inp, self.line
        # stage "budget": every rank's own budget, so every rank can plan every rank's chunks
        line["stage"] = "budget"
        err, budget = None, 0
        try:
            sizes = [hi - lo for lo, hi in zip(self.bounds[:-1], self.bounds[1:])]
            line["orig"] = {
                "bounds": self.bounds, "sizes": sizes, "need_chunk": inp.need_chunk,
                "budget_bytes": inp.budget_bytes, "max_rows": inp.max_rows,
                # the chunks the real loop ran when the split record has them, else by the same rule
                "chunks": inp.real_chunks or hc_replay_chunk_plan(
                    self.indexer._MQA_LOGITS_BYTES_PER_ELEM, inp.row_lo, inp.row_hi, inp.k_offset,
                    inp.q_offset, lambda: inp.budget_bytes, inp.rocm)["chunks"]}
            # Never ask the indexer to measure: a measurement would be the replay's, would stay in
            # the class cache and change the real calls after it. The cached value is the real
            # call's; when it is not cached the real call's own value is used, 0 when that call
            # did not ask (a matrix too small to need one).
            cached = inp.cached_budget
            line["budget_was_cached"] = cached is not None
            budget = int(cached if cached is not None else inp.budget_bytes)
            line["budget_known"] = budget > 0
        except Exception as exc:
            err = repr(exc)
        rows = self.gather([float(err is not None), float(budget)])
        if any(r[0] for r in rows):
            return self.fail(err, rows)
        self.budget_all = [int(r[1]) for r in rows]
        plans = self.plans(self.bounds)
        if any(len(p["chunks"]) > HC_REPLAY_MAX_CHUNKS for p in plans):
            line.update(stop="error", error=f"more than {HC_REPLAY_MAX_CHUNKS} chunks on a rank")
            return
        for i in range(self.rep.warmup):
            line["stage"] = f"warmup{i}"
            who = self.run_set(None, self.bounds, plans)
            if who:
                line.update(stop="error", error=f"warmup failed on rank {who}")
                return
        self.set_stage("base0", self.bounds, plans, check_base=True)
        if line["stop"]:
            return
        if self.rep.mode == "base":
            self.set_stage("base1", self.bounds, plans)
            line["stop"] = line["stop"] or "mode_base"
            return
        self.set_stage("calib", self.bounds, plans, timing=True)
        if line["stop"]:
            return
        self.calibrate(plans)
        if line["stop"]:
            return
        cand_bounds = line["calib"]["cand_bounds"]
        if not hc_replay_rows_ok(cand_bounds, inp.q_offset):
            line.update(stop="error", error=f"bad_bounds {cand_bounds}")
            return
        cand_plans = self.plans(cand_bounds)
        if any(len(p["chunks"]) > HC_REPLAY_MAX_CHUNKS for p in cand_plans):
            line.update(stop="error", error=f"more than {HC_REPLAY_MAX_CHUNKS} chunks on a rank")
            return
        for name, bounds, ps in (("base1", self.bounds, plans), ("cand", cand_bounds, cand_plans),
                                 ("base2", self.bounds, plans)):
            self.set_stage(name, bounds, ps)
            if line["stop"]:
                return

    def fail(self, err: Optional[str], rows) -> None:
        who = [r for r, v in enumerate(rows) if v[0]] if rows else []
        self.line.update(stop="error", error=err or f"failed on rank {who}")

    def set_stage(self, name, bounds, plans, check_base=False, timing=False) -> None:
        line = self.line
        line["stage"] = name
        result = self.run_set(name, bounds, plans, check_base=check_base, timing=timing)
        line["sets"][name] = result["record"]
        if result["error_ranks"]:
            line.update(stop="error", error=result["record"].get("error") or f"failed on rank {result['error_ranks']}")
            return
        if check_base and not result["all_ok"]:
            line["stop"] = "base_check"

    def calibrate(self, plans) -> None:
        """From the calib set's gathered times: which boundary moves and the candidate's chunks."""
        line = self.line
        line["stage"] = "calib_calc"
        t0 = _hc_time.perf_counter()
        timing = self.calib_timing
        ready = [r[0] for r in timing]
        row_kv = hc_replay_row_kv(self.inp.reqs)
        move = hc_replay_move(ready, self.bounds, row_kv)
        cand_plans = self.plans(move["cand_bounds"])
        chunks_all = []
        for r, row in enumerate(timing):
            n = int(row[2])
            chunks_all.append([[c[0], c[1], row[3 + i]] for i, c in enumerate(plans[r]["chunks"][:n])])
        line["calib"] = {
            "ready_ms_all": ready, "chunks_all": chunks_all, **move,
            "cand_chunks_all": [p["chunks"] for p in cand_plans],
            "calib_ms": (_hc_time.perf_counter() - t0) * 1000}
        if move["moved_rows"] == 0:
            line["stop"] = "no_move"

    # --- one timed set -------------------------------------------------------------------------
    def run_set(self, name, bounds, plans, check_base=False, timing=False):
        """Run the set `bounds` with `plans` (name None: a warmup, nothing recorded). Always
        issues the same collectives: sync, gatherv, then (named sets) one flag gather and, for the
        calib set, one timing gather. A warmup returns the ranks that failed (none: [])."""
        inp, group, rank = self.inp, self.group, self.rank
        topk = self.indexer.index_topk
        my = plans[rank]
        lo, hi = bounds[rank], bounds[rank + 1]
        sizes = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
        err: Optional[str] = None
        synced = False
        rep_dst = rep_out = None
        events: List[Any] = []
        keep = self.keep_begin(lo, hi) if check_base else None  # base0 of the key diff diagnostic
        mem = {"logits_max_nbytes": 0, "topk_nbytes": 0, "replay_dst_nbytes": 0, "replay_out_nbytes": 0,
               "alloc_before": None, "alloc_peak_seen": None, "alloc_peak_delta": None}
        try:
            torch.cuda.synchronize()
            mem["alloc_before"] = int(torch.cuda.memory_allocated())
            rep_dst = torch.empty((hi - lo, topk), device=self.device, dtype=torch.int32)
            rep_out = torch.empty((inp.q_offset, topk), device=self.device, dtype=torch.int32)
            mem["replay_dst_nbytes"], mem["replay_out_nbytes"] = rep_dst.nbytes, rep_out.nbytes
            token = torch.ones(1, device=self.device, dtype=torch.float32)
        except Exception as exc:
            err = repr(exc)
        # The two buffers are the only allocation a rank must have to join the gatherv below, and
        # a rank short of memory is the likeliest to fail here: agree on them before any kernel
        # runs, so a failure stops every rank at the same collective.
        alloc_rows = self.gather([float(err is not None)])
        if any(r[0] for r in alloc_rows):
            who = [r for r, v in enumerate(alloc_rows) if v[0]]
            if name is None:
                return who
            return {"record": {"bounds": bounds, "sizes": sizes, "error": err or f"buffers failed on rank {who}"},
                    "error_ranks": who, "all_ok": False}
        try:
            token = group.all_reduce(token)
            synced = True
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_start.record()
            peak = mem["alloc_before"]
            for start, end in my["chunks"]:
                logits_chunk = self.chunk_logits(start, end)
                raw = self.chunk_topk(logits_chunk, start, end, keep)
                rep_dst[start - lo: end - lo] = raw
                mem["logits_max_nbytes"] = max(mem["logits_max_nbytes"],
                                                    int(logits_chunk.untyped_storage().nbytes()))
                mem["topk_nbytes"] = max(mem["topk_nbytes"], int(raw.nbytes))
                peak = max(peak, int(torch.cuda.memory_allocated()))
                del logits_chunk, raw
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
                events.append(ev)
            ev_ready = torch.cuda.Event(enable_timing=True)
            ev_ready.record()
            mem["alloc_peak_seen"], mem["alloc_peak_delta"] = peak, peak - mem["alloc_before"]
        except Exception as exc:
            err = repr(exc)
        if not synced:
            try:
                group.all_reduce(token)
            except Exception as exc:
                err = err or repr(exc)
        if err is not None:  # nothing to allocate here: the buffers exist, only their content is lost
            try:
                rep_dst.zero_()
                rep_out.zero_()
            except Exception:
                pass
        try:
            group.all_gatherv(rep_dst, sizes=sizes, output=rep_out)
            ev_done = torch.cuda.Event(enable_timing=True)
            ev_done.record()
            torch.cuda.synchronize()
            ready_ms = ev_start.elapsed_time(ev_ready) if err is None else None
            done_ms = ev_start.elapsed_time(ev_done) if err is None else None
            chunk_ms = [ev_start.elapsed_time(e) for e in events] if err is None else []
        except Exception as exc:
            err = err or repr(exc)
            ready_ms = done_ms = None
            chunk_ms = []
        if name is None:
            return [r for r, v in enumerate(self.gather([float(err is not None)])) if v[0]]
        # checks, outside the timed region
        flags = {"chunks_equal": True, "local_equal": True, "gather_equal": True, "owner_equal": True}
        diff = None
        keydiff = None
        checksum = 0
        try:
            if err is None:
                if check_base:
                    flags["chunks_equal"] = (
                        my["chunks"] == self.line["orig"]["chunks"] and my["max_rows"] == inp.max_rows
                        and my["budget_bytes"] == inp.budget_bytes and bounds == self.bounds)
                flags["local_equal"] = bounds != self.bounds or bool(torch.equal(rep_dst, inp.dst))
                real = inp.topk_result[: inp.q_offset]
                flags["gather_equal"] = bool(torch.equal(rep_out, real))
                flags["owner_equal"] = bool(torch.equal(rep_out[lo:hi], rep_dst))
                if not flags["gather_equal"]:
                    diff = hc_replay_diff(real, rep_out, None if keep is None else self.rep.keydiff.rows)
                elif bounds == self.bounds and not flags["local_equal"]:
                    diff = hc_replay_diff(inp.dst, rep_dst)
                checksum = hc_replay_checksum(rep_out)
                if keep is not None:  # never raises: a failure is the status of this record
                    keydiff = hc_keydiff_report(inp, self.indexer, rank, lo, hi, real, rep_out,
                                                flags["gather_equal"], inp.keep_orig, keep,
                                                self.rep.keydiff.rows)
        except Exception as exc:
            err = err or repr(exc)
        rows = self.gather([float(err is not None), float(flags["chunks_equal"]), float(flags["local_equal"]),
                            float(flags["gather_equal"]), float(flags["owner_equal"]), float(checksum)])
        error_ranks = [r for r, v in enumerate(rows) if v[0]]
        cross = len({int(v[5]) for v in rows}) == 1
        if timing:
            mine = [ready_ms or 0.0, done_ms or 0.0, float(len(chunk_ms))]
            mine += (chunk_ms + [0.0] * HC_REPLAY_MAX_CHUNKS)[:HC_REPLAY_MAX_CHUNKS]
            self.calib_timing = self.gather(mine)
        all_ok = (not error_ranks and cross and all(v[1] and v[2] and v[3] and v[4] for v in rows))
        record = {
            "bounds": bounds, "sizes": sizes, "need_chunk": my["need_chunk"], "budget_bytes": my["budget_bytes"],
            "max_rows": my["max_rows"],
            "chunks": [[c[0], c[1], chunk_ms[i] if i < len(chunk_ms) else None] for i, c in enumerate(my["chunks"])],
            "ready_ms": ready_ms, "done_ms": done_ms, "mem": mem,
            "rows_ok": hc_replay_rows_ok(bounds, inp.q_offset),
            "local_equal": flags["local_equal"], "gather_equal": flags["gather_equal"],
            "owner_equal": flags["owner_equal"], "cross_rank": cross, "diff": diff,
        }
        if check_base:
            record["chunks_equal"] = flags["chunks_equal"]
        if keep is not None:
            record["keydiff"] = keydiff or {"status": "error", "in_timing": True, "rows": [],
                                            "error": err or "the set did not reach its comparison"}
        if err is not None:
            record["error"] = err
        return {"record": record, "error_ranks": error_ranks, "all_ok": all_ok}

    def chunk_logits(self, start: int, end: int):
        inp, ix = self.inp, self.indexer
        with ix._with_real_sm_count():
            return ix._mqa_logits(inp.q_fp8[start:end], inp.kv_fp8, inp.weights[start:end],
                                  inp.ks[start:end], inp.ke[start:end])

    def keep_begin(self, lo: int, hi: int):
        """The kept scores of base0 when the key diff diagnostic runs on this call, else None."""
        inp = self.inp
        if inp.keep_orig is None:
            return None
        return self.rep.keydiff_begin(lo, hi, inp.q_fp8, inp.weights, inp.kv_fp8, inp.ks, inp.ke,
                                      inp.seq_lens_expanded, inp.global_topk_offset)

    def chunk_topk(self, logits_chunk, start: int, end: int, keep=None):
        inp, ix = self.inp, self.indexer
        lengths_chunk = inp.seq_lens_expanded[start:end]
        ix._mask_init_and_local_tokens(logits_chunk, lengths_chunk, inp.ks[start:end])
        if keep is not None:
            keep.chunk(logits_chunk, inp.ks[start:end], lengths_chunk, inp.global_topk_offset, start)
        if inp.global_topk_offset is not None:
            offset_chunk, cu_chunk, batch_chunk = inp.global_topk_offset[start:end], None, None
        else:
            offset_chunk, cu_chunk = None, inp.cu_seqlens_q_full[start:end]
            batch_chunk = inp.token_to_batch_idx[start:end]
        return inp.metadata.topk_transform(
            logits_chunk, ix.index_topk, ks=inp.ks[start:end], cu_seqlens_q=cu_chunk,
            ke_offset=lengths_chunk, batch_idx_list=batch_chunk,
            topk_indices_offset_override=offset_chunk)


# --- key diff diagnostic -----------------------------------------------------------------------
# With SGLANG_HC_DSA_REPLAY_KEYDIFF=1 (and the replay on), a replayed call keeps, on the host, the
# scores both the real call and base0 selected from (after masking, before the top-k) and, when
# base0 selects other keys, writes one record per differing row into base0's `keydiff`: the
# inputs' fingerprints, each side's valid range and offset, the swapped keys with their scores and
# each side's score at rank index_topk. It only reads: nothing the real call or the replay
# computes changes, and every failure is a status in the record. The copies run inside the real
# forward and inside base0's timed region: the server time of a boot with this on, and base0's
# time, are not measurements.
HC_DSA_REPLAY_KEYDIFF_ENV = "SGLANG_HC_DSA_REPLAY_KEYDIFF"
HC_DSA_REPLAY_KEYDIFF_ROWS_ENV = "SGLANG_HC_DSA_REPLAY_KEYDIFF_ROWS"
HC_DSA_REPLAY_KEYDIFF_MB_ENV = "SGLANG_HC_DSA_REPLAY_KEYDIFF_MB"
HC_KEYDIFF_ROWS_DEFAULT = 16
HC_KEYDIFF_MB_DEFAULT = 1024
HC_KEYDIFF_LIST_MAX = 64  # raw keys and swapped keys listed per side and row
HC_KEYDIFF_FP_MOD = 1 << 52
_HC_BITS_DTYPE = {2: torch.int16, 4: torch.int32}


class HcKeydiffCfg(NamedTuple):
    rows: int  # rows one rank writes records of
    limit_bytes: int  # host bytes one rank keeps of one side's scores


def _hc_host_copy(dst: torch.Tensor, src: torch.Tensor) -> None:
    dst.copy_(src)


def hc_keydiff_fingerprint(t: torch.Tensor) -> int:
    """The bytes as uint8, weighted by their 1-based position (int64), summed, modulo 2**52. Done
    piece by piece so a large tensor never needs eight times its size on the device."""
    flat = t.detach().contiguous().reshape(-1).view(torch.uint8)
    acc, step = 0, 1 << 20  # 255 * 2**20 * 10**10 positions stays far below 2**63
    for a in range(0, flat.numel(), step):
        x = flat[a: a + step].to(torch.int64)
        acc += int((x * torch.arange(a + 1, a + 1 + x.numel(), dtype=torch.int64, device=x.device)).sum())
    return acc % HC_KEYDIFF_FP_MOD


def hc_keydiff_inputs(row_lo, row_hi, q_fp8, weights, kv_fp8, ks, ke, seq_lens_expanded, offsets) -> Dict[str, Any]:
    """Fingerprints of what the rows [row_lo, row_hi) of this rank are computed from: their q,
    weights, ks, ke, lengths and offsets, and the whole kv (one entry per element of a tuple).
    One entry that cannot be read is its error, not the end of the others."""
    items: List[Tuple[str, Any]] = [
        ("q_fp8", q_fp8[row_lo:row_hi]), ("weights", weights[row_lo:row_hi]),
        ("ks", ks[row_lo:row_hi]), ("ke", ke[row_lo:row_hi]),
        ("seq_lens_expanded", seq_lens_expanded[row_lo:row_hi]),
    ]
    if offsets is not None:
        items.append(("topk_indices_offset", offsets[row_lo:row_hi]))
    if isinstance(kv_fp8, (tuple, list)):
        items += [(f"kv_fp8.{i}", x) for i, x in enumerate(kv_fp8)]
    else:
        items.append(("kv_fp8", kv_fp8))
    out: Dict[str, Any] = {}
    for name, x in items:
        try:
            out[name] = hc_keydiff_fingerprint(x)
        except Exception as exc:
            out[name] = f"error: {exc!r}"
    return out


class _HcKeep:
    """One side's kept scores of this rank's rows [row_lo, row_hi): a host buffer of the masked
    logits (rows x all keys), each row's valid range and its topk_indices_offset. The ranges and
    offsets are kept even past the memory limit. A failure ends the keeping and is its status."""

    def __init__(self, row_lo: int, row_hi: int, limit_bytes: int):
        n = row_hi - row_lo
        self.row_lo, self.limit_bytes = row_lo, limit_bytes
        self.status, self.error, self.need_bytes = "ok", None, None  # ok | over_limit | error
        self.buf: Optional[torch.Tensor] = None
        self.lo = torch.zeros(n, dtype=torch.int64)
        self.hi = torch.zeros(n, dtype=torch.int64)
        self.off: Optional[torch.Tensor] = None
        self.fp: Dict[str, Any] = {}

    def chunk(self, logits: torch.Tensor, ks: torch.Tensor, lengths: torch.Tensor, offsets, start: int) -> None:
        """``logits`` holds global rows [start, start + len), masked, not yet selected from."""
        if self.status == "error":
            return
        try:
            n, i = logits.shape[0], start - self.row_lo
            lo = ks.to(torch.int64).cpu()
            self.lo[i: i + n] = lo
            self.hi[i: i + n] = (lo + lengths.to(torch.int64).cpu()).clamp(max=int(logits.shape[1]))
            if offsets is not None:
                if self.off is None:
                    self.off = torch.zeros(len(self.lo), dtype=torch.int64)
                self.off[i: i + n] = offsets[start: start + n].to(torch.int64).cpu()
            if self.status != "ok":
                return
            if self.buf is None:
                rows, width = len(self.lo), int(logits.shape[1])
                self.need_bytes = rows * width * logits.element_size()
                if self.need_bytes > self.limit_bytes:
                    self.status = "over_limit"
                    return
                try:
                    self.buf = torch.empty((rows, width), dtype=logits.dtype, pin_memory=True)
                except Exception:
                    self.buf = torch.empty((rows, width), dtype=logits.dtype)
            _hc_host_copy(self.buf[i: i + n], logits)
        except Exception as exc:
            self.status, self.error, self.buf = "error", repr(exc), None

    def summary(self) -> Dict[str, Any]:
        out = {"status": self.status, "bytes": 0 if self.buf is None else int(self.buf.nbytes),
               "need_bytes": self.need_bytes, "limit_bytes": self.limit_bytes}
        if self.error is not None:
            out["error"] = self.error
        return out

    def row_range(self, i: int) -> List[int]:
        return [int(self.lo[i]), int(self.hi[i])]

    def row_offset(self, i: int) -> Optional[int]:
        return None if self.off is None else int(self.off[i])

    def scores(self, i: int) -> torch.Tensor:
        """The valid scores of local row i."""
        return self.buf[i, int(self.lo[i]): int(self.hi[i])]


def _hc_hex(v: torch.Tensor) -> str:
    """The bits of a 0-d score."""
    n = v.element_size()
    return f"{int(v.reshape(1).view(_HC_BITS_DTYPE[n])[0]) & ((1 << 8 * n) - 1):0{2 * n}x}"


def _hc_keydiff_bits(row: torch.Tensor) -> torch.Tensor:
    return row.contiguous().view(_HC_BITS_DTYPE[row.element_size()])


def _hc_keydiff_why_not(side: str, keep: _HcKeep) -> Optional[str]:
    if keep.status != "ok" or keep.buf is None:
        return f"{side}_{keep.status if keep.status != 'ok' else 'missing'}"
    return None


def _hc_keydiff_pair_stats(ko: _HcKeep, kb: _HcKeep) -> Tuple[int, int]:
    """(rows both sides kept, of them the rows whose valid range or any valid score bit differs)."""
    if ko.buf is None or kb.buf is None or ko.buf.dtype != kb.buf.dtype or ko.buf.shape != kb.buf.shape:
        return 0, 0
    a, b = _hc_keydiff_bits(ko.buf), _hc_keydiff_bits(kb.buf)
    cols = torch.arange(a.shape[1])[None, :]
    differ = 0
    for s in range(0, a.shape[0], 256):
        e = min(s + 256, a.shape[0])
        inside = ((cols >= ko.lo[s:e, None]) & (cols < ko.hi[s:e, None])) | \
                 ((cols >= kb.lo[s:e, None]) & (cols < kb.hi[s:e, None]))
        row = ((a[s:e] != b[s:e]) & inside).any(dim=1) | (ko.lo[s:e] != kb.lo[s:e]) | (ko.hi[s:e] != kb.hi[s:e])
        differ += int(row.sum())
    return int(a.shape[0]), differ


def _hc_keydiff_scores(ko: _HcKeep, kb: _HcKeep, i: int) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Whether the valid scores of local row i are the same bits on both sides."""
    why = _hc_keydiff_why_not("orig", ko) or _hc_keydiff_why_not("base0", kb)
    if why is None and ko.row_range(i) != kb.row_range(i):
        why = "range_diff"
    if why is None and ko.buf.dtype != kb.buf.dtype:
        why = "dtype_diff"
    if why is not None:
        return None, why
    a, b = _hc_keydiff_bits(ko.scores(i)), _hc_keydiff_bits(kb.scores(i))
    at = (a != b).nonzero().flatten()
    vo, vb = ko.scores(i), kb.scores(i)
    return {"equal": int(at.numel()) == 0, "diff_n": int(at.numel()),
            "diff_first": [[int(p), _hc_hex(vo[p]), _hc_hex(vb[p])] for p in at[:8].tolist()]}, None


def _hc_keydiff_boundary(scores: torch.Tensor, k: int) -> Dict[str, Any]:
    """The k-th largest valid score (by value, in the score dtype), and how many scores are equal
    to it and above it. Fewer than k valid scores have no k-th."""
    nan = torch.isnan(scores)
    nan_n = int(nan.sum())
    x = scores[~nan] if nan_n else scores
    out: Dict[str, Any] = {"k": k}
    if nan_n:
        out["nan_n"] = nan_n
    if x.numel() <= k:
        return {**out, "value_hex": None, "why": "valid_le_k"}
    v = x.sort(descending=True).values[k - 1]
    return {**out, "value_hex": _hc_hex(v), "eq_n": int((x == v).sum()), "gt_n": int((x > v).sum())}


def _hc_keydiff_logical(keys: List[int], method: str, unfused: bool, off: Optional[int]):
    """The rule of _HcRowCapture._to_logical for one row: (positions or None, why)."""
    if unfused:
        return list(keys), "unfused"
    if method != "RAGGED":
        return None, "paged"
    if off is None:
        return None, "no_offsets"
    return [x - off if x >= 0 else x for x in keys], None


def _hc_keydiff_pos_hex(keep: _HcKeep, i: int, p: int) -> Optional[str]:
    """The bits of the score at position p of local row i (the column valid_lo + p, as in the
    INF-958 row lines); null when the side kept no scores or p is outside the valid range."""
    if keep.buf is None or not 0 <= p < int(keep.hi[i] - keep.lo[i]):
        return None
    return _hc_hex(keep.scores(i)[p])


def _hc_keydiff_swap(ko: _HcKeep, kb: _HcKeep, i: int, positions: Optional[List[int]]) -> Optional[List[Any]]:
    """[position, original bits, base0 bits] of each swapped key. The original's bits come only
    from the copy made in the real call."""
    if positions is None:
        return None
    return [[p, _hc_keydiff_pos_hex(ko, i, p), _hc_keydiff_pos_hex(kb, i, p)]
            for p in positions[:HC_KEYDIFF_LIST_MAX]]


def _hc_keydiff_row(inp, indexer, mode: Dict[str, Any], rank: int, row: int, cls: str, lo: int, real, rep,
                    ko: _HcKeep, kb: _HcKeep) -> Dict[str, Any]:
    i = row - lo
    req, first = 0, 0
    for r, (seq_len, extend_len) in enumerate(inp.reqs):
        if row < first + extend_len:
            req = r
            break
        first += extend_len
    seq_len, extend_len = inp.reqs[req]
    a, b = real[row].tolist(), rep[row].tolist()
    sa, sb = set(a), set(b)
    orig_raw = [x for x in a if x != -1 and x not in sb]
    base_raw = [x for x in b if x != -1 and x not in sa]
    orig_off, base_off = ko.row_offset(i), kb.row_offset(i)
    orig_pos, why = _hc_keydiff_logical(orig_raw, mode["method"], mode["unfused"], orig_off)
    base_pos, _ = _hc_keydiff_logical(base_raw, mode["method"], mode["unfused"], base_off)
    scores, scores_why = _hc_keydiff_scores(ko, kb, i)
    k = indexer.index_topk
    boundary = {name: (_hc_keydiff_boundary(keep.scores(i), k) if keep.buf is not None else None)
                for name, keep in (("orig", ko), ("base0", kb))}
    rec = {
        "row": row, "owner": rank, "class": cls, "req": req, "req_pos": row - first,
        "seq_len": int(seq_len), "extend_len": int(extend_len), "mode": mode,
        "orig_range": ko.row_range(i), "base0_range": kb.row_range(i),
        "orig_offset": orig_off, "base0_offset": base_off,
        "orig_raw": orig_raw[:HC_KEYDIFF_LIST_MAX], "orig_only_n": len(orig_raw),
        "base0_raw": base_raw[:HC_KEYDIFF_LIST_MAX], "base0_only_n": len(base_raw),
        "orig_only": orig_pos, "base0_only": base_pos, "logical_reason": why,
        "scores": scores, "boundary": boundary,
        "swap": {"orig_only": _hc_keydiff_swap(ko, kb, i, orig_pos),
                 "base0_only": _hc_keydiff_swap(ko, kb, i, base_pos)},
    }
    if scores_why is not None:
        rec["scores_reason"] = scores_why
    return rec


def hc_keydiff_report(inp, indexer, rank: int, lo: int, hi: int, real: torch.Tensor, rep: torch.Tensor,
                      gather_equal: bool, ko: _HcKeep, kb: _HcKeep, max_rows: int) -> Dict[str, Any]:
    """base0's `keydiff` record of one rank: real is the real call's top-k of every row, rep
    base0's. Never raises: a failure is status "error" and its text."""
    out: Dict[str, Any] = {"status": "error", "in_timing": True, "rows": []}
    try:
        out["orig_keep"], out["base0_keep"] = ko.summary(), kb.summary()
        out["inputs"] = {"orig": ko.fp, "base0": kb.fp,
                         "equal": ko.fp == kb.fp and all(isinstance(v, int) for d in (ko.fp, kb.fp) for v in d.values())}
        out["scores_rows_compared"], out["scores_rows_differ"] = _hc_keydiff_pair_stats(ko, kb)
        out["rows_total"] = out["rows_recorded"] = 0
        found: List[Tuple[int, str]] = []  # this rank's rows whose keys, not only their order, differ
        if not gather_equal:
            idx, pad, dup, key = hc_replay_classes(real, rep)
            for cls, m in (("key_diff", key), ("dup", dup), ("pad_diff", pad)):
                found += [(r, cls) for r in idx[m].tolist() if lo <= r < hi]
            found.sort()
        out["status"] = "ok" if found or (not gather_equal and _hc_keydiff_any_rank(real, rep)) else "not_reproduced"
        out["rows_total"] = len(found)
        metadata = inp.metadata
        method = getattr(metadata.topk_transform_method, "name", str(metadata.topk_transform_method))
        try:
            unfused = bool(metadata.force_unfused_topk) or not envs.SGLANG_DSA_FUSE_TOPK.get()
        except Exception:
            unfused = False
        mode = {"method": method, "unfused": unfused, "topk_cfg": _hc_topk_cfg(metadata),
                "logits_fn": _hc_logits_fn_name(),
                "logits_dtype": None if ko.buf is None else str(ko.buf.dtype).replace("torch.", "")}
        for row, cls in found[:max_rows]:
            out["rows"].append(_hc_keydiff_row(inp, indexer, mode, rank, row, cls, lo, real, rep, ko, kb))
        out["rows_recorded"] = len(out["rows"])
        for keep in (ko, kb):
            if keep.status == "error":
                out["status"], out["error"] = "error", keep.error
                break
    except Exception as exc:
        out["status"], out["error"] = "error", repr(exc)
    return out


def _hc_keydiff_any_rank(real: torch.Tensor, rep: torch.Tensor) -> bool:
    """Whether any row of the call, on any rank, differs in its keys and not only their order."""
    _, pad, dup, key = hc_replay_classes(real, rep)
    return bool((pad | dup | key).any())


_HC_REPLAY: Optional[HcSplitReplay] = None
if _HC_TOPK_COMPARE is not None:
    _HC_REPLAY, _meta = HcSplitReplay.from_env(_HC_SPLIT)
    _HC_TOPK_COMPARE.extra_meta.update(_meta)
    del _meta
# --- hc INF-1074 split replay (end) ---


class _IndexerTpSplit(NamedTuple):
    group: Any  # attn-TP GroupCoordinator
    row_lo: int
    row_hi: int
    rows_per_rank: List[int]


if _is_cuda or _is_hip:
    # Plain-torch graph helpers: usable wherever the split-op surface is.
    from sglang.srt.layers.attention.dsa.head_gate import (
        logits_head_gate_graph,
        scale_head_gate_graph,
    )

if _is_cuda:
    from sglang.kernels.ops.attention.dsa.indexer_k import (
        fused_k_indexer_norm_rope,
        fused_k_indexer_norm_rope_store,
    )
    from sglang.kernels.ops.attention.dsa.indexer_q import (
        fused_q_indexer_rope_first_quant,
    )

    @register_custom_op(mutates_args=["topk_indices"])
    @register_split_op()
    def broadcast_indexer_topk_from_rank0_(topk_indices: torch.Tensor) -> None:
        _broadcast_indexer_topk_from_rank0_impl(topk_indices)


def _broadcast_indexer_topk_from_rank0_impl(topk_indices: torch.Tensor) -> None:
    group = get_parallel().attn_tp_group
    if group.world_size == 1:
        return

    # PyNCCL is faster under capture; the process-group broadcast also captures correctly.
    pynccl_comm = group.get_available_pynccl_comm()
    if (
        topk_indices.device.type == "cuda"
        and torch.cuda.is_current_stream_capturing()
        and pynccl_comm is not None
    ):
        with pynccl_comm.change_state(enable=True):
            pynccl_comm.broadcast(topk_indices, src=0)
    else:
        group.broadcast(topk_indices, src=0)


def _broadcast_indexer_topk_from_rank0(
    topk_indices: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    # Sync only the finalized indexer output. Internal topk_transform calls can
    # be chunked differently across ranks, which would make collectives diverge.
    if topk_indices is None or not envs.SGLANG_DSA_TOPK_BROADCAST.get():
        return topk_indices

    if is_in_tc_piecewise_cuda_graph():
        broadcast_indexer_topk_from_rank0_(topk_indices)
    else:
        _broadcast_indexer_topk_from_rank0_impl(topk_indices)
    return topk_indices


def _skips_eager_idle(forward_batch: ForwardBatch) -> bool:
    """Whether the indexer returns all-invalid rows without running: an eager
    IDLE forward (a DP-attention rank padded with no requests) has no valid
    page-table rows or lengths to score. On ROCm the paged top-k v2 kernel
    faulted on them in the idle NextN draft forward under DP2 x DCP2."""
    return (
        (_is_cuda or _is_hip)
        and forward_batch.forward_mode.is_idle()
        and not get_is_capture_mode()
    )


def _make_eager_idle_topk_result(
    x: torch.Tensor, index_topk: int, return_indices: bool
) -> Optional[torch.Tensor]:
    if not return_indices:
        return None
    return torch.full(
        (x.shape[0], index_topk),
        -1,
        dtype=torch.int32,
        device=x.device,
    )


def _index_k_write_targets(pool, layer_id: int, loc: torch.Tensor):
    """(index-K buffer, token slots, selected token rows or None) to write."""
    shard_pool = get_kv_shard_pool(pool)
    if shard_pool is None:
        return ((pool.get_index_k_with_scale_buffer(layer_id=layer_id), loc, None),)
    return shard_pool.index_key_cache.write_targets(layer_id, loc)


# TODO(kpham-sgl): shard index-K under DCP by default (dsa_shards_index_k() always on) and remove this switch.
def _index_k_dcp() -> Tuple[int, int]:
    if not dsa_shards_index_k():
        return 1, 0
    parallel = get_parallel()
    return parallel.attn_dcp_size, parallel.attn_dcp_rank


def rotate_activation(x: torch.Tensor) -> torch.Tensor:
    if _is_hip:
        from fast_hadamard_transform import hadamard_transform
    elif _is_xpu:
        from sgl_kernel import hadamard_transform
    else:
        from sglang.kernels.ops.quantization.hadamard import hadamard_transform

    hidden_size = x.size(-1)
    assert (hidden_size & (hidden_size - 1)) == 0, (
        "Hidden size must be a power of 2 for Hadamard transform."
    )
    return hadamard_transform(x, scale=hidden_size**-0.5)


class Indexer(DSANPUIndexerMixin, BaseFusedOp):
    _MQA_LOGITS_BYTES_PER_ELEM = MQA_LOGITS_BYTES_PER_ELEM
    # Index-K bytes per token: 128 FP8 values and one FP32 scale.
    _HEAD_DIM_WITH_SF = 132
    # ROCm (AITER) parts, set by dsa_indexer_hip.init_indexer_hip
    _hist_topk = None
    fp4_index_k = False
    rocm_nope_prologue = None
    # One measured budget per device for the process lifetime.
    _mqa_logits_budget_bytes: Dict[int, int] = {}

    def __init__(
        self,
        hidden_size: int,
        index_n_heads: int,
        index_head_dim: int,
        rope_head_dim: int,
        index_topk: int,
        q_lora_rank: int,
        max_position_embeddings: int,
        rope_theta: float,
        layer_id: int,
        scale_fmt: Optional[str],
        block_size: int = 128,
        rope_scaling: Optional[Dict[str, Any]] = None,
        is_neox_style: bool = True,
        prefix: str = "",
        quant_config: Optional[QuantizationConfig] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
        config=None,
    ):
        super().__init__()
        index_rope_dim = getattr(config, "index_rope_dim", None)
        if index_rope_dim is not None:
            rope_head_dim = index_rope_dim
        self.skip_rope = rope_head_dim == 0
        self.apply_hadamard = getattr(config, "index_apply_hadamard", True)
        self.bf16_head_gate = getattr(config, "index_bf16_head_gate", False)
        k_norm_eps = getattr(config, "index_k_norm_eps", None)
        self.hidden_size = hidden_size
        self.n_heads = index_n_heads
        self.head_dim = index_head_dim
        self.rope_head_dim = rope_head_dim
        self.index_topk = index_topk
        self.q_lora_rank = q_lora_rank
        self.layer_id = layer_id
        self.is_neox_style = is_neox_style
        self.block_size = block_size
        self.scale_fmt = scale_fmt
        self.fused_indexer_hadamard = is_neox_style
        self.use_dsa_indexer_fusion = self._can_use_dsa_indexer_fusion(
            config, is_neox_style
        )
        index_k_uses_rmsnorm = (
            config is not None
            and getattr(config, "index_k_norm_type", "layer") == "rms"
        )
        aiter_fused_fp8_requested = (
            _is_hip
            and _use_aiter
            and not envs.SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER.get()
        )
        self.use_aiter_fused_fp8_writer = (
            aiter_fused_fp8_requested
            and not self.skip_rope
            and not index_k_uses_rmsnorm
            and fused_fp8_writer_geometry_supported(
                self.head_dim, self.rope_head_dim, self.block_size
            )
            and aiter_fused_fp8_writer_available()
        )
        self.alt_stream = alt_stream
        self.dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
        if _is_cuda:
            self.sm_count = resolve_num_sms()
            self.half_device_sm_count = ceil_align(self.sm_count // 2, 8)
            pp_size = get_parallel().pp_size
            self.logits_with_pp_recv = (
                pp_size > 1 and not get_parallel().pp_group.is_last_rank
            )
        else:
            self.logits_with_pp_recv = False

        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )

        if self.use_dsa_indexer_fusion:
            self._init_wk_weights_proj(prefix)
        else:
            self.wk = ReplicatedLinear(
                self.hidden_size,
                self.head_dim,
                bias=False,
                quant_config=(
                    None
                    if getattr(config, "index_wk_unquantized", False)
                    else quant_config
                ),
                prefix=add_prefix("wk", prefix),
            )
            self.weights_proj = ReplicatedLinear(
                self.hidden_size,
                self.n_heads,
                bias=False,
                params_dtype=(
                    torch.float32
                    if _is_npu
                    and config is not None
                    and config.architectures[0]
                    in ("LongcatFlashForCausalLM", "LongcatFlashForCausalLMNextN")
                    else torch.bfloat16
                ),
                prefix=add_prefix("weights_proj", prefix),
            )
        k_norm_eps_kwargs = {} if k_norm_eps is None else {"eps": k_norm_eps}
        if index_k_uses_rmsnorm:
            self.k_norm = RMSNorm(self.head_dim, **k_norm_eps_kwargs)
        else:
            k_norm_cls = LayerNorm
            if _is_gfx95_supported and getattr(config, "index_k_norm_fp32", False):
                # Kimi-K3.1's fp32 index k_norm runs in one launch on gfx950
                k_norm_cls = dsa_indexer_hip.Fp32LayerNormHip
            self.k_norm = k_norm_cls(
                self.head_dim,
                dtype=(
                    torch.float32
                    if self.use_aiter_fused_fp8_writer
                    or getattr(config, "index_k_norm_fp32", False)
                    else (torch.bfloat16 if _use_aiter else torch.float32)
                ),
                **k_norm_eps_kwargs,
            )
        self.rotary_emb = (
            None
            if self.skip_rope
            else get_rope_wrapper(
                rope_head_dim,
                rotary_dim=rope_head_dim,
                max_position=max_position_embeddings,
                base=rope_theta,  # type: ignore
                rope_scaling=rope_scaling,
                is_neox_style=is_neox_style,
                device=get_device().device,
            )
        )
        if self.use_aiter_fused_fp8_writer and not (
            hasattr(self.rotary_emb, "cos_cache")
            and hasattr(self.rotary_emb, "sin_cache")
        ):
            self.use_aiter_fused_fp8_writer = False
            self.k_norm = LayerNorm(self.head_dim, dtype=torch.bfloat16)
        if (
            aiter_fused_fp8_requested
            and not self.use_aiter_fused_fp8_writer
            and envs.SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER.is_set()
        ):
            logger.warning(
                "SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER=0 but unsupported; "
                "using the legacy ROCm indexer writer"
            )
        elif self.use_aiter_fused_fp8_writer:
            self._fused_fp8_rope_cache_key = None
            self._fused_fp8_cos_cache = None
            self._fused_fp8_sin_cache = None
        self.softmax_scale = self.head_dim**-0.5
        # [wk | weights_proj] rows for the merged GEMM
        self._wk_gate_weight: Optional[torch.Tensor] = None
        self.num_init_tokens = self.num_local_tokens = 0
        # Prefill extends with at least this many rows split the indexer (logits and
        # top-k) across the attention-TP ranks; None never splits.
        self.tp_split_min_rows: Optional[int] = None
        if config is not None:
            self.num_init_tokens = getattr(config, "index_init_tokens", 0)
            self.num_local_tokens = getattr(config, "index_local_tokens", 0)
        # Prefill top-k from the sampled-threshold fp8 indexer (kernels/ops/attention/dsa/litetopk_prefill): 32 or 64
        # index heads, a supported top-k and no forced init / local tokens.
        self.use_prefill_lite_topk = (
            envs.SGLANG_OPT_USE_PREFILL_LITE_TOPK.get()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and is_fp8_indexer_supported()
            and self.n_heads in (32, 64)
            and self.index_topk in (512, 1024, 2048)
            and self.num_init_tokens == 0
            and self.num_local_tokens == 0
        )
        if _HC_TOPK_COMPARE is not None:
            _HC_TOPK_COMPARE.register_layer(layer_id)
        if dsa_shards_index_k() and (self.num_init_tokens or self.num_local_tokens):
            raise ValueError(
                "DSA with --dcp-size > 1 does not support index_init_tokens / "
                "index_local_tokens."
            )

        self.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.resolve(
            get_exec().kernel.dsa_paged_mqa_logits_backend
        )

        # gfx950 fused decode indexer. All three conditions below must hold; the
        # runtime half is dsa/utils.gfx950_fused_indexer_runtime_ok.
        gfx950_shape_ok = gfx950_model_shape_supported(
            head_dim=self.head_dim,
            rope_head_dim=self.rope_head_dim,
            n_heads=self.n_heads,
            index_topk=self.index_topk,
            q_lora_rank=self.q_lora_rank,
            hidden_size=self.hidden_size,
            quant_block=self.block_size,
            scale_fmt=self.scale_fmt,
            is_neox_style=is_neox_style,
            k_norm=self.k_norm,
            num_init_tokens=self.num_init_tokens,
            num_local_tokens=self.num_local_tokens,
        )
        # Node 2 takes bf16 head weights, so weights_proj must be bf16. wq_b and
        # wk must be both bf16 (merged into the fused GEMV) or both block-FP8
        # (their own GEMMs run); Gfx950FusedIndexer._constants and run() handle
        # no mix of the two. Resolve every module defensively:
        # use_dsa_indexer_fusion builds wk_weights_proj and leaves wk/weights_proj
        # undefined, and a quantised checkpoint may name its parameter something
        # other than `weight`, so neither the modules nor their `.weight` can be
        # assumed to exist.
        wk_w = getattr(getattr(self, "wk", None), "weight", None)
        wp_w = getattr(getattr(self, "weights_proj", None), "weight", None)
        wq_b_w = getattr(getattr(self, "wq_b", None), "weight", None)
        gfx950_weights_ok = (
            wk_w is not None
            and wp_w is not None
            and wq_b_w is not None
            and wp_w.dtype == torch.bfloat16
            and wk_w.dtype == wq_b_w.dtype
            and wk_w.dtype in (torch.bfloat16, fp8_dtype)
        )
        if gfx950_shape_ok and not gfx950_weights_ok:
            logger.info(
                "gfx950 fused DSA indexer disabled: needs bf16 weights_proj and "
                "wk/wq_b both bf16 or both fp8, got wk=%s weights_proj=%s wq_b=%s",
                getattr(wk_w, "dtype", None),
                getattr(wp_w, "dtype", None),
                getattr(wq_b_w, "dtype", None),
            )
        # Order matters: gfx950_fused_indexer_runtime_ok() ends by JIT-building
        # four HIP extensions, so it goes last. Evaluated first it would compile
        # them on every gfx950 server -- minutes, serialised across TP ranks on
        # torch's build lock -- for models the shape gate then rejects anyway.
        self.use_gfx950_fused_indexer = (
            not self.use_dsa_indexer_fusion
            and gfx950_shape_ok
            and gfx950_weights_ok
            and gfx950_fused_indexer_runtime_ok()
        )
        self._gfx950_fused = None
        if (
            # Only when asked for by name: unset, this path is a default.
            get_exec().kernel.enable_dsa_fused_indexer is True
            and not self.use_gfx950_fused_indexer
        ):
            logger.info(
                "gfx950 fused DSA indexer not used on this layer: "
                "dsa_indexer_fusion=%s shape_supported=%s weights_supported=%s",
                self.use_dsa_indexer_fusion,
                gfx950_shape_ok,
                gfx950_weights_ok,
            )
        if self.use_gfx950_fused_indexer:
            # The fused kernels write Hadamard-rotated index-K, and prefill must
            # write the same format; the AITER fused FP8 writer skips the rotation.
            self.use_aiter_fused_fp8_writer = False
            self.k_norm = LayerNorm(self.head_dim, dtype=torch.bfloat16)
            # Off rather than fatal: without the fused path both phases share a format.
            self.use_gfx950_fused_indexer = hadamard_preserved(self)
        if self.use_gfx950_fused_indexer:
            from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
                Gfx950FusedIndexer,
                prealloc_workspace,
            )

            self._gfx950_fused = Gfx950FusedIndexer(self)
            self._derived_weight_cache_error = (
                "Online weight updates are not supported while the gfx950 fused "
                "DSA indexer is enabled: it keeps one-time copies of k_norm (and "
                "of [wk ; weights_proj] on bf16 checkpoints). Restart with "
                "--no-enable-dsa-fused-indexer to allow online updates."
            )

            # Take the workspace here, while weights load, so calculate_pool_sizes still
            # sees the real free memory. Deferring it left the pools sized against memory
            # that was about to be taken.
            _PAGE_SLACK = 4  # pages of headroom over the derived width
            max_positions = getattr(config, "max_position_embeddings", 0) or 0
            from sglang.srt.mem_cache.allocation_sizing import (
                get_req_to_token_row_width,
            )

            if max_positions:
                req_to_token_row_width = get_req_to_token_row_width(max_positions)
                prealloc_workspace(
                    device=torch.device("cuda", torch.cuda.current_device()),
                    max_cols=(-(-req_to_token_row_width // 64) + _PAGE_SLACK) * 64,
                    fp8_dtype=fp8_dtype,
                )

        # ROCm folds wk and weights_proj into one wk_weights_proj GEMM feeding the
        # AITER fused writer, which drops the Hadamard (indexer scores are
        # invariant to it). The gfx950 fused indexer reads wk and weights_proj
        # separately and needs the Hadamard kept, so merge them only once that
        # gate has declined this layer, which leaves the writer on.
        if (
            _is_hip
            and not envs.SGLANG_DISABLE_DSA_INDEXER_FUSION.get()
            and not is_neox_style
            and self.use_aiter_fused_fp8_writer
        ):
            self.use_dsa_indexer_fusion = True
            del self.wk, self.weights_proj
            self._init_wk_weights_proj(prefix)

        if _use_aiter_gfx95:
            dsa_indexer_hip.init_indexer_hip(self, config)

        # After the gfx950 fused indexer's gate, which may turn the writer off.
        global _FUSED_FP8_WRITER_LOGGED
        if self.use_aiter_fused_fp8_writer and not _FUSED_FP8_WRITER_LOGGED:
            logger.info("Enabled AITER fused FP8 DSA indexer writer")
            _FUSED_FP8_WRITER_LOGGED = True

    def _can_use_dsa_indexer_fusion(self, config, is_neox_style: bool) -> bool:
        return (
            _is_cuda
            and not envs.SGLANG_DISABLE_DSA_INDEXER_FUSION.get()
            and (not is_neox_style or getattr(config, "index_fused_neox_rope", False))
            and not self.skip_rope
        )

    def _init_wk_weights_proj(self, prefix: str) -> None:
        self.wk_weights_proj = ReplicatedLinear(
            self.hidden_size,
            self.head_dim + self.n_heads,
            bias=False,
            params_dtype=torch.bfloat16,
            prefix=add_prefix("wk_weights_proj", prefix),
        )

    @contextlib.contextmanager
    def _with_real_sm_count(self):
        # When pipeline parallelism is enabled, each PP rank initiates a recv operation after the _pp_launch_batch
        # request to receive the PP proxy tensor or output from the previous stage, occupying one SM resource.
        # Model execution runs in parallel with the recv operation, so the SMs available to the indexer must be reduced
        # by 1. Currently, the last rank starts the send result + recv request only after waiting for execution results.
        if self.logits_with_pp_recv:
            pp_recv_sm_count = 1
            with deep_gemm_wrapper.configure_deep_gemm_num_sms(
                self.sm_count - pp_recv_sm_count
            ):
                yield
        else:
            yield

    @property
    def _indexer_cos_sin_cache(self) -> torch.Tensor:
        return self.rotary_emb.cos_sin_cache

    def prepare_merged_k_gate(self) -> None:
        # Post-load, before graph capture: the bf16-head-gate decode reads x once
        # through [wk | weights_proj], whose weights become views of it.
        if self.rocm_nope_prologue is not None:
            self.rocm_nope_prologue.merge_k_gate(self)
            return
        if not (
            _is_cuda
            and self.bf16_head_gate
            and self.skip_rope
            and not self.use_dsa_indexer_fusion
            and self.wk.weight.dtype == torch.bfloat16
            and self.weights_proj.weight.dtype == torch.bfloat16
        ):
            return
        from sglang.kernels.ops.gemm.tiny_gemm import can_use_tiny_gemm

        n, k = self.head_dim + self.n_heads, self.wk.weight.shape[1]
        if not can_use_tiny_gemm(n, k):
            return
        merged = torch.cat([self.wk.weight.data, self.weights_proj.weight.data])
        self.wk.weight.data = merged[: self.head_dim]
        self.weights_proj.weight.data = merged[self.head_dim :]
        self._wk_gate_weight = merged

    def _project_head_gates(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ) -> torch.Tensor:
        # aiter (ROCm gfx95): extract the passthrough bf16 tensor from the
        # 3-tuple (fp8, scale, bf16) produced by fused_rms_fp8_group_quant,
        # avoiding an expensive FP8-to-bf16 dequantization.
        if _use_aiter and _is_gfx95_supported and isinstance(x, tuple) and len(x) == 3:
            x = x[2]
        if _is_cuda:
            if self.bf16_head_gate:
                return torch.mm(x, self.weights_proj.weight.t())
            return torch.mm(x, self.weights_proj.weight.t(), out_dtype=torch.float32)

        weights, _ = self.weights_proj(x)
        if _is_hip:
            # Return bf16; multiplying with q_scale promotes back to fp32.
            return weights
        return weights.float()

    def _project_and_scale_head_gates(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ):
        if self.bf16_head_gate:
            return self._bf16_head_gate(x)
        return self._project_and_scale_head_gates_fp32(x)

    def _get_logits_head_gate(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]], q_scale: torch.Tensor
    ):
        if self.bf16_head_gate:
            return self._apply_q_scale_and_softmax_scale(
                self._bf16_head_gate(x), q_scale
            )
        return self._get_logits_head_gate_fp32(x, q_scale)

    def _bf16_head_gate(self, x: torch.Tensor) -> torch.Tensor:
        # Eager: torch.compile may drop the intermediate bf16 rounding.
        weights = self._project_head_gates(x)
        assert weights.dtype == torch.bfloat16
        return (weights * self.n_heads**-0.5).float()

    @torch.compile(dynamic=True)
    def _project_and_scale_head_gates_fp32(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ):
        weights = self._project_head_gates(x)
        weights = weights * self.n_heads**-0.5
        return weights

    @torch.compile(dynamic=True)
    def _get_logits_head_gate_fp32(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]], q_scale: torch.Tensor
    ):
        weights = self._project_head_gates(x)
        weights = weights * self.n_heads**-0.5
        weights = weights.unsqueeze(-1) * q_scale * self.softmax_scale
        return weights

    @torch.compile(dynamic=True)
    def _apply_q_scale_and_softmax_scale(
        self, weights: torch.Tensor, q_scale: torch.Tensor
    ):
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    @torch.compile(dynamic=True)
    def _scale_head_gates(self, weights_raw: torch.Tensor, q_scale: torch.Tensor):
        weights = weights_raw * self.n_heads**-0.5
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    def _fused_k_weights(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, ...]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # [key | head gate] output of a merged wk / weights_proj GEMM
        if self.use_dsa_indexer_fusion:
            # wk_weights_proj is a bf16 GEMM: take the bf16 passthrough of aiter's
            # (fp8, scale, bf16) activation tuple.
            if isinstance(x, tuple) and len(x) == 3:
                x = x[2]
            kw = self.wk_weights_proj(x)[0]
        else:
            from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16

            if x.shape[0] <= _MERGED_K_GATE_MAX_M:
                kw = tiny_gemm_bf16(x, self._wk_gate_weight)
            else:
                kw = torch.mm(x, self._wk_gate_weight.t())
        return kw.split([self.head_dim, self.n_heads], dim=-1)

    def _aiter_fused_fp8_active(self, forward_batch: ForwardBatch) -> bool:
        if not self.use_aiter_fused_fp8_writer:
            return False
        if is_cp_active(forward_batch) or forward_batch.attn_cp_metadata is not None:
            return False
        # Layer-split needs a no-write fused mode for non-owners; fall back.
        return not hasattr(get_token_to_kv_pool(), "_is_layer_owned")

    def _aiter_fused_fp8_rope_caches(
        self, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        key = (str(device), dtype)
        if self._fused_fp8_rope_cache_key != key:
            self._fused_fp8_cos_cache, self._fused_fp8_sin_cache = (
                prepare_aiter_rope_caches(
                    self.rotary_emb.cos_cache,
                    self.rotary_emb.sin_cache,
                    device=device,
                    dtype=dtype,
                )
            )
            self._fused_fp8_rope_cache_key = key
        return self._fused_fp8_cos_cache, self._fused_fp8_sin_cache

    def _aiter_fused_fp8_prepare_and_store(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        *,
        num_tokens: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        query, _ = self.wq_b(q_lora)
        query = query.view(-1, self.n_heads, self.head_dim)
        if self.use_dsa_indexer_fusion:
            key, weights_raw = self._fused_k_weights(x)
        else:
            key, _ = self.wk(x)
            weights_raw = self._project_head_gates(x)

        out_cache_loc = forward_batch.out_cache_loc
        if num_tokens is not None:
            query = query[:num_tokens]
            key = key[:num_tokens]
            weights_raw = weights_raw[:num_tokens]
            positions = positions[:num_tokens]
            out_cache_loc = out_cache_loc[:num_tokens]
        if out_cache_loc.dtype != torch.int64:
            out_cache_loc = out_cache_loc.to(torch.int64)
        if not out_cache_loc.is_contiguous():
            out_cache_loc = out_cache_loc.contiguous()

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        kv_cache = (
            pool.get_index_k_with_scale_buffer(layer_id=layer_id)
            .view(-1, pool.index_page_size, self.head_dim + 4)
            .view(fp8_dtype)
        )

        q_fp8 = torch.empty_like(query, dtype=fp8_dtype)
        weights = torch.empty_like(weights_raw, dtype=torch.float32)
        cos_cache, sin_cache = self._aiter_fused_fp8_rope_caches(
            query.device, query.dtype
        )
        aiter_fused_fp8_qk_write(
            query,
            q_fp8,
            weights_raw,
            weights,
            key,
            kv_cache,
            out_cache_loc,
            self.k_norm.weight,
            self.k_norm.bias,
            positions,
            cos_cache,
            sin_cache,
            self.k_norm.variance_epsilon,
            self.block_size,
            self.scale_fmt,
            self.softmax_scale * self.n_heads**-0.5,
            preshuffle=_use_aiter_preshuffle,
            is_neox=self.is_neox_style,
            # Padded graph rows still need Q/gate; only K write is skipped.
            compute_all_q_rope=True,
        )
        return q_fp8, weights.unsqueeze(-1)

    def _maybe_rotate(self, x: torch.Tensor) -> torch.Tensor:
        # Match the fused writers decode reads back: V3.2's omit Hadamard,
        # NeoX keeps it.
        if (
            self.use_aiter_fused_fp8_writer
            or not self.apply_hadamard
            or (self.use_dsa_indexer_fusion and not self.fused_indexer_hadamard)
        ):
            return x
        return rotate_activation(x)

    def _gfx950_fused_decode(
        self,
        x,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        metadata: Optional[BaseIndexerMetadata],
        in_graph: bool,
    ) -> Optional[torch.Tensor]:
        """Per-call half of the gate plus the four launches. Returns the (rows,
        index_topk) physical-slot tensor, or None to mean this call is not served
        here -- forward_cuda then continues into the standard path unchanged."""
        from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
            CACHE_TOK_STRIDE,
            MAX_ROWS,
            PAGE_SIZE,
        )
        from sglang.srt.mem_cache.dsa_cache_layer_split import (
            LayerSplitDSATokenToKVPool,
        )

        if metadata is None or in_graph:
            return None
        # draft-extend-v2 rows are an extend chunk, not one query per row.
        if not (
            forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ):
            return None
        # These kernels emit physical page_size=1 slots, which is what the caller
        # wants only while the fused top-k transform is in play. When the topk is
        # forced unfused -- SGLANG_DSA_FUSE_TOPK=0, hisparse on decode, or a PD
        # seed without local-slot remap -- the attention backend transforms the
        # indexer's output itself and therefore expects logical positions, so
        # handing it slots would index the page table with slot ids and corrupt
        # the gather with no error anywhere.
        if metadata.force_unfused_topk:
            _decline_fused("the top-k transform is forced unfused")
            return None
        # CP gathers K outside the kernel, which this path writes itself.
        if forward_batch.attn_cp_metadata is not None:
            _decline_fused("context parallelism gathers K outside the kernel")
            return None
        # bf16 hidden states, or the (fp8, scale, bf16) tuple of the gfx95 fused
        # RMSNorm + quant; run() hands each GEMM the form it takes.
        x_bf16 = x[2] if isinstance(x, tuple) and len(x) == 3 else x
        if not isinstance(x_bf16, torch.Tensor) or x_bf16.dtype != torch.bfloat16:
            _decline_fused("hidden states carry no bf16 copy")
            return None
        # LoRA owns base+delta; the weights this path consumes are base only --
        # wk/weights_proj pre-merged into one bf16 tensor and wq_b taken straight
        # from the module. All three are LoRA-targetable (lora/utils.py maps
        # indexer.wq_b alongside indexer.wk and indexer.weights_proj), so an
        # adapter on any of them has to fall through to the standard path.
        if any(
            getattr(getattr(self, name, None), "set_lora", False)
            for name in ("weights_proj", "wk", "wq_b")
        ):
            _decline_fused("a LoRA adapter owns wk / weights_proj / wq_b")
            return None

        pool = get_token_to_kv_pool()
        if pool.index_page_size != PAGE_SIZE:
            _decline_fused(f"pool page_size is {pool.index_page_size}, not {PAGE_SIZE}")
            return None
        # DSA cache layer split: the standard path stores index-K per layer, and the
        # fused path addresses the same buffer directly.
        if isinstance(pool, LayerSplitDSATokenToKVPool):
            # Ordering, not ownership, is what rules this out. The read buffer is
            # materialised before state.run() writes this step's K, and for a
            # split pool materialising it *is* the owner broadcast (invalidate()
            # clears remote_layer_id, so get_broadcastable_buffer copies straight
            # away). The current token would therefore be missing from the very
            # logits that rank it. The standard path stores first and reads
            # after; matching that here means splitting run() in two, so decline
            # instead -- this combination is untested for this path anyway.
            _decline_fused("the DSA cache layer-split pool needs store-then-read")
            return None

        rows = x_bf16.shape[0]
        if not (1 <= rows <= MAX_ROWS):
            _decline_fused(f"row count is outside [1, {MAX_ROWS}]")
            return None
        # Per-token lengths; decode aliases this to the per-request tensor.
        seqlens = metadata.get_seqlens_expanded()
        page_table_64 = metadata.get_page_table_64()
        if seqlens.shape[0] != rows:
            return None
        if page_table_64 is None or page_table_64.shape[0] == 0:
            return None
        if not page_table_64.is_contiguous() or page_table_64.dtype != torch.int32:
            return None
        out_cache_loc = forward_batch.out_cache_loc
        if (
            out_cache_loc.dtype != torch.int64
            or positions.dtype != torch.int64
            or out_cache_loc.shape[0] < rows
            or positions.shape[0] < rows
            or not out_cache_loc.is_contiguous()
            or not positions.is_contiguous()
        ):
            return None

        state = self._gfx950_fused
        if not state.ensure_workspace(
            device=x_bf16.device,
            max_cols=page_table_64.shape[1] * PAGE_SIZE,
            fp8_dtype=fp8_dtype,
        ):
            return None

        # Draft rows share their request's table; broadcast into the
        # preallocated buffer, since no allocation is legal under capture.
        n_pt, blocks = page_table_64.shape
        if n_pt < rows:
            if rows % n_pt or rows * blocks > state.workspace.page_table.numel():
                return None
            dst = state.workspace.page_table[: rows * blocks].view(rows, blocks)
            dst.view(n_pt, rows // n_pt, blocks).copy_(page_table_64.unsqueeze(1))
            page_table_64 = dst
        else:
            page_table_64 = page_table_64[:rows]

        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        # The owned/read buffer split the standard path uses.
        kv_write = pool.get_index_k_with_scale_buffer(layer_id=layer_id).view(fp8_dtype)
        kv_read = self._get_index_k_read_buffer(pool, layer_id).view(fp8_dtype)
        return state.run(
            x=x,
            q_lora=q_lora,
            positions=positions[:rows],
            out_cache_loc=out_cache_loc[:rows],
            kv_cache=kv_write.view(-1, PAGE_SIZE, CACHE_TOK_STRIDE),
            kv_cache_read=kv_read,
            seqlens_int32=seqlens,
            row_ends_int32=seqlens,
            page_table_64=page_table_64,
            rows=rows,
        )

    def _should_skip_logits_computation(self, forward_batch: ForwardBatch) -> bool:
        # topk_transform selects every valid page slot when kv_len <= index_topk;
        # logits are unnecessary in that case.
        fb = forward_batch

        # Prefill/extend.
        if fb.forward_mode.is_extend_without_speculative():
            if fb.seq_lens_cpu is None or fb.seq_lens_cpu.numel() == 0:
                return False
            return int(fb.seq_lens_cpu.max().item()) <= self.index_topk

        # Decode/idle.
        if fb.forward_mode.is_decode_or_idle():
            if dsa_shards_index_k():
                # the sharded indexer's global top-k handles short rows itself
                return False
            if get_is_capture_mode():
                # Graph replay freezes this branch; use the capture variant,
                # not capture-time sequence lengths.
                from sglang.srt.model_executor.runner_utils.capture_mode import (
                    get_capture_attention_variant,
                )

                # No variant means the full indexer path for any context length.
                return get_capture_attention_variant() == DSA_DENSE
            # Eager k-only decode skip is validated on ROCm only.
            if not _is_hip:
                return False
            if fb.seq_lens_cpu is not None and fb.seq_lens_cpu.numel() > 0:
                batch_max_kv_len = int(fb.seq_lens_cpu.max().item())
            elif fb.seq_lens is not None and fb.seq_lens.numel() > 0:
                batch_max_kv_len = int(fb.seq_lens.max().item())
            else:
                return False
            return batch_max_kv_len <= self.index_topk

        return False

    def _get_q_k_bf16(
        self,
        q_lora: torch.Tensor,
        x: torch.Tensor,
        positions: torch.Tensor,
        enable_dual_stream: bool,
        forward_batch: ForwardBatch,
    ):
        # fused_rms_fp8_group_quant with output_unquantized_inp1=True produces a
        # (fp8, scale, bf16) 3-tuple; extract the bf16 for the unquantized wk layer.
        if isinstance(x, tuple):
            if len(x) >= 3:
                x = x[2]
            else:
                raise ValueError(
                    f"_get_q_k_bf16 received a {len(x)}-tuple; expected a plain tensor "
                    "or a 3-tuple (fp8, scale, bf16) from fused_rms_fp8_group_quant."
                )
        weights_raw = None
        if enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)

            with deep_gemm_wrapper.configure_deep_gemm_num_sms(
                self.half_device_sm_count
            ):
                query, _ = self.wq_b(q_lora)
                query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
                q_rope, _ = torch.split(
                    query,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )
            with torch.cuda.stream(self.alt_stream):
                if self.use_dsa_indexer_fusion:
                    key, weights_raw = self._fused_k_weights(x)
                else:
                    key, _ = self.wk(x)
                key = self.k_norm(key)

                k_rope, _ = torch.split(
                    key,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )

            current_stream.wait_stream(self.alt_stream)
        else:
            query, _ = self.wq_b(q_lora)
            query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
            q_rope, _ = torch.split(
                query, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )
            if self.use_dsa_indexer_fusion:
                key, weights_raw = self._fused_k_weights(x)
            else:
                key, _ = self.wk(x)
            key = self.k_norm(key)
            k_rope, _ = torch.split(
                key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )

        if not self.skip_rope:
            q_rope, k_rope = self.rotary_emb(positions, q_rope, k_rope)

            self._update_rope_guarded(query[..., : self.rope_head_dim], q_rope)
            self._update_rope_guarded(key[..., : self.rope_head_dim], k_rope)

        if enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            query = self._maybe_rotate(query)

            with torch.cuda.stream(self.alt_stream):
                key = self._maybe_rotate(key)
            current_stream.wait_stream(self.alt_stream)
        elif self.alt_stream is not None and is_cp_active(forward_batch):
            key = self._maybe_rotate(key)
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            query = self._maybe_rotate(query)

            # Gather the full key on alt_stream so the CP all-gather overlaps
            # with the query rotate above on the current stream.
            with torch.cuda.stream(self.alt_stream):
                key = get_cp_strategy().materialize_full_indexer_k_cache(
                    key, forward_batch
                )
            current_stream.wait_stream(self.alt_stream)
            return query, key, weights_raw
        else:
            query = self._maybe_rotate(query)
            key = self._maybe_rotate(key)

        # allgather+rerrange
        if is_cp_active(forward_batch):
            key = get_cp_strategy().materialize_full_indexer_k_cache(key, forward_batch)
        return query, key, weights_raw

    def _get_k_bf16(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
    ):
        # fused_rms_fp8_group_quant with output_unquantized_inp1=True produces a
        # (fp8, scale, bf16) 3-tuple; extract the bf16 for the unquantized wk layer.
        if isinstance(x, tuple):
            if len(x) >= 3:
                x = x[2]
            else:
                raise ValueError(
                    f"_get_k_bf16 received a {len(x)}-tuple; expected a plain tensor "
                    "or a 3-tuple (fp8, scale, bf16) from fused_rms_fp8_group_quant."
                )
        if self.use_dsa_indexer_fusion:
            key, _ = self._fused_k_weights(x)
        else:
            key, _ = self.wk(x)
        key = self.k_norm(key)
        if not self.skip_rope:
            k_rope, _ = torch.split(
                key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )

            # Rotary may update both inputs in place, so the K-only path must
            # not alias its dummy query with the key.
            if _is_cuda or _is_hip or _is_xpu:
                dummy_q_rope = torch.empty_like(k_rope)
            else:
                dummy_q_rope = k_rope
            _, k_rope = self.rotary_emb(positions, dummy_q_rope, k_rope)
            self._update_rope_guarded(key[..., : self.rope_head_dim], k_rope)
        key = self._maybe_rotate(key)

        return key

    def _fused_k_prepare_and_store(
        self,
        key_raw: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc
        if self.skip_rope:
            self._store_index_k_cache(
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=self.k_norm(key_raw),
                act_quant=act_quant,
                out_cache_loc=out_cache_loc,
            )
            return
        pool = get_token_to_kv_pool()
        page_size = pool.index_page_size
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
            return
        if (
            not _is_fp8_fnuz
            and out_cache_loc is not None
            and not dsa_shards_index_k()
            and can_use_dsa_fused_store(torch.bfloat16, out_cache_loc.dtype, page_size)
        ):
            for buf, loc, rows in _index_k_write_targets(pool, layer_id, out_cache_loc):
                fused_k_indexer_norm_rope_store(
                    key_raw if rows is None else key_raw.index_select(0, rows),
                    buf,
                    loc,
                    self.k_norm.weight,
                    self.k_norm.bias,
                    self.k_norm.variance_epsilon,
                    self._indexer_cos_sin_cache,
                    positions if rows is None else positions.index_select(0, rows),
                    page_size,
                    hadamard=self.fused_indexer_hadamard,
                    neox_style=self.is_neox_style,
                )
            return

        # Fallback: separate K kernel + store kernel.
        key = fused_k_indexer_norm_rope(
            key_raw,
            self.k_norm.weight,
            self.k_norm.bias,
            self.k_norm.variance_epsilon,
            self._indexer_cos_sin_cache,
            positions,
            hadamard=self.fused_indexer_hadamard,
            neox_style=self.is_neox_style,
        )
        self._store_index_k_cache(
            forward_batch=forward_batch,
            layer_id=layer_id,
            key=key,
            act_quant=act_quant,
            out_cache_loc=out_cache_loc,
        )

    def _quantize_query(
        self, query: torch.Tensor, act_quant
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return act_quant(query, self.block_size, self.scale_fmt)

    def _fused_q_prepare_and_store(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        *,
        num_tokens: Optional[int] = None,
        enable_dual_stream: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # num_tokens (graph split-op contract) slices q/k/positions/out_cache_loc
        # to the unpadded count; the returned q_fp8/weights are sliced to match.
        out_cache_loc = forward_batch.out_cache_loc
        if num_tokens is not None:
            positions = positions[:num_tokens]
            out_cache_loc = out_cache_loc[:num_tokens]

        if self.alt_stream is None or not enable_dual_stream:
            key, weights_raw = self._fused_k_weights(x)
            if num_tokens is not None:
                key = key[:num_tokens]
                weights_raw = weights_raw[:num_tokens]
            self._fused_k_prepare_and_store(
                key,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
            )
            q = self.wq_b(q_lora)[0].view(-1, self.n_heads, self.head_dim)
            if num_tokens is not None:
                q = q[:num_tokens]
            return self._fused_q_quant(q, weights_raw, positions)

        # Two overlap stages: wq_b GEMM (alt) || wk_weights_proj GEMM (current),
        # then fused Q kernel (current) || fused K kernel + cache store (alt).
        # wait_stream calls are ordered by issue position so each side waits only
        # on the GEMMs it consumes, not on the other side's fused kernel.
        current_stream = torch.cuda.current_stream()
        self.alt_stream.wait_stream(current_stream)

        key, weights_raw = self._fused_k_weights(x)
        if num_tokens is not None:
            key = key[:num_tokens]
            weights_raw = weights_raw[:num_tokens]

        # Issued after the main GEMM so the join stays on the main lane at graph replay.
        with torch.cuda.stream(self.alt_stream):
            q = self.wq_b(q_lora)[0].view(-1, self.n_heads, self.head_dim)
            if num_tokens is not None:
                q = q[:num_tokens]

        current_stream.wait_stream(self.alt_stream)
        self.alt_stream.wait_stream(current_stream)
        q_fp8, weights = self._fused_q_quant(q, weights_raw, positions)
        with torch.cuda.stream(self.alt_stream):
            self._fused_k_prepare_and_store(
                key,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
            )

        current_stream.wait_stream(self.alt_stream)
        return q_fp8, weights

    def _fused_q_quant(
        self, q: torch.Tensor, weights_raw: torch.Tensor, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.skip_rope:
            return indexer_q_quant_head_gate(
                q.contiguous(), weights_raw, self.softmax_scale, self.scale_fmt
            )
        return fused_q_indexer_rope_first_quant(
            q.contiguous(),
            weights_raw,
            self.softmax_scale * self.n_heads**-0.5,
            self._indexer_cos_sin_cache,
            positions,
            hadamard=self.fused_indexer_hadamard,
            neox_style=self.is_neox_style,
        )

    @staticmethod
    def _update_rope_guarded(dst: torch.Tensor, src: torch.Tensor) -> None:
        # On AMD with in-place RoPE kernels, self-aliasing can occur;
        # skip write-back when src/dst tensors point to a single memory.
        # data_ptr() is not comparable inside torch.compile, so skip the guard there.
        if not torch.compiler.is_compiling() and src.data_ptr() == dst.data_ptr():
            return
        dst.copy_(src)

    @staticmethod
    def _get_index_k_read_buffer(pool, layer_id: int) -> torch.Tensor:
        # Read path: prefer the owner-broadcast scratch buffer under DSA cache
        # layer split; fall back to the owned buffer for plain pools. Stores go
        # through get_index_k_with_scale_buffer() (owned buffer) instead.
        if hasattr(pool, "get_broadcastable_index_k_with_scale_buffer"):
            return pool.get_broadcastable_index_k_with_scale_buffer(layer_id)
        return pool.get_index_k_with_scale_buffer(layer_id=layer_id)

    @staticmethod
    def _pad_heads_for_deep_gemm(q_fp8, weights):
        """Pad q and weights to 32 heads when num_heads < 32,
        so that block_q = 128/num_heads doesn't exceed seq_len_alignment(4)."""
        num_heads = q_fp8.shape[1]
        if num_heads >= 32:
            return q_fp8, weights, num_heads
        target_heads = 32
        q_fp8 = torch.nn.functional.pad(q_fp8, (0, 0, 0, target_heads - num_heads))
        weights = torch.nn.functional.pad(weights, (0, target_heads - num_heads))
        return q_fp8, weights, num_heads

    def _paged_mqa_logits(
        self,
        q_fp8: torch.Tensor,
        kv_cache_fp8: torch.Tensor,
        weights: torch.Tensor,
        context_lens: torch.Tensor,
        block_table: torch.Tensor,
        schedule_metadata: torch.Tensor,
        max_len: int,
        clean_logits: bool = False,
    ) -> torch.Tensor:
        return resolve_fp8_paged_mqa_logits_fn()(
            q_fp8,
            kv_cache_fp8,
            weights,
            context_lens,
            block_table,
            schedule_metadata,
            max_len,
            clean_logits=clean_logits,
        )

    def _mqa_logits(
        self,
        q_fp8: torch.Tensor,
        kv_fp8: Tuple[torch.Tensor, torch.Tensor],
        weights: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
    ) -> torch.Tensor:
        q_padded, w_padded, _ = self._pad_heads_for_deep_gemm(q_fp8, weights)
        if use_bf16_indexer_logits():
            return fp8_mqa_logits_bf16(q_padded, kv_fp8, w_padded, ks, ke)
        return resolve_fp8_mqa_logits_fn()(
            q_padded,
            kv_fp8,
            w_padded,
            ks,
            ke,
            clean_logits=False,
        )

    def _mask_init_and_local_tokens(
        self,
        logits: torch.Tensor,
        lengths: torch.Tensor,
        row_starts: Optional[torch.Tensor] = None,
    ):
        if self.num_init_tokens == 0 and self.num_local_tokens == 0:
            return logits
        if row_starts is None:
            row_starts = lengths.new_zeros(lengths.shape[0])
        num_init_tokens = self.num_init_tokens
        num_local_tokens = self.num_local_tokens
        if num_init_tokens > 0:
            init_idxs = (
                torch.arange(
                    num_init_tokens, dtype=lengths.dtype, device=lengths.device
                )[None, :]
                + row_starts[:, None]
            )
            init_idxs.clamp_max_(logits.shape[-1] - 1)
            logits.scatter_(dim=1, index=init_idxs, value=float("inf"))
        if num_local_tokens > 0:
            local_idxs = (
                lengths[:, None]
                - 1
                + row_starts[:, None]
                - torch.arange(
                    num_local_tokens, dtype=lengths.dtype, device=lengths.device
                )[None, :]
            )
            local_idxs.clamp_min_(0)
            logits.scatter_(dim=1, index=local_idxs, value=float("inf"))
        return logits

    def _get_topk_paged(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
    ) -> torch.Tensor:
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)
        if self.fp4_index_k:
            return dsa_indexer_hip.fp4_topk_paged(
                self, forward_batch, layer_id, q_fp8, weights, metadata
            )

        page_size = get_token_to_kv_pool().index_page_size
        # NOTE(dark): blocksize = 64 is hardcoded in deep_gemm
        if _is_hip:
            if _use_aiter_preshuffle:
                assert page_size % 16 == 0, (
                    f"HIP preshuffle requires page_size to be a multiple of 16, got {page_size}"
                )
            else:
                assert page_size == 1, (
                    f"HIP legacy DSA path requires page_size == 1, got {page_size}"
                )
        elif _is_xpu:
            assert page_size in (
                64,
                128,
            ), f"XPU DSA only supports page_size 64 or 128, got {page_size}"
        else:
            assert page_size == 64, "only support page size 64"
        # NOTE(dark): this support extend/decode/decode+graph
        if _is_hip and not _use_aiter_preshuffle:
            block_tables = metadata.get_page_table_1()
        else:
            block_tables = metadata.get_page_table_64()

        max_seq_len = block_tables.shape[1] * page_size
        kv_cache_fp8 = self._get_index_k_read_buffer(get_token_to_kv_pool(), layer_id)

        blocksize = page_size
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            seqlens_32 = metadata.get_seqlens_expanded()
        else:
            seqlens_32 = metadata.get_seqlens_int32()
        # Reuse pre-computed schedule metadata if available (from init_forward_metadata),
        # otherwise fall back to computing it here.
        schedule_metadata = getattr(metadata, "paged_mqa_schedule_metadata", None)
        assert len(q_fp8.shape) == 3
        # attn_tp_size > 1 or MAX_LEN padding mode can leave padding in the
        # hidden states; q_offset is the real (unpadded) q length.
        q_offset = sum(metadata.get_dsa_extend_len_cpu())

        B = metadata.get_seqlens_int32().shape[0]
        next_n = q_offset // B if B > 0 else 0
        dcp_size, _ = _index_k_dcp()
        assert (
            dcp_size == 1
            or forward_batch.forward_mode.is_decode_or_idle()
            or forward_batch.forward_mode.is_target_verify()
        ), "DSA DCP runs the paged top-k in decode and target verify only"
        use_cute_dsl = (
            self.paged_mqa_logits_backend.is_cutedsl()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and dcp_size == 1
        )
        dsl_expand_factor, dsl_atom = 1, 1
        if (
            use_cute_dsl
            and forward_batch.forward_mode.is_target_verify()
            and next_n >= 2
        ):
            assert pick_dsl_expand is not None, "CuTe DSL paged MQA is CUDA-only."
            dsl_expand_factor, dsl_atom = pick_dsl_expand(
                next_n,
                batch_size=B,
                max_ctx=max_seq_len,
                num_sms=self.sm_count,
                kernel_atoms=(1, 2, 3, 4),
                num_heads=self.n_heads,
            )
        ctx_2d = getattr(metadata, "paged_mqa_ctx_lens_2d", None)
        use_dg_native = (
            not use_cute_dsl
            and _is_cuda
            and forward_batch.forward_mode.is_target_verify()
            and next_n >= 2
            and ctx_2d is not None
            and ctx_2d.shape == (B, next_n)
        )

        if use_dg_native:
            seqlens_32_2d = ctx_2d
        elif ctx_2d is not None:
            if ctx_2d.size(1) == 1:
                seqlens_32_2d = ctx_2d
            else:
                seqlens_32_2d = ctx_2d.reshape(-1).contiguous().view(-1, 1)
        elif seqlens_32.dim() == 2:
            if seqlens_32.size(1) == 1:
                seqlens_32_2d = seqlens_32.contiguous()
            else:
                seqlens_32_2d = seqlens_32.reshape(-1).contiguous().view(-1, 1)
        else:
            seqlens_32_2d = seqlens_32.contiguous().view(-1, 1)
        if _is_cuda:
            if schedule_metadata is None:
                schedule_metadata = resolve_paged_mqa_logits_metadata_fn()(
                    seqlens_32_2d, blocksize, self.sm_count
                )

        assert len(kv_cache_fp8.shape) == 2
        block_kv = page_size
        num_heads_kv = 1
        head_dim_with_sf = self._HEAD_DIM_WITH_SF
        kv_cache_fp8 = kv_cache_fp8.view(
            kv_cache_fp8.shape[0], block_kv, num_heads_kv, head_dim_with_sf
        )
        assert len(weights.shape) == 3
        weights = weights.squeeze(2)

        if self._hist_topk is not None and dcp_size == 1:
            topk_result = dsa_indexer_hip.hist_topk_paged(
                self, self._hist_topk, forward_batch, layer_id, q_fp8, weights,
                seqlens_32, metadata,
            )  # fmt: skip
            if topk_result is not None:
                return topk_result

        # SM100 DeepGEMM paged MQA requires batch_size <= num_sms; chunk larger batches.
        # Exception: with DCP-sharded index K, the unchunked call is bitwise equal to
        # the chunked path up to 1024 reqs x next_n 8 (DeepGEMM 0.2.3 on GB300).
        def _chunked_fp8_paged_mqa_logits(
            q: torch.Tensor,
            kv_cache: torch.Tensor,
            w: torch.Tensor,
            context_lens: torch.Tensor,
            block_table: torch.Tensor,
            mqa_schedule_metadata: torch.Tensor,
            max_len: int,
            clean_logits: bool = False,
        ) -> torch.Tensor:
            batch_size, chunk_next_n = q.shape[:2]
            if batch_size == 0:
                return torch.empty((0, max_len), dtype=torch.float32, device=q.device)
            if batch_size <= self.sm_count or (
                dcp_size > 1
                and chunk_next_n <= 8
                and batch_size <= 1024
                and get_platform().is_sm100
            ):
                return self._paged_mqa_logits(
                    q,
                    kv_cache,
                    w,
                    context_lens,
                    block_table,
                    mqa_schedule_metadata,
                    max_len,
                    clean_logits=clean_logits,
                )
            logits_chunks = []
            for start in range(0, batch_size, self.sm_count):
                end = min(start + self.sm_count, batch_size)
                chunk_context_lens = context_lens[start:end]
                chunk_schedule_metadata = resolve_paged_mqa_logits_metadata_fn()(
                    chunk_context_lens, blocksize, self.sm_count
                )
                logits_chunks.append(
                    self._paged_mqa_logits(
                        q[start:end],
                        kv_cache,
                        w[start * chunk_next_n : end * chunk_next_n],
                        chunk_context_lens,
                        block_table[start:end],
                        chunk_schedule_metadata,
                        max_len,
                        clean_logits=clean_logits,
                    )
                )
            return torch.cat(logits_chunks, dim=0)

        if self._dcp_split_paged_rows(forward_batch, metadata, q_fp8.shape[0]):
            return self._get_topk_paged_dcp_split(
                q_fp8, kv_cache_fp8, weights, metadata, max_seq_len, block_kv
            )

        # verify_shares_index_k's 64-key pages imply AITER's preshuffled layout
        if _use_aiter_gfx95 and dsa_indexer_hip.verify_shares_index_k(
            forward_batch, q_fp8, block_tables, page_size, q_offset, B, next_n, dcp_size
        ):
            logits = dsa_indexer_hip.verify_paged_mqa_logits(
                forward_batch, layer_id, q_fp8, kv_cache_fp8, weights, seqlens_32_2d,
                block_tables, max_seq_len, q_offset, B, next_n, block_kv,
            )  # fmt: skip
        elif self.paged_mqa_logits_backend.is_aiter():
            if q_offset == 0:
                # Aiter's SplitKV scheduling divides by the query count.
                # An empty rank needs only invalid top-k indices, no kernels.
                return torch.full(
                    (q_fp8.shape[0], self.index_topk),
                    -1,
                    dtype=torch.int32,
                    device=q_fp8.device,
                )
            # under DCP (gfx950), block_tables cover only this rank's index-K shard
            row_lens = seqlens_32_2d.view(-1) if dcp_size > 1 else seqlens_32
            schedule_kwargs = {}
            # gfx950: balance the grid over each row's real length, not a fixed split
            if _use_aiter_preshuffle and _is_gfx95_supported:
                schedule_kwargs["persistent_schedule"] = (
                    dsa_indexer_hip.paged_logits_persistent_schedule(
                        forward_batch, layer_id, row_lens, max_seq_len
                    )
                )
            # DP-attention can pad q/weights beyond the real metadata rows.
            # Aiter has no q_offset argument, so trim its inputs explicitly;
            # top-k padding is restored below for the downstream consumer.
            logits = aiter_paged_mqa_logits(
                q_fp8[:q_offset],
                kv_cache_fp8,
                weights[:q_offset],
                row_lens,
                block_tables,
                max_seq_len,
                preshuffle=_use_aiter_preshuffle,
                kv_block_size=block_kv,
                **schedule_kwargs,
            )
        elif _is_xpu:
            logits = sgl_fp8_paged_mqa_logits(
                q_fp8[:q_offset],
                kv_cache_fp8,
                weights[:q_offset],
                seqlens_32_2d,
                block_tables,
                None,
                max_seq_len,
                clean_logits=False,
            )
        elif use_cute_dsl:
            logits = cutedsl_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                metadata.get_seqlens_int32(),
                block_tables,
                schedule_metadata,
                max_seq_len,
                q_offset=q_offset,
                B=B,
                next_n=next_n,
                is_target_verify=forward_batch.forward_mode.is_target_verify(),
                dsl_expand_factor=dsl_expand_factor,
                dsl_atom=dsl_atom,
                blocksize=blocksize,
                sm_count=self.sm_count,
                get_paged_mqa_logits_metadata_fn=resolve_paged_mqa_logits_metadata_fn(),
            )
        elif use_dg_native:
            logits = deepgemm_paged_mqa_logits_native(
                _chunked_fp8_paged_mqa_logits,
                q_fp8,
                kv_cache_fp8,
                weights,
                seqlens_32_2d,
                block_tables,
                schedule_metadata,
                max_seq_len,
                q_offset=q_offset,
                B=B,
                next_n=next_n,
            )
        else:
            logits = deepgemm_paged_mqa_logits_split(
                _chunked_fp8_paged_mqa_logits,
                q_fp8,
                kv_cache_fp8,
                weights,
                seqlens_32_2d,
                block_tables,
                schedule_metadata,
                max_seq_len,
                q_offset=q_offset,
            )

        if dcp_size > 1:
            # attention reads local KV slots and their counts
            topk_result = dcp_local_topk(
                logits[:q_offset],
                seqlens_32_2d.view(-1)[:q_offset],
                seqlens_32.view(-1)[:q_offset],
                block_tables,
                self.index_topk,
                page_size,
                metadata.attn_metadata.topk_v2_plan,
                metadata.attn_metadata.dcp_topk_length,
            )
        else:
            # NOTE(dark): logits should be cleaned in topk_transform
            self._mask_init_and_local_tokens(logits, seqlens_32)
            topk_result = metadata.topk_transform(logits, self.index_topk)
        # Restore possible padding exist in the hidden states.
        if q_offset < q_fp8.shape[0]:
            pad_len = q_fp8.shape[0] - q_offset
            padding = torch.full(
                (pad_len, topk_result.shape[1]),
                -1,
                dtype=topk_result.dtype,
                device=topk_result.device,
            )
            topk_result = torch.cat([topk_result, padding], dim=0)
        return topk_result

    def _dcp_split_paged_rows(
        self, forward_batch: ForwardBatch, metadata: BaseIndexerMetadata, rows: int
    ) -> bool:
        """Whether paged (decode / verify) rows can be scored 1/W per DCP rank.

        Every rank holds the whole index K, so without the split each one
        scores every row against every key. The fused paged top-k reads the
        page table row by row, which is what lets a row slice through it.
        """
        if not (
            _is_hip
            and getattr(metadata, "dcp_size", 1) > 1
            and self.paged_mqa_logits_backend.is_aiter()
        ):
            return False
        mode = forward_batch.forward_mode
        if not (mode.is_decode() or mode.is_target_verify()):
            return False
        from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
            TopkTransformMethod,
        )

        return (
            envs.SGLANG_DSA_FUSE_TOPK.get()
            and not metadata.force_unfused_topk
            and metadata.topk_backend.should_use_topk_v2()
            and metadata.topk_transform_method == TopkTransformMethod.PAGED
            and 0 < self.index_topk <= 2048
            and metadata.attn_metadata.real_page_table.shape[0] == rows
            and metadata.get_seqlens_expanded().shape[0] == rows
        )

    def _get_topk_paged_dcp_split(
        self,
        q_fp8: torch.Tensor,
        kv_cache_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        max_seq_len: int,
        block_kv: int,
    ) -> torch.Tensor:
        from sglang.kernels.ops.attention.dsv4.topk import topk_transform_packed_v2

        attn_metadata = metadata.attn_metadata
        rows = q_fp8.shape[0]
        per, slot, lo, hi = dcp_split_rows(rows)
        topk = torch.empty(
            (per * get_parallel().dcp_group.world_size, self.index_topk),
            dtype=torch.int32,
            device=q_fp8.device,
        )
        # Fewer rows than ranks leaves the tail ranks with an empty stride, and
        # the paged MQA logits kernel sizes its split-KV by the row count.
        if hi > lo:
            lengths = metadata.get_seqlens_expanded()[lo:hi]
            logits = aiter_paged_mqa_logits(
                q_fp8[lo:hi],
                kv_cache_fp8,
                weights[lo:hi],
                lengths,
                attn_metadata.real_page_table[lo:hi],
                max_seq_len,
                preshuffle=_use_aiter_preshuffle,
                kv_block_size=block_kv,
            )
            self._mask_init_and_local_tokens(logits, lengths)
            # Packed top-k with a row -> page-table-row map: the slice's rows
            # keep their own page-table rows, and no full-batch plan is read.
            row_ids = torch.arange(lo, hi, dtype=torch.int32, device=q_fp8.device)
            topk_transform_packed_v2(
                logits,
                lengths,
                attn_metadata.real_page_table,
                topk[slot : slot + hi - lo],
                attn_metadata.page_size,
                row_starts=torch.zeros_like(row_ids),
                row_to_batch=row_ids,
            )
        dcp_all_gather_rows_(topk, per, slot)
        return topk[:rows]

    def _get_mqa_logits_budget_bytes(self, device_index: int) -> int:
        cached_budget = self._mqa_logits_budget_bytes.get(device_index)
        if cached_budget is not None:
            return cached_budget

        # Graph capture cannot sync the host; use the static guard and do not
        # cache it, so the first eager prefill still measures the real budget.
        # gfx950 breakable-graph replay keeps the capture mode on while this runs eagerly.
        if (
            torch.cuda.is_current_stream_capturing()
            if _is_gfx95_supported
            else get_is_capture_mode()
        ):
            return mqa_logits_static_budget_bytes(device_index=device_index)

        budget_bytes = mqa_logits_budget_bytes(
            device_index=device_index, allow_sync=True
        )
        self._mqa_logits_budget_bytes[device_index] = budget_bytes
        return budget_bytes

    def _get_topk_ragged(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        topk_result: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        assert forward_batch.forward_mode.is_extend_without_speculative()

        page_size = get_token_to_kv_pool().index_page_size
        if _is_hip:
            if _use_aiter_preshuffle:
                assert page_size % 16 == 0, (
                    f"HIP preshuffle requires page_size to be a multiple of 16, got {page_size}"
                )
            else:
                assert page_size == 1, (
                    f"HIP legacy DSA path requires page_size == 1, got {page_size}"
                )
        else:
            if _is_xpu:
                assert page_size in (
                    64,
                    128,
                ), f"XPU DSA requires page_size 64 or 128, got {page_size}"
            else:
                assert page_size == 64, "only support page size 64"

        assert len(weights.shape) == 3
        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )
        weights = weights.squeeze(-1)

        if _is_hip and not _use_aiter_preshuffle:
            block_tables = metadata.get_page_table_1()
        else:
            block_tables = metadata.get_logical_page_table()

        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )

        batch_size = len(block_tables)
        token_nums, _, _ = q_fp8.shape
        device = q_fp8.device
        device_index = device.index
        assert device_index is not None, "q_fp8 must be on an indexed CUDA device"

        if topk_result is None:
            topk_result = torch.full(
                (token_nums, self.index_topk), -1, device=device, dtype=torch.int32
            )
        if batch_size == 0:
            return topk_result

        ks, ke = metadata.get_indexer_kvcache_range()
        ks_cpu = metadata.get_indexer_kvcache_start_cpu()

        indexer_seq_lens_cpu = metadata.get_indexer_seq_len_cpu()
        seq_len_sum = torch.sum(indexer_seq_lens_cpu).item()
        max_seq_len = torch.max(indexer_seq_lens_cpu).item()
        if self.fp4_index_k:
            # MXFP4 keys of every DCP rank, staged into pages, in kv_fp8's place
            kv_fp8 = dsa_indexer_hip.fp4_dcp_gather_index_k(
                layer_id, metadata, block_tables, indexer_seq_lens_cpu
            )
        elif dsa_shards_index_k():
            k_fp8, k_scale = self._dcp_gather_index_k(
                layer_id, metadata, block_tables, indexer_seq_lens_cpu
            )
        else:
            k_fp8, k_scale = get_token_to_kv_pool().get_index_k_scale_buffer(
                layer_id,
                metadata.get_indexer_seq_len(),
                block_tables,
                seq_len_sum,
                max_seq_len,
            )
        if not self.fp4_index_k:
            if _is_fp8_fnuz:
                k_fp8 = k_fp8.view(torch.float8_e4m3fnuz)
            else:
                k_fp8 = k_fp8.view(torch.float8_e4m3fn)

            k_scale = k_scale.view(torch.float32).squeeze(-1)
            kv_fp8 = (k_fp8, k_scale)
        bf16_logits = use_bf16_indexer_logits()

        # Check if we need to chunk to avoid OOM
        seq_lens_expanded = metadata.get_seqlens_expanded()
        token_to_batch_idx = metadata.get_token_to_batch_idx()
        q_offset = ks.shape[0]
        k_offset = kv_fp8.num_keys if self.fp4_index_k else k_fp8.shape[0]
        # Short contexts keep the dense path: with fewer than ~8 x topk keys the sampled filter keeps most keys
        # and loses to DeepGEMM logits + top-k (measured on B200 / B300).
        use_lite = (
            self.use_prefill_lite_topk
            and max_seq_len >= 8 * self.index_topk
            and isinstance(metadata, DSAIndexerMetadata)
            and not metadata.force_unfused_topk
        )
        hc_compare = _HC_TOPK_COMPARE is not None and _HC_TOPK_COMPARE.on_call(
            forward_batch, layer_id, use_lite, max_seq_len, q_offset, k_offset, self.index_topk
        )
        hc_row = None
        if _HC_TOPK_COMPARE is not None:
            hc_row = _HC_TOPK_COMPARE.row_targets(
                forward_batch, metadata, layer_id, use_lite, q_offset, _is_hip or _is_xpu
            )
        if use_lite:
            self._prefill_lite_topk(
                q_fp8[:q_offset],
                weights[:q_offset],
                k_fp8,
                k_scale,
                ks,
                ke,
                metadata,
                topk_result[:q_offset],
            )
            if hc_compare:
                _HC_TOPK_COMPARE.compare(
                    self, layer_id, q_fp8[:q_offset], weights[:q_offset],
                    k_fp8, k_scale, ks, ke, metadata, topk_result[:q_offset],
                )  # fmt: skip
            return topk_result
        # Every DCP rank holds the whole index K: score 1/W of the rows each, then
        # all-gather the top-k.
        split = _is_hip and getattr(metadata, "dcp_size", 1) > 1
        topk_dst = topk_result
        tp_split = None
        if split:
            row_per, row_slot, row_lo, row_hi = dcp_split_rows(q_offset)
            # Gather in place unless the strides would spill past the real rows.
            if (
                row_per * metadata.dcp_size != q_offset
                or not topk_result.is_contiguous()
            ):
                topk_dst = topk_result.new_empty(
                    (row_per * metadata.dcp_size, topk_result.shape[1])
                )
        else:
            tp_split = self._indexer_tp_split(
                forward_batch=forward_batch, q_offset=q_offset
            )
            if tp_split is None:
                row_lo, row_hi = 0, q_offset
            else:
                row_lo, row_hi = tp_split.row_lo, tp_split.row_hi
        need_chunk, logits_budget_bytes = mqa_logits_should_chunk(
            num_rows=row_hi - row_lo,
            num_cols=k_offset,
            get_budget_bytes=lambda: (
                self._get_mqa_logits_budget_bytes(device_index)
                * (2 if bf16_logits else 1)
            ),
            rocm=_is_hip,
        )

        if hc_row is not None:
            hc_row.layout(need_chunk or tp_split is not None, row_lo, row_hi, need_chunk)
        hc_split = None
        if _HC_SPLIT is not None:
            hc_split = _HC_SPLIT.begin(
                self, forward_batch, metadata, layer_id, batch_size, q_offset, k_offset,
                device_index, tp_split, row_lo, row_hi, need_chunk, logits_budget_bytes, split,
            )

        if not need_chunk and not split and tp_split is None:
            assert q_fp8[:q_offset].shape[0] != 0
            with self._with_real_sm_count():
                if _is_gfx95_supported:
                    logits = dsa_indexer_hip.ragged_mqa_logits(
                        self, q_fp8[:q_offset], weights[:q_offset], kv_fp8, ks, ke,
                        ks_cpu=ks_cpu,
                    )  # fmt: skip
                elif _is_hip:
                    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

                    kv, scale = kv_fp8
                    # Match the CUDA deep_gemm path (clean_logits=False): the topk
                    # transform masks invalid positions via ks/ke/lengths, so the
                    # -inf pre-fill of the [tokens x seq_len_kv] logits buffer is
                    # redundant and grows quadratically with context length.
                    logits = fp8_mqa_logits(
                        q_fp8[:q_offset],
                        kv,
                        scale,
                        weights[:q_offset],
                        ks,
                        ke,
                        clean_logits=False,
                    )
                elif _is_xpu:
                    logits = sgl_fp8_mqa_logits(
                        q_fp8[:q_offset],
                        kv_fp8,
                        weights[:q_offset],
                        ks,
                        ke,
                        clean_logits=False,
                    )
                else:
                    logits = self._mqa_logits(
                        q_fp8[:q_offset], kv_fp8, weights[:q_offset], ks, ke
                    )
            assert logits.shape[0] == len(seq_lens_expanded)
            assert logits.shape[1] == k_offset

            if hc_split is not None:
                hc_split.route("whole", None)
                hc_split.chunk(0, q_offset, logits)
            self._mask_init_and_local_tokens(logits, seq_lens_expanded, ks)
            if hc_row is not None:
                hc_row.before(logits, ks, seq_lens_expanded, 0)
            raw_topk_result = metadata.topk_transform(logits, self.index_topk, ks=ks)
            if hc_row is not None:
                hc_row.after(raw_topk_result, 0)
            topk_result[:q_offset] = raw_topk_result
            if hc_row is not None:
                hc_row.finish(topk_result[:q_offset])
            if hc_split is not None:
                hc_split.finish()
            return topk_result

        max_rows = max(1, row_hi - row_lo)
        if need_chunk:
            bytes_per_row = k_offset * self._MQA_LOGITS_BYTES_PER_ELEM
            max_rows = max(1, int(logits_budget_bytes // max(bytes_per_row, 1)))
            max_rows = min(max_rows, q_offset)
        if hc_split is not None:
            hc_split.route("chunked", max_rows)

        global_topk_offset = metadata.attn_metadata.topk_indices_offset
        cu_seqlens_q_full = None
        if global_topk_offset is None:
            cu_seqlens_q_full = torch.ones(q_offset, dtype=torch.int32, device=device)

        assert seq_lens_expanded.shape[0] == q_offset, (
            f"seq_lens_expanded length mismatch: {seq_lens_expanded.shape[0]} != {q_offset}"
        )
        if global_topk_offset is not None:
            assert global_topk_offset.shape[0] >= q_offset, (
                f"topk_indices_offset too short: {global_topk_offset.shape[0]} < {q_offset}"
            )

        hc_replay_call = (
            _HC_REPLAY is not None
            and tp_split is not None
            and not (_is_hip or _is_xpu or _is_gfx95_supported)
            and _HC_REPLAY.wants(layer_id, batch_size)
        )
        hc_kd = (  # hc INF-1074 key diff: this call's scores, kept when it is replayed
            _HC_REPLAY.keydiff_begin(row_lo, row_hi, q_fp8, weights, kv_fp8, ks, ke,
                                     seq_lens_expanded, global_topk_offset)
            if hc_replay_call else None
        )

        dst, dst_base = topk_dst, 0
        if tp_split is not None:
            if _use_aiter_gfx95:
                gather_buf, dst = dsa_indexer_hip.tp_split_topk_rows(
                    tp_split, row_hi - row_lo, self.index_topk, device
                )
            else:
                dst = torch.empty(
                    (row_hi - row_lo, self.index_topk), device=device, dtype=torch.int32
                )
            dst_base = row_lo

        start = row_lo
        while start < row_hi:
            end = min(start + max_rows, row_hi)

            with self._with_real_sm_count():
                if _is_gfx95_supported:
                    logits_chunk = dsa_indexer_hip.ragged_mqa_logits(
                        self, q_fp8[start:end], weights[start:end], kv_fp8,
                        ks[start:end], ke[start:end], metadata,
                        ks_cpu=None if ks_cpu is None else ks_cpu[start:end],
                    )  # fmt: skip
                elif _is_hip:
                    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

                    kv, scale = kv_fp8
                    # clean_logits=False: topk transform handles masking (see above)
                    logits_chunk = fp8_mqa_logits(
                        q_fp8[start:end],
                        kv,
                        scale,
                        weights[start:end],
                        ks[start:end],
                        ke[start:end],
                        clean_logits=False,
                    )
                elif _is_xpu:
                    logits_chunk = sgl_fp8_mqa_logits(
                        q_fp8[start:end],
                        kv_fp8,
                        weights[start:end],
                        ks[start:end],
                        ke[start:end],
                        clean_logits=False,
                    )
                else:
                    logits_chunk = self._mqa_logits(
                        q_fp8[start:end],
                        kv_fp8,
                        weights[start:end],
                        ks[start:end],
                        ke[start:end],
                    )

            if hc_split is not None:
                hc_split.chunk(start, end, logits_chunk)
            lengths_chunk = seq_lens_expanded[start:end]
            self._mask_init_and_local_tokens(logits_chunk, lengths_chunk, ks[start:end])
            if hc_row is not None:
                hc_row.before(logits_chunk, ks[start:end], lengths_chunk, start)
            if hc_kd is not None:
                hc_kd.chunk(logits_chunk, ks[start:end], lengths_chunk, global_topk_offset, start)

            # RAGGED: use global offset; PAGED: construct local cu_seqlens_q per chunk
            if global_topk_offset is not None:
                # RAGGED path
                topk_offset_chunk = global_topk_offset[start:end]
                cu_seqlens_q_chunk = None
                batch_idx_chunk = None
            else:
                # PAGED path: treat each token as a length-1 sequence
                topk_offset_chunk = None
                cu_seqlens_q_chunk = cu_seqlens_q_full[start:end]
                batch_idx_chunk = token_to_batch_idx[start:end]

            raw_topk_chunk = metadata.topk_transform(
                logits_chunk,
                self.index_topk,
                ks=ks[start:end],
                cu_seqlens_q=cu_seqlens_q_chunk,
                ke_offset=lengths_chunk,
                batch_idx_list=batch_idx_chunk,
                topk_indices_offset_override=topk_offset_chunk,
            )
            if hc_row is not None:
                hc_row.after(raw_topk_chunk, start)
            dst[start - dst_base : end - dst_base] = raw_topk_chunk
            del logits_chunk
            start = end

        if split:
            dcp_all_gather_rows_(topk_dst, row_per, row_slot)
            if topk_dst is not topk_result:
                topk_result[:q_offset] = topk_dst[:q_offset]
        if tp_split is not None and _use_aiter_gfx95:
            dsa_indexer_hip.tp_split_gather_topk(
                tp_split, gather_buf, topk_result[:q_offset]
            )
        elif tp_split is not None:
            # Rank order == row order, so the gather rebuilds rows [0, q_offset).
            tp_split.group.all_gatherv(
                dst, sizes=tp_split.rows_per_rank, output=topk_result[:q_offset]
            )
        if hc_row is not None:
            hc_row.finish(topk_result[:q_offset])
        if hc_split is not None:
            hc_split.finish()
        if hc_replay_call:
            _HC_REPLAY.run(self, hc_split, layer_id, HcReplayInput(
                group=tp_split.group, device=device, device_index=device_index, rocm=_is_hip,
                bounds=[0, *itertools.accumulate(tp_split.rows_per_rank)],
                q_offset=q_offset, k_offset=k_offset, row_lo=row_lo, row_hi=row_hi,
                need_chunk=need_chunk, budget_bytes=logits_budget_bytes, max_rows=max_rows,
                cached_budget=(
                    None if self._mqa_logits_budget_bytes.get(device_index) is None
                    else self._mqa_logits_budget_bytes[device_index] * (2 if bf16_logits else 1)
                ),
                reqs=[(int(a), int(b)) for a, b in zip(forward_batch.seq_lens_cpu,
                                                      forward_batch.extend_seq_lens_cpu)],
                q_fp8=q_fp8, weights=weights, kv_fp8=kv_fp8, ks=ks, ke=ke, metadata=metadata,
                seq_lens_expanded=seq_lens_expanded, token_to_batch_idx=token_to_batch_idx,
                global_topk_offset=global_topk_offset, cu_seqlens_q_full=cu_seqlens_q_full,
                dst=dst, topk_result=topk_result, keep_orig=hc_kd,
                real_chunks=[c[:2] for c in hc_split.chunks] if hc_split is not None else None))
        return topk_result

    def _prefill_lite_topk(
        self,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        k_fp8: torch.Tensor,
        k_scale: torch.Tensor,
        ks: torch.Tensor,
        ke: torch.Tensor,
        metadata: DSAIndexerMetadata,
        out: torch.Tensor,
    ) -> None:
        # The indexer always scores the ragged (gathered) index K, so rows of one request share KV tiles;
        # only the emitted indices differ: RAGGED adds the KV offsets, PAGED maps through the page table.
        # topk_indices_offset is set exactly for RAGGED.
        offsets = metadata.attn_metadata.topk_indices_offset
        fp8_indexer_topk(
            q_fp8,
            weights,
            k_fp8,
            k_scale,
            ks,
            ke,
            self.index_topk,
            out_offsets=None if offsets is None else offsets[: out.shape[0]],
            out=out,
        )
        if metadata.topk_transform_method == TopkTransformMethod.PAGED:
            # Through the compact page table (as topk v2 PAGED does): no page_size=1 table needed.
            topk_page_table_transform_(
                out,
                metadata.get_page_table_64(),
                metadata.get_token_to_batch_idx()[: out.shape[0]],
                metadata.attn_metadata.page_size,
            )

    @staticmethod
    def _dcp_gather_index_k(
        layer_id: int,
        metadata: BaseIndexerMetadata,
        block_tables: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        parallel = get_parallel()
        dcp_size, dcp_rank = parallel.attn_dcp_size, parallel.attn_dcp_rank
        local_lens_cpu = get_dcp_lens(seq_lens_cpu, dcp_size, dcp_rank)
        k_fp8, k_scale = get_token_to_kv_pool().get_index_k_scale_buffer(
            layer_id,
            get_dcp_lens(metadata.get_indexer_seq_len(), dcp_size, dcp_rank),
            block_tables,
            int(local_lens_cpu.sum()),
            max(int(local_lens_cpu.max()), 1),
        )
        rows = k_fp8.shape[0]
        k_bytes = k_fp8.view(torch.uint8).view(rows, -1)
        s_bytes = k_scale.view(torch.uint8).view(rows, -1)
        gathered = dcp_gather_request_rows(
            torch.cat([k_bytes, s_bytes], dim=-1), seq_lens_cpu
        )
        k_fp8, k_scale = gathered.split([k_bytes.shape[1], s_bytes.shape[1]], dim=-1)
        return k_fp8.contiguous(), k_scale.contiguous()

    def _indexer_tp_split(
        self, forward_batch: ForwardBatch, q_offset: int
    ) -> Optional[_IndexerTpSplit]:
        # Every input is identical across the group, so all ranks take the same
        # branch and the all-gather cannot diverge.
        if not (_is_cuda or _is_gfx95_supported) or self.tp_split_min_rows is None:
            return None
        if self.dsa_enable_prefill_cp or is_cp_active(forward_batch):
            return None
        # gfx950 breakable-graph replay keeps the capture mode on while this runs eagerly.
        if (get_is_capture_mode() and not _is_gfx95_supported) or (
            torch.cuda.is_current_stream_capturing()
        ):
            return None
        group = get_parallel().attn_tp_group
        tp = group.world_size
        min_rows = max(tp, self.tp_split_min_rows)
        if (
            tp <= 1
            or q_offset < min_rows
            # the top-k gather is all_gatherv, which runs on PyNCCL only; aiter's
            # (dsa_indexer_hip.tp_split_gather_topk) does not need it
            or (
                not _use_aiter_gfx95
                and (group.pynccl_comm is None or not group.pynccl_comm.available)
            )
        ):
            return None
        bounds = self._indexer_tp_split_bounds(
            seq_lens_cpu=forward_batch.seq_lens_cpu,
            extend_lens=forward_batch.extend_seq_lens_cpu,
            q_offset=q_offset,
            tp=tp,
        )
        rank = group.rank_in_group
        print_info_once(
            "DSA indexer: prefill logits/top-k rows split across attn-TP "
            f"(tp={tp}) for extends of at least {min_rows} rows"
        )
        sizes = [hi - lo for lo, hi in zip(bounds[:-1], bounds[1:])]
        return _IndexerTpSplit(group, bounds[rank], bounds[rank + 1], sizes)

    @staticmethod
    def _indexer_tp_split_bounds(
        seq_lens_cpu: torch.Tensor, extend_lens: List[int], q_offset: int, tp: int
    ) -> List[int]:
        # Contiguous row bounds 0 = b_0 < ... < b_tp = q_offset, balanced by each
        # row's KV length (what logits and top-k cost scales with); host-only math.
        seq = seq_lens_cpu.to(torch.int64)
        if (
            len(extend_lens) == seq.numel()
            and sum(extend_lens) == q_offset
            and min(extend_lens) >= 0
        ):
            ext = torch.tensor(extend_lens, dtype=torch.int64)
            row_req_start = torch.repeat_interleave(torch.cumsum(ext, 0) - ext, ext)
            row_pos = torch.arange(q_offset, dtype=torch.int64) - row_req_start
            row_kv = torch.repeat_interleave(seq - ext, ext) + row_pos + 1
            cum = torch.cumsum(row_kv.clamp_(min=1), 0)
            targets = cum[-1] * torch.arange(1, tp, dtype=torch.int64) // tp
            cuts = torch.searchsorted(cum, targets, right=True).tolist()
        else:
            cuts = [q_offset * r // tp for r in range(1, tp)]
        bounds = [0]
        for r, cut in enumerate(cuts, start=1):
            bounds.append(min(max(cut, bounds[-1] + 1), q_offset - (tp - r)))
        bounds.append(q_offset)
        return bounds

    def _forward_cuda_k_only(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        metadata: BaseIndexerMetadata,
        return_indices: bool = True,
        *,
        num_tokens: Optional[int] = None,
        topk_result: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        # Shared by the eager path and the graph DSA split-op dispatch. The two
        # keyword args carry the graph contract and default to the eager behavior:
        #   - num_tokens: slice key/out_cache_loc to the unpadded count (the graph
        #     runs at a static padded shape). None => full (eager) shape.
        #   - topk_result: pre-allocated padded buffer to fill in place (a downstream
        #     captured graph reads it at a fixed address). None => return a fresh,
        #     naturally-sized tensor.
        assert (
            forward_batch.forward_mode.is_extend_without_speculative()
            or forward_batch.forward_mode.is_decode_or_idle()
        )
        x_meta = x[0] if isinstance(x, tuple) else x

        # Fast path: only compute and store k cache, skip all q and weights ops.
        # num_tokens (graph contract) slices to the unpadded count.
        out_cache_loc = None
        if num_tokens is not None:
            assert num_tokens <= forward_batch.out_cache_loc.shape[0]
            out_cache_loc = forward_batch.out_cache_loc[:num_tokens]
        elif not forward_batch.out_cache_loc.is_contiguous():
            forward_batch.out_cache_loc = forward_batch.out_cache_loc.contiguous()

        # Write the same K representation the decode path reads back: the CUDA
        # fused writer when fusion is on, else the unfused path. ROCm has no
        # k-only fused kernel, so it takes the branch below, where _maybe_rotate
        # skips the Hadamard to match the AITER fused writer.
        if _is_cuda and self.use_dsa_indexer_fusion:
            key_raw, _ = self._fused_k_weights(x)
            if num_tokens is not None:
                assert num_tokens <= key_raw.shape[0]
                key_raw = key_raw[:num_tokens]
                positions = positions[:num_tokens]
            self._fused_k_prepare_and_store(
                key_raw,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                out_cache_loc=out_cache_loc,
            )
        else:
            key = self._get_k_bf16(x, positions)
            if num_tokens is not None:
                assert num_tokens <= key.shape[0]
                key = key[:num_tokens]
            self._store_index_k_cache(
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=key,
                act_quant=act_quant,
                out_cache_loc=out_cache_loc,
            )

        # MHA doesn't need topk_indices
        if not return_indices:
            return None

        # MLA: use dummy logits with topk kernel's fast path to generate indices
        # When length <= 2048, naive_topk_cuda directly generates [0,1,...,length-1,-1,...]
        seq_lens_expanded = metadata.get_seqlens_expanded()
        # TODO(dark): replace the stupid transform with 1 kernel launch here
        dummy_logits = torch.zeros(
            seq_lens_expanded.shape[0],
            self.index_topk,
            dtype=torch.float32,
            device=x_meta.device,
        )
        raw_topk_result = metadata.topk_transform(dummy_logits, self.index_topk)
        if topk_result is not None:
            # PCG/BCG: fill the valid prefix of the padded static buffer and
            # leave padded rows at the -1 sentinel.
            topk_result[: raw_topk_result.shape[0]] = raw_topk_result
            return None
        return raw_topk_result

    def _store_index_k_cache(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        key: torch.Tensor,
        *,
        act_quant=None,  # fallback only
        out_cache_loc: Optional[torch.Tensor] = None,
    ) -> None:
        """
        Store DSA indexer K cache for current step.

        Preferred: fused_store_index_k_cache(key, cache, out_cache_loc, page_size)
        Fallback : act_quant(key) + token_to_kv_pool.set_index_k_scale_buffer(...)

        out_cache_loc will default to forward_batch.out_cache_loc if not provided.
        """

        if out_cache_loc is None:
            out_cache_loc = forward_batch.out_cache_loc

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        if hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id):
            return
        self._write_index_k_cache(
            forward_batch, pool, layer_id, key, act_quant, out_cache_loc
        )

    def _write_index_k_cache(
        self,
        forward_batch: ForwardBatch,
        pool: DSATokenToKVPool,
        layer_id: int,
        key: torch.Tensor,
        act_quant,
        out_cache_loc: torch.Tensor,
    ) -> None:
        dcp_size, dcp_rank = _index_k_dcp()
        if (
            _is_cuda
            and (not _is_fp8_fnuz)
            and can_use_dsa_fused_store(
                key.dtype,
                out_cache_loc.dtype,
                pool.index_page_size,
            )
        ):
            # NOTE: wrapper already normalizes shape/contiguity and asserts dtypes.
            if dcp_size > 1:
                buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
                fused_store_index_k_cache(
                    key,
                    buf,
                    out_cache_loc,
                    pool.index_page_size,
                    dcp_size=dcp_size,
                    dcp_rank=dcp_rank,
                )
            else:
                for buf, loc, rows in _index_k_write_targets(
                    pool, layer_id, out_cache_loc
                ):
                    fused_store_index_k_cache(
                        key if rows is None else key.index_select(0, rows),
                        buf,
                        loc,
                        pool.index_page_size,
                    )
            return

        assert dcp_size == 1 or _use_aiter_gfx95, (
            "DSA index-K writes under DCP need the CUDA fused store"
        )

        # Fast path: AITER fused quant + cache store
        # When _use_aiter_preshuffle is True we use the new MFMA 16x16 preshuffle
        # layout (page_size>=16). Otherwise we fall back to the legacy row-major
        # layout with page_size=1; the same kv_cache.view works for both cases
        # because page_size is 1 there.
        if _use_aiter:
            if self.fp4_index_k:
                dsa_indexer_hip.store_fp4_index_k(
                    forward_batch, pool, layer_id, key, dcp_size, dcp_rank
                )
                return
            page_size = pool.index_page_size
            buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
            kv_cache = buf.view(-1, page_size, 132).view(fp8_dtype)
            out_loc = forward_batch.out_cache_loc
            if dcp_size > 1:
                out_loc = dsa_indexer_hip.dcp_local_store_loc(
                    forward_batch, layer_id, out_loc, dcp_size, dcp_rank
                )
            if not out_loc.is_contiguous():
                out_loc = out_loc.contiguous()
            indexer_k_quant_and_cache(
                key,
                kv_cache,
                out_loc,
                self.block_size,
                self.scale_fmt,
                preshuffle=_use_aiter_preshuffle,
            )
            return

        # Fallback: original path
        assert act_quant is not None
        k_fp8, k_scale = act_quant(key, self.block_size, self.scale_fmt)

        if not out_cache_loc.is_contiguous():
            out_cache_loc = out_cache_loc.contiguous()

        pool.set_index_k_scale_buffer(
            layer_id=layer_id,
            loc=out_cache_loc,
            index_k=k_fp8,
            index_k_scale=k_scale,
        )

    def forward_k_only(
        self,
        *,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
    ) -> None:
        """Write the indexer K cache for the batch's tokens without a top-k."""
        # Only CUDA runs the KV-only draft pass (EagleDraftWorker), where
        # forward_cuda quantizes with the Triton kernel.
        from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
        if metadata is None:
            return
        self._forward_cuda_k_only(
            x,
            positions,
            forward_batch,
            layer_id,
            act_quant,
            metadata,
            return_indices=False,
        )

    def forward_native(self, *args, **kwargs):
        # The indexer has no pure-torch reference path; it only runs on
        # platforms with a dedicated forward below.
        raise NotImplementedError("Indexer has no native (pure-torch) path")

    def forward_xpu(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        return self.forward_cuda(
            x, q_lora, positions, forward_batch, layer_id, return_indices
        )

    @property
    def topk_output_width(self):
        return self.index_topk

    def forward_cuda(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
        use_cuda_graph: bool = True,
    ) -> Optional[torch.Tensor]:
        # A padded eager IDLE rank has no real requests and therefore no valid
        # DSA page-table rows to index. Return invalid rows with the physical DP
        # shape so later MLP/EP collectives still agree across ranks.
        x_meta = x[0] if isinstance(x, tuple) else x
        if _skips_eager_idle(forward_batch):
            topk_result = _make_eager_idle_topk_result(
                x_meta, self.index_topk, return_indices
            )
            topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
            return maybe_capture_indexer_topk(layer_id, topk_result)

        if _is_hip and not _is_gfx1250_supported:
            from sglang.kernels.ops.quantization.act_quant_tilelang import act_quant
        elif not _is_npu:
            from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        in_piecewise_or_breakable_cuda_graph = (
            use_cuda_graph and _is_in_piecewise_or_breakable_cuda_graph()
        )

        # In piecewise/breakable CUDA graph mode, metadata is fetched inside
        # custom ops via get_tc_piecewise_forward_context() to prevent Dynamo
        # from guarding on forward_metadata identity, which changes each replay
        # when init_forward_metadata creates a new ForwardMetadata object.
        if not in_piecewise_or_breakable_cuda_graph:
            metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
            if metadata is None:
                return None
        else:
            metadata = None

        enable_dual_stream = (
            self.alt_stream is not None
            and get_is_capture_mode()
            and q_lora.shape[0] > 0
            and q_lora.shape[0] <= DUAL_STREAM_TOKEN_THRESHOLD
        )

        # Determine if should skip topk based on sequence length
        # We can only skip the logits computation if cuda graph is not involved
        skip_logits_computation = False
        if not in_piecewise_or_breakable_cuda_graph:
            skip_logits_computation = self._should_skip_logits_computation(
                forward_batch
            )

        # Optimization: fast path when skipping topk computation
        if skip_logits_computation and (not self.dsa_enable_prefill_cp):
            topk_result = self._forward_cuda_k_only(
                x,
                positions,
                forward_batch,
                layer_id,
                act_quant,
                metadata,
                return_indices,
            )
            topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
            return maybe_capture_indexer_topk(layer_id, topk_result)

        # gfx950 fused decode indexer (4 kernels). Returns None -- and touches
        # nothing -- whenever any part of its gate is false, so the standard path
        # below is reached completely unchanged.
        if self.use_gfx950_fused_indexer:
            fused_topk = self._gfx950_fused_decode(
                x,
                q_lora,
                positions,
                forward_batch,
                layer_id,
                metadata,
                in_piecewise_or_breakable_cuda_graph,
            )
            if fused_topk is not None:
                fused_topk = _broadcast_indexer_topk_from_rank0(
                    fused_topk if return_indices else None
                )
                return maybe_capture_indexer_topk(layer_id, fused_topk)

        # When weights_proj is LoRA-wrapped, use an eager module call so the
        # wrapper owns base+delta and no LoRA kernel runs under torch.compile.
        # Fusion folds weights_proj into wk_weights_proj, so weights_proj is
        # absent then; short-circuit before touching it.
        weights_proj_lora = not self.use_dsa_indexer_fusion and getattr(
            self.weights_proj, "set_lora", False
        )

        if (
            self._aiter_fused_fp8_active(forward_batch)
            and not in_piecewise_or_breakable_cuda_graph
            and not weights_proj_lora
        ):
            q_fp8, weights = self._aiter_fused_fp8_prepare_and_store(
                x, q_lora, positions, forward_batch, layer_id
            )
        elif (
            _is_cuda
            and self.use_dsa_indexer_fusion
            and not in_piecewise_or_breakable_cuda_graph
            and forward_batch.attn_cp_metadata is None
        ) or (
            self._wk_gate_weight is not None
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
            and not in_piecewise_or_breakable_cuda_graph
            and not weights_proj_lora
            and isinstance(x, torch.Tensor)
            and not is_cp_active(forward_batch)
        ):
            q_fp8, weights = self._fused_q_prepare_and_store(
                x, q_lora, positions, forward_batch, layer_id, act_quant
            )
        elif self.rocm_nope_prologue is not None and self.rocm_nope_prologue.applies(
            x, forward_batch, in_piecewise_or_breakable_cuda_graph, weights_proj_lora
        ):
            q_fp8, weights = self.rocm_nope_prologue.forward(
                self, x, q_lora, forward_batch, layer_id, act_quant
            )
        elif is_graph_dsa_split_op_surface(forward_batch):
            # Prefill under PCG/BCG (including CP) runs the whole indexer as one eager,
            # fusion-aware split op instead of capturing it piecemeal.
            if weights_proj_lora:
                raise RuntimeError(GRAPH_WEIGHTS_PROJ_LORA_ERROR)
            if return_indices:
                topk_result = torch.full(
                    (x_meta.shape[0], self.index_topk),
                    -1,
                    device=x_meta.device,
                    dtype=torch.int32,
                )
            else:
                topk_result = torch.empty(
                    (0, self.index_topk), device=x_meta.device, dtype=torch.int32
                )
            graph_dispatch_fn = (
                bcg_dsa_indexer_prefill_split
                if is_in_breakable_cuda_graph()
                else pcg_dsa_indexer_prefill_split
            )
            # ROCm aiter fused RMSNorm+quant hands over (x, x_s[, x_bf16]).
            x_parts = x if isinstance(x, tuple) else (x,)
            graph_dispatch_fn(
                layer_id=layer_id,
                x=x_parts[0],
                q_lora=q_lora,
                positions=positions,
                topk_result=topk_result,
                x_s=x_parts[1] if len(x_parts) > 1 else None,
                x_bf16=x_parts[2] if len(x_parts) > 2 else None,
            )
            result = _broadcast_indexer_topk_from_rank0(
                topk_result if return_indices else None
            )
            return maybe_capture_indexer_topk(layer_id, result)

        elif (
            self.fp4_index_k
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            q_fp8, weights = dsa_indexer_hip.fp4_prefill(
                self,
                x,
                q_lora,
                positions,
                enable_dual_stream,
                forward_batch,
                layer_id,
                act_quant,
            )
        elif enable_dual_stream and forward_batch.forward_mode.is_decode_or_idle():
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            if not self.use_dsa_indexer_fusion:
                if weights_proj_lora:
                    weights = self.weights_proj(x)[0].float() * self.n_heads**-0.5
                else:
                    weights = self._project_and_scale_head_gates(x)
            query, key, weights_raw = self._get_q_k_bf16(
                q_lora, x, positions, enable_dual_stream, forward_batch=forward_batch
            )
            q_fp8, q_scale = self._quantize_query(query, act_quant)
            with torch.cuda.stream(self.alt_stream):
                self._store_index_k_cache(
                    forward_batch=forward_batch,
                    layer_id=layer_id,
                    key=key,
                    act_quant=act_quant,
                )
            current_stream.wait_stream(self.alt_stream)
            if self.use_dsa_indexer_fusion:
                weights = self._scale_head_gates(weights_raw, q_scale)
            else:
                weights = self._apply_q_scale_and_softmax_scale(weights, q_scale)
        else:
            query, key, weights_raw = self._get_q_k_bf16(
                q_lora,
                x,
                positions,
                enable_dual_stream,
                forward_batch=forward_batch,
            )

            if enable_dual_stream:
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)

                q_fp8, q_scale = self._quantize_query(query, act_quant)
                with torch.cuda.stream(self.alt_stream):
                    self._store_index_k_cache(
                        forward_batch=forward_batch,
                        layer_id=layer_id,
                        key=key,
                        act_quant=act_quant,
                    )
                current_stream.wait_stream(self.alt_stream)
            elif not in_piecewise_or_breakable_cuda_graph:
                q_fp8, q_scale = self._quantize_query(query, act_quant)
                self._store_index_k_cache(
                    forward_batch=forward_batch,
                    layer_id=layer_id,
                    key=key,
                    act_quant=act_quant,
                )
            else:
                # Graph paths not handled by the full DSA indexer split op
                # still need q_fp8 for paged topk and q_scale for
                # logits_head_gate_graph. K-cache storage is handled by the
                # full graph split path when prefill requires it.
                q_fp8, q_scale = self._quantize_query(query, act_quant)

            # aiter (ROCm gfx95): the 3-tuple (fp8, scale, bf16) from
            # fused_rms_fp8_group_quant is passed directly to _get_logits_head_gate,
            # which extracts the bf16 tensor via _project_head_gates,
            # completely skipping the FP8 dequantization path below.
            if (
                _use_aiter
                and _is_gfx95_supported
                and isinstance(x, tuple)
                and len(x) == 3
            ):
                x_for_gate = x
            elif isinstance(x, tuple):
                assert len(x) in (
                    2,
                    3,
                ), "For tuple input, only (x, x_s) or (x, x_s, y) formats are accepted"
                x_q, x_s = x[0], x[1]
                if (
                    x_s is not None
                    and x_q.dim() == 2
                    and x_s.dim() == 2
                    and x_q.shape[0] == x_s.shape[0]
                ):
                    m, n = x_q.shape
                    ng = x_s.shape[1]
                    if ng > 0 and n % ng == 0:
                        group = n // ng
                        x_for_gate = (
                            x_q.to(torch.float32)
                            .view(m, ng, group)
                            .mul_(x_s.to(torch.float32).unsqueeze(-1))
                            .view(m, n)
                            .to(torch.bfloat16)
                        )
                    else:
                        x_for_gate = x_q.to(torch.bfloat16)
                else:
                    x_for_gate = x_q.to(torch.bfloat16)
            else:
                x_for_gate = x

            if in_piecewise_or_breakable_cuda_graph:
                if self.use_dsa_indexer_fusion:
                    weights = (
                        scale_head_gate_graph(
                            weights_raw,
                            self.n_heads**-0.5,
                            self.softmax_scale,
                            q_scale,
                        )
                        if _is_cuda
                        else self._scale_head_gates(weights_raw, q_scale)
                    )
                else:
                    if weights_proj_lora:
                        raise RuntimeError(GRAPH_WEIGHTS_PROJ_LORA_ERROR)
                    weights = logits_head_gate_graph(
                        x_for_gate,
                        self.weights_proj.weight,
                        self.n_heads**-0.5,
                        self.softmax_scale,
                        q_scale,
                    )
            elif self.use_dsa_indexer_fusion:
                weights = self._scale_head_gates(weights_raw, q_scale)
            elif weights_proj_lora:
                weights = self.weights_proj(x_for_gate)[0].float() * self.n_heads**-0.5
                weights = self._apply_q_scale_and_softmax_scale(weights, q_scale)
            else:
                weights = self._get_logits_head_gate(x_for_gate, q_scale)

        if _is_cuda or _is_hip or _is_xpu:
            # In piecewise/breakable CUDA graph, any access to seq_lens_cpu
            # creates a Dynamo shape guard. These graph modes never have empty
            # batches.
            if not in_piecewise_or_breakable_cuda_graph:
                if forward_batch.seq_lens.numel() == 0:
                    # this seems b/c max-pad, no worries?
                    # if x.shape[0] != 0:
                    #     print(
                    #         "HACK: seq_lens empty but x not empty, hackily return all-invalid topk_result"
                    #     )
                    topk_result = torch.full(
                        (x_meta.shape[0], self.index_topk),
                        -1,
                        dtype=torch.int,
                        device=x_meta.device,
                    )
                    topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
                    return maybe_capture_indexer_topk(layer_id, topk_result)

            if (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            ):
                topk_result = self._get_topk_paged(
                    forward_batch, layer_id, q_fp8, weights, metadata
                )
            else:
                # In-graph (PCG/BCG) non-CP prefill is handled earlier by the
                # graph DSA split-op dispatch, so only the eager path reaches
                # here.
                assert not in_piecewise_or_breakable_cuda_graph, (
                    "Internal error: in-graph DSA prefill must go through the "
                    "graph DSA split-op dispatch"
                )
                topk_result = self._get_topk_ragged(
                    forward_batch,
                    layer_id,
                    q_fp8,
                    weights,
                    metadata,
                )
        else:
            raise NotImplementedError("DSA indexer only supports CUDA, HIP, and NPU")
        topk_result = _broadcast_indexer_topk_from_rank0(topk_result)
        return maybe_capture_indexer_topk(layer_id, topk_result)
