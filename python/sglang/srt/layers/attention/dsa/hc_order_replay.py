"""hc INF-958: replay one target row of a Prims-TS prefill attention call with another key order.

Diagnostic, off unless SGLANG_HC_TOPK_ORDER_REPLAY=1 together with
SGLANG_HC_TOPK_COMPARE_DIR and SGLANG_HC_TOPK_ROW_MIN_LEN. The indexer (dsa_indexer.py)
leaves the keys it chose for the target row in link(); the attention call of the same
layer then reads <DIR>/order-arm.json (written by the reader), and if it holds an order
for the same keys, calls the kernel again with only that row's key order changed and
writes one `order_replay` line with the bitwise comparison. Nothing here raises into
the forward, and the tensors handed back to the request are bit-identical to the
original call's.

Reference arm (INF-958 A/B): <DIR>/order-ref-arm.json, written by the reader before the first
request (A), makes the attention call of the arm's `qpos` keep, per rank, the target row's
output, LSE and a fingerprint of its inputs (query row, the KV bytes of its keys by logical
key, scale) in <DIR>/order-ref/, and write one `order_ref` line. The later `order_replay` of
the second request (B) compares its original output, and its replay in A's order, with A's.
Only the call whose target row has the arm's `qpos` is taken: a request computed in chunks
leaves its earlier chunks alone (the indexer only targets each request's last row of a
chunk, so `seq_len == qpos + 1` holds for every target).
"""

from __future__ import annotations

import collections
import hashlib
import json
import logging
import os
import struct
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

ORDER_REPLAY_ENV = "SGLANG_HC_TOPK_ORDER_REPLAY"
ARM_FILE = "order-arm.json"
ARM_VERSION = 1
REF_ARM_FILE = "order-ref-arm.json"
REF_DIR = "order-ref"

# Read once at import: this module is a no-op unless all three variables are set.
ENABLED: bool = (
    os.environ.get(ORDER_REPLAY_ENV) == "1"
    and bool(os.environ.get("SGLANG_HC_TOPK_COMPARE_DIR"))
    and bool(os.environ.get("SGLANG_HC_TOPK_ROW_MIN_LEN"))
)

LINE_KEYS = (
    "forward_seq", "layer", "rid", "row", "qpos", "input_sha256", "arm_rid", "arm_label",
    "status", "reason", "field", "path", "rows", "heads", "width", "lengths_r",
    "order_diff_positions", "first_order_diff", "dup_keys", "pad_positions", "coord_ok",
    "base_row_mismatch", "base_other_rows_mismatch", "base_repeats", "row_same",
    "out_mismatch", "out_max_abs", "out_first", "lse_mismatch", "lse_max_abs", "lse_first",
    "cand_other_rows_mismatch", "restored", "error",
    "ab_ref", "ab_ref_file", "ab_q_same", "ab_kv_same", "ab_kv_first_key", "ab_scale_same",
    "ab_config_diff", "ab_orig", "ab_cand",
)
REF_LINE_KEYS = (
    "forward_seq", "layer", "rid", "row", "qpos", "input_sha256", "arm_label", "status", "reason",
    "error", "path", "file", "out_sha", "lse_sha", "q_sha", "kv_sha", "scale_sha", "config",
)
BASE_REPEATS = 2


class Target:
    """One request's target row of the indexer call, as the attention call needs it."""

    __slots__ = ("rid", "row", "qpos", "input_sha256", "order", "unlinked", "raw_offset",
                 "extend_prefix_len", "extend_len")

    def __init__(self, rid, row: int, qpos: int, input_sha256: Optional[str],
                 order: Optional[List[int]], unlinked: Optional[str] = None, raw_offset: int = 0,
                 extend_prefix_len: Optional[int] = None, extend_len: Optional[int] = None):
        self.rid, self.row, self.qpos, self.input_sha256 = rid, row, qpos, input_sha256
        self.order, self.unlinked = order, unlinked
        self.extend_prefix_len, self.extend_len = extend_prefix_len, extend_len
        # What the indexer's result holds beyond request positions: 0 for the unfused top-k,
        # the row's topk_indices_offset for the fused one. A position p >= 0 is p + raw_offset there.
        self.raw_offset = raw_offset


class Link:
    """What the indexer of one forward's target layer hands to the attention of that layer."""

    __slots__ = ("rec", "seq", "layer", "index_topk", "targets")

    def __init__(self, rec, seq: int, layer: int, index_topk: Optional[int], targets: List[Target]):
        self.rec, self.seq, self.layer, self.index_topk, self.targets = rec, seq, layer, index_topk, targets


_link: Optional[Link] = None
_done = False  # the order arm's replay has happened
_ref_done = False  # the reference arm's capture has happened
_ref_state: Optional[Dict[str, Any]] = None  # what this process kept of it, whatever its status


def set_link(link: Optional[Link]) -> None:
    global _link
    _link = link


def take(layer_id: int) -> Optional[Link]:
    """The link of this layer's attention call (consumed), or None. Every call of the
    link's layer consumes it, so a later decode call never sees a stale one."""
    global _link
    link = _link
    if link is None or link.layer != layer_id:
        return None
    _link = None
    return link


def reset_for_test() -> None:
    global _link, _done, _ref_done, _ref_state
    _link, _done, _ref_done, _ref_state = None, False, False, None


class Ctx:
    """What the attention call knows. All tensors are the call's own, not copies."""

    def __init__(self, *, path: str, unsupported: Optional[str], topk_indices: Optional[torch.Tensor],
                 rebuild: Callable[[torch.Tensor], Tuple[torch.Tensor, Optional[torch.Tensor]]],
                 forward: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
                 page_table: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
                 clamp_width: Optional[int] = None, q: Optional[torch.Tensor] = None,
                 kv_cache: Optional[torch.Tensor] = None, k_scale: Optional[float] = None,
                 sm_scale: Optional[float] = None, plan: Optional[Any] = None,
                 visible: Optional[Callable[[], List[int]]] = None):
        # visible() -> the number of keys each row of the call can see (position + 1); hc_addr_sort only.
        self.visible = visible
        self.path, self.unsupported, self.topk_indices = path, unsupported, topk_indices
        # What the kernel reads, for the input fingerprint (None where the caller has no such thing).
        self.q, self.kv_cache, self.k_scale, self.sm_scale, self.plan = q, kv_cache, k_scale, sm_scale, plan
        self.rebuild, self.forward = rebuild, forward
        self.page_table, self.lengths, self.out, self.lse = page_table, lengths, out, lse
        self.clamp_width = clamp_width


def _read_json(directory: str, name: str, fields: tuple) -> Tuple[Optional[dict], Optional[str]]:
    """(arm, None), (None, None) when there is no such file, or (None, error)."""
    path = os.path.join(directory, name)
    if not os.path.exists(path):
        return None, None
    try:
        with open(path, "r", encoding="utf-8") as f:
            arm = json.load(f)
        if not isinstance(arm, dict) or arm.get("version") != ARM_VERSION:
            return None, f"version {arm.get('version') if isinstance(arm, dict) else None!r} is not {ARM_VERSION}"
        for k, kind in fields:
            if not isinstance(arm.get(k), kind) or isinstance(arm.get(k), bool):
                return None, f"{k} missing or not {kind.__name__}"
        return arm, None
    except Exception as exc:
        return None, repr(exc)


def _read_arm(directory: str) -> Tuple[Optional[dict], Optional[str]]:
    arm, err = _read_json(directory, ARM_FILE, (
        ("set", str), ("idx", int), ("label", str), ("rid", str), ("input_sha256", str),
        ("layer", int), ("qpos", int), ("index_topk", int), ("order_logical", list)))
    if arm is not None and not all(isinstance(x, int) and not isinstance(x, bool) for x in arm["order_logical"]):
        return None, "order_logical holds a non-integer"
    return arm, err


def _read_ref_arm(directory: str) -> Tuple[Optional[dict], Optional[str]]:
    arm, err = _read_json(directory, REF_ARM_FILE, (
        ("set", str), ("idx", int), ("label", str), ("layer", int), ("qpos", int), ("seq_len", int)))
    if arm is not None and arm["seq_len"] != arm["qpos"] + 1:
        return None, f"seq_len {arm['seq_len']} is not qpos + 1 = {arm['qpos'] + 1}"
    return arm, err


def _bits(x: torch.Tensor) -> torch.Tensor:
    """The tensor's bytes as integers, so NaN and -0.0 compare as bits."""
    return x.contiguous().view({2: torch.int16, 4: torch.int32}[x.element_size()])


def _diff_bits(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return _bits(a) != _bits(b)


def _first(mask: torch.Tensor) -> Optional[Tuple[int, ...]]:
    nz = mask.nonzero()
    return tuple(int(i) for i in nz[0]) if nz.shape[0] else None


def _order_facts(here: List[int], arm: List[int]) -> Dict[str, Any]:
    diff = [i for i, (a, b) in enumerate(zip(here, arm)) if a != b]
    counts = collections.Counter(x for x in here if x != -1)
    pads = [i for i, x in enumerate(here) if x == -1]
    return {
        "order_diff_positions": len(diff) if len(here) == len(arm) else None,
        "first_order_diff": diff[0] if diff else None,
        "dup_keys": sum(1 for c in counts.values() if c > 1),
        "pad_positions": {"count": len(pads), "first": pads[0] if pads else None},
    }


def _check_input(link: Link, t: Target, arm: dict) -> Optional[Tuple[str, str]]:
    """The first way the arm and this request differ, as (field, 'arm=… here=…')."""
    here, theirs = t.order, arm["order_logical"]
    pairs = (
        ("input_sha256", arm["input_sha256"], t.input_sha256),
        ("layer", arm["layer"], link.layer),
        ("index_topk", arm["index_topk"], link.index_topk),
        ("length", len(theirs), len(here)),
    )
    for field, a, b in pairs:
        if a != b:
            return field, f"arm={a} here={b}"
    pad_a = [i for i, x in enumerate(theirs) if x == -1]
    pad_b = [i for i, x in enumerate(here) if x == -1]
    if pad_a != pad_b:
        return "pad_positions", f"arm={pad_a[:4]}({len(pad_a)}) here={pad_b[:4]}({len(pad_b)})"
    ca = collections.Counter(x for x in theirs if x != -1)
    cb = collections.Counter(x for x in here if x != -1)
    if ca != cb:
        only_a, only_b = sorted((ca - cb).keys())[:4], sorted((cb - ca).keys())[:4]
        return "multiset", f"arm_only={only_a} here_only={only_b}"
    return None


def _as_row(order: List[int], like: torch.Tensor, raw_offset: int) -> torch.Tensor:
    """The order in the coordinates the call's top-k tensor holds."""
    return torch.tensor([x + raw_offset if x >= 0 else x for x in order], dtype=like.dtype, device=like.device)


def _targets_at(link: Link, qpos: int) -> List[Target]:
    return [t for t in link.targets if t.qpos == qpos]


def _pick(link: Link, arm: Optional[dict]) -> Optional[Target]:
    """The target this arm is about, or None when this call has none (a chunk of the request
    that does not end at the arm's qpos); an unreadable arm takes the first target."""
    if arm is None:
        return link.targets[0]
    at = _targets_at(link, arm["qpos"])
    for t in at:
        if t.input_sha256 == arm["input_sha256"]:
            return t
    return at[0] if at else None


def run_after_call(link: Link, ctx: Ctx) -> None:
    """Called by the attention call right after the original kernel call. Never raises."""
    if not link.targets:
        return
    if not _ref_done:
        _ref_step(link, ctx)
    if not _done:
        _replay_step(link, ctx)


def _replay_step(link: Link, ctx: Ctx) -> None:
    global _done
    rec = link.rec
    try:
        arm, arm_error = _read_arm(rec.directory)
    except Exception as exc:
        arm, arm_error = None, repr(exc)
    if arm is None and arm_error is None:
        return  # no arm: not our call, and no later call is spared
    t = _pick(link, arm)
    if t is None:
        return  # an earlier chunk of the arm's request: the arm is not spent
    _done = True
    line: Dict[str, Any] = {k: None for k in LINE_KEYS}
    line.update(
        kind="order_replay", t=rec._now(), forward_seq=link.seq, layer=link.layer, rid=t.rid,
        row=t.row, qpos=t.qpos, input_sha256=t.input_sha256, path=ctx.path,
        rows=int(ctx.page_table.shape[0]), heads=int(ctx.out.shape[1]) if ctx.out.dim() > 1 else None,
        width=int(ctx.page_table.shape[1]), base_repeats=BASE_REPEATS,
    )
    if arm is not None:
        line.update(arm_rid=arm["rid"], arm_label=arm["label"])
    try:
        _replay(line, t, arm, arm_error, link, ctx)
    except Exception as exc:
        line.update(status="error", error=repr(exc))
        logger.warning("%s: replay failed: %r", ORDER_REPLAY_ENV, exc)
    rec._write(line)


def _replay(line: dict, t: Target, arm: Optional[dict], arm_error: Optional[str], link: Link, ctx: Ctx) -> None:
    if arm is None:
        line.update(status="invalid_arm", error=arm_error)
        return
    if ctx.unsupported is not None:
        line.update(status="unsupported", reason=ctx.unsupported)
        return
    if t.unlinked is not None and t.unlinked.startswith("unsupported:"):
        line.update(status="unsupported", reason=t.unlinked[len("unsupported:"):].strip())
        return
    if t.unlinked is not None or t.order is None:
        line.update(status="unlinked", reason=t.unlinked or "no logical order of the target row")
        return
    mismatch = _check_input(link, t, arm)
    line.update(_order_facts(t.order, arm["order_logical"]))
    if mismatch is not None:
        line.update(status="input_mismatch", field=mismatch[0], reason=mismatch[1])
        return
    if t.order == arm["order_logical"]:
        line.update(status="order_same")
        _ab_begin(line, t, link, ctx, ctx.out, ctx.lse, check_coords=True)
        return

    if not _check_actual(line, t, ctx):
        return
    r, topk, lengths_r = t.row, ctx.topk_indices, int(ctx.lengths[t.row])
    cand_pt, cand_len = ctx.rebuild(_with_row(topk, r, _as_row(arm["order_logical"], topk, t.raw_offset)))
    cand_lengths = ctx.lengths
    if cand_len is not None:
        cand_lengths = ctx.lengths.clone()
        cand_lengths[r] = _clamped(cand_len, ctx)[r]
        if int(cand_lengths[r]) != lengths_r:
            line.update(status="coord_mismatch", coord_ok=False,
                        reason=f"candidate lengths_r={int(cand_lengths[r])} actual={lengths_r}")
            return
    line["coord_ok"] = True
    cand_row = cand_pt[r].clone()
    del cand_pt

    out_srv, lse_srv = ctx.out.clone(), ctx.lse.clone()
    ref = _ab_begin(line, t, link, ctx, out_srv, lse_srv, check_coords=False)
    restored = False
    try:
        for n in range(1, BASE_REPEATS + 1):
            out_b, lse_b = ctx.forward(ctx.page_table, ctx.lengths)
            d_out, d_lse = _diff_bits(out_b, out_srv), _diff_bits(lse_b, lse_srv)
            if bool(d_out.any()) or bool(d_lse.any()):
                row_bad = int(d_out[r].sum())
                others = int(d_out.sum()) - row_bad + int(d_lse.sum()) - int(d_lse[r].sum())
                line.update(status="base_mismatch", base_row_mismatch=row_bad,
                            base_other_rows_mismatch=others,
                            reason=f"replay {n} of {BASE_REPEATS}; lse mismatch in the target row {int(d_lse[r].sum())}")
                return
        line.update(base_row_mismatch=0, base_other_rows_mismatch=0)
        pt = ctx.page_table.clone()
        pt[r] = cand_row
        out_c, lse_c = ctx.forward(pt, cand_lengths)
        d_out = _diff_bits(out_c, out_srv)
        d_lse = _diff_bits(lse_c, lse_srv)
        line["cand_other_rows_mismatch"] = int(d_out.sum()) - int(d_out[r].sum()) + int(d_lse.sum()) - int(d_lse[r].sum())
        line.update(_compare_row(out_c[r], out_srv[r], lse_c[r], lse_srv[r]))
        line["status"] = "compared"
        _ab_cand(line, ref, out_c[r], lse_c[r])
    finally:
        restored = _restore(ctx, out_srv, lse_srv)
        line["restored"] = restored


def _check_actual(line: dict, t: Target, ctx: Ctx) -> bool:
    """This request's own order must rebuild the call's actual row. False sets the line's status."""
    r = t.row
    topk = ctx.topk_indices
    if topk is None or not 0 <= r < topk.shape[0] or r >= ctx.page_table.shape[0]:
        line.update(status="unsupported", reason=f"row {r} is outside the call's rows")
        return False
    actual_pt, actual_len = ctx.rebuild(_with_row(topk, r, _as_row(t.order, topk, t.raw_offset)))
    actual_row = actual_pt[r]
    same = actual_row.shape == ctx.page_table[r].shape and bool((actual_row == ctx.page_table[r]).all())
    lengths_r = int(ctx.lengths[r])
    line["lengths_r"] = lengths_r
    if same and actual_len is not None:
        same = int(_clamped(actual_len, ctx)[r]) == lengths_r
    if not same:
        pos = _first(actual_row != ctx.page_table[r]) if actual_row.shape == ctx.page_table[r].shape else None
        line.update(status="coord_mismatch", coord_ok=False,
                    reason=f"pos={pos[0] if pos else None} rebuilt={actual_row[pos[0]].item() if pos else None} "
                           f"actual={ctx.page_table[r][pos[0]].item() if pos else None} lengths_r={lengths_r}")
        return False
    return True


def _compare_row(out_c, out_s, lse_c, lse_s) -> Dict[str, Any]:
    d_out, d_lse = _diff_bits(out_c, out_s), _diff_bits(lse_c, lse_s)
    out_first = _first(d_out)
    lse_first = _first(d_lse)
    out_abs = (out_c.float() - out_s.float()).abs()
    lse_abs = (lse_c.float() - lse_s.float()).abs()
    n_out, n_lse = int(d_out.sum()), int(d_lse.sum())
    return {
        "out_mismatch": n_out,
        "out_max_abs": float(out_abs.nan_to_num(nan=float("inf")).max()) if out_abs.numel() else 0.0,
        "out_first": None if out_first is None else [
            out_first[0], out_first[1], out_s[out_first].item(), out_c[out_first].item()],
        "lse_mismatch": n_lse,
        "lse_max_abs": float(lse_abs.nan_to_num(nan=float("inf")).max()) if lse_abs.numel() else 0.0,
        "lse_first": None if lse_first is None else [lse_first[0], lse_s[lse_first].item(), lse_c[lse_first].item()],
        "row_same": n_out == 0 and n_lse == 0,
    }


def _restore(ctx: Ctx, out_srv: torch.Tensor, lse_srv: torch.Tensor) -> bool:
    """Writes the original values back into the tensors the request gets, if a replay changed them."""
    try:
        changed = bool(_diff_bits(ctx.out, out_srv).any()) or bool(_diff_bits(ctx.lse, lse_srv).any())
    except Exception:  # no memory for the comparison: write the values back whatever they are
        changed = True
    if changed:
        ctx.out.copy_(out_srv)
        ctx.lse.copy_(lse_srv)
    return changed


def _with_row(topk: torch.Tensor, r: int, row: torch.Tensor) -> torch.Tensor:
    c = topk.clone()
    c[r] = row
    return c


def _clamped(lengths: torch.Tensor, ctx: Ctx) -> torch.Tensor:
    return lengths if ctx.clamp_width is None else torch.clamp(lengths[: ctx.page_table.shape[0]], max=ctx.clamp_width)


# --- reference capture (A) and its comparison with B ---

def _rank_of(rec) -> str:
    """The rank in the name of this process's files, as the recorder names its own."""
    try:
        info = rec._rank_info()
        for k in ("global_rank", "tp_rank"):
            if info.get(k) is not None:
                return str(info[k])
    except Exception:
        pass
    return "x"


def _ref_step(link: Link, ctx: Ctx) -> None:
    """Keeps the arm's target row of the original call. Never raises."""
    global _ref_done, _ref_state
    rec = link.rec
    try:
        arm, arm_error = _read_ref_arm(rec.directory)
    except Exception as exc:
        arm, arm_error = None, repr(exc)
    if arm is None and arm_error is None:
        return
    if arm is not None:
        at = _targets_at(link, arm["qpos"]) if arm["layer"] == link.layer else []
        if not at:
            return  # not the arm's call (another layer, or an earlier chunk): the arm is not spent
        t = at[0]
    else:
        t = link.targets[0]
    _ref_done = True
    line: Dict[str, Any] = {k: None for k in REF_LINE_KEYS}
    line.update(kind="order_ref", t=rec._now(), forward_seq=link.seq, layer=link.layer, rid=t.rid,
                row=t.row, qpos=t.qpos, input_sha256=t.input_sha256, path=ctx.path,
                arm_label=arm["label"] if arm is not None else None)
    data = None
    try:
        data = _capture(line, t, arm, arm_error, link, ctx)
    except Exception as exc:
        line.update(status="error", error=repr(exc))
        logger.warning("%s: reference capture failed: %r", ORDER_REPLAY_ENV, exc)
    _ref_state = {"status": line["status"], "rid": t.rid, "file": line["file"], "data": data}
    rec._write(line)


def _capture(line: dict, t: Target, arm: Optional[dict], arm_error: Optional[str], link: Link,
             ctx: Ctx) -> Optional[dict]:
    if arm is None:
        line.update(status="invalid_arm", error=arm_error)
        return None
    if ctx.unsupported is not None:
        line.update(status="unsupported", reason=ctx.unsupported)
        return None
    if ctx.path not in ("sharded_dcp", "single"):
        line.update(status="unsupported", reason=f"path {ctx.path}")
        return None
    if t.unlinked is not None and t.unlinked.startswith("unsupported:"):
        line.update(status="unsupported", reason=t.unlinked[len("unsupported:"):].strip())
        return None
    if t.unlinked is not None or t.order is None:
        line.update(status="unlinked", reason=t.unlinked or "no logical order of the target row")
        return None
    probe: Dict[str, Any] = {}
    if not _check_actual(probe, t, ctx):
        line.update(status=probe["status"], reason=probe.get("reason"))
        return None
    fp = _fingerprint(t, link, ctx)
    r = t.row
    out_row, lse_row = ctx.out[r].detach().clone().cpu(), ctx.lse[r].detach().clone().cpu()
    directory = os.path.join(link.rec.directory, REF_DIR)
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"rank{_rank_of(link.rec)}-pid{os.getpid()}.pt")
    tmp = path + ".tmp"
    torch.save({
        "out_row": out_row, "lse_row": lse_row, "order": list(t.order),
        "key_digest": torch.tensor(fp["key_digest"], dtype=torch.int64),
        "keys": torch.tensor(fp["keys"], dtype=torch.int64), "pad_positions": fp["pad_positions"],
        "q_sha": fp["q_sha"], "kv_sha": fp["kv_sha"], "scale_sha": fp["scale_sha"], "config": fp["config"],
    }, tmp)
    os.replace(tmp, path)
    line.update(status="captured", file=path, out_sha=_sha(out_row), lse_sha=_sha(lse_row),
                q_sha=fp["q_sha"], kv_sha=fp["kv_sha"], scale_sha=fp["scale_sha"], config=fp["config"])
    return {"out_row": out_row, "lse_row": lse_row, **fp}


def _sha(x: torch.Tensor) -> str:
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _fingerprint(t: Target, link: Link, ctx: Ctx) -> Dict[str, Any]:
    """What the kernel read for the target row: the query row, the KV bytes of the row's keys in
    logical-key order (a key's slot does not matter, its bytes do), the scales, and the call's shape."""
    if ctx.q is None or ctx.kv_cache is None:
        raise ValueError("the call hands over no query or KV cache")
    r = t.row
    order = t.order
    pt_row = ctx.page_table[r].cpu().tolist()
    lengths_r = int(ctx.lengths[r])
    width = len(pt_row)
    # Position i of the order is the slot pt_row[i] (the transform is elementwise); -1 is a hole.
    valid = sorted((order[i], i) for i in range(min(len(order), width, lengths_r))
                   if order[i] != -1 and pt_row[i] >= 0)
    keys = [k for k, _ in valid]
    coords = [pt_row[i] for _, i in valid]
    head_dim = int(ctx.q.shape[-1])
    kv_rows = ctx.kv_cache.view(torch.float8_e4m3fn).view(-1, head_dim)
    if coords and (min(coords) < 0 or max(coords) >= kv_rows.shape[0]):
        raise ValueError(f"slot {max(coords)} is outside the KV cache's {kv_rows.shape[0]} rows")
    idx = torch.tensor(coords, dtype=torch.long, device=kv_rows.device)
    kv_bytes = kv_rows[idx].view(torch.uint8).cpu().numpy() if coords else torch.zeros(0, head_dim, dtype=torch.uint8).numpy()
    digests = [int.from_bytes(hashlib.sha256(kv_bytes[j].tobytes()).digest()[:8], "big", signed=True)
               for j in range(kv_bytes.shape[0])]
    q_row = ctx.q[r]
    pads = [i for i, x in enumerate(order) if x == -1]
    counts = collections.Counter(keys)
    q_stride = list(ctx.q.stride())
    config = {
        "path": ctx.path, "rows": int(ctx.page_table.shape[0]), "row": r,
        "heads": int(ctx.out.shape[1]) if ctx.out.dim() > 1 else None, "width": width,
        "lengths_r": lengths_r, "valid_keys": len(keys), "pad_count": len(pads),
        "pad_first": pads[0] if pads else None,
        "dup_keys": sum(1 for c in counts.values() if c > 1),
        "extend_prefix_len": t.extend_prefix_len, "extend_len": t.extend_len,
        "q_dtype": str(ctx.q.dtype), "q_row_shape": list(q_row.shape), "q_stride": q_stride,
        "kv_dtype": str(ctx.kv_cache.dtype), "kv_row_bytes": head_dim, "kv_stride": list(kv_rows.stride()),
        "k_scale_dtype": type(ctx.k_scale).__name__, "k_scale_shape": None,
        "plan": list(ctx.plan) if ctx.plan is not None else None,
        "clamp_width": ctx.clamp_width, "index_topk": link.index_topk, "layer": link.layer, "qpos": t.qpos,
    }
    scale = struct.pack("<d", float(ctx.k_scale)) if ctx.k_scale is not None else b""
    sm = float(ctx.sm_scale).hex().encode() if ctx.sm_scale is not None else b""
    return {
        "q_sha": _sha(q_row.detach().contiguous().cpu()),
        "kv_sha": hashlib.sha256(kv_bytes.tobytes()).hexdigest(),
        "scale_sha": hashlib.sha256(scale + sm).hexdigest(),
        "key_digest": digests, "keys": keys, "pad_positions": pads, "config": config,
    }


def _find_ref(rec, arm: dict) -> Tuple[str, Optional[str], Optional[dict]]:
    """(ab_ref, file, kept data): the reference this process holds for the arm's request."""
    state = _ref_state
    if state is None:
        pattern = f"rank{_rank_of(rec)}-pid"
        try:
            others = sorted(f for f in os.listdir(os.path.join(rec.directory, REF_DIR))
                            if f.startswith(pattern) and f.endswith(".pt"))
        except OSError:
            others = []
        return ("other_pid", os.path.join(rec.directory, REF_DIR, others[0]), None) if others else ("none", None, None)
    if state["status"] != "captured":
        return f"ref_failed:{state['status']}", state["file"], None
    if state["rid"] != arm["rid"]:
        return "rid_mismatch", state["file"], None
    return "found", state["file"], state["data"]


def _ab_begin(line: dict, t: Target, link: Link, ctx: Ctx, out_orig: torch.Tensor, lse_orig: torch.Tensor,
              check_coords: bool) -> Optional[dict]:
    """Fills the ab_* keys that compare B's original output and inputs with A's. Never raises.
    Returns A's kept data for ab_cand, or None."""
    arm = {"rid": line["arm_rid"]}
    ab, file, ref = _find_ref(link.rec, arm)
    line.update(ab_ref=ab, ab_ref_file=file)
    if ref is None:
        return None
    try:
        r = t.row
        line["ab_orig"] = _compare_row(out_orig[r].cpu(), ref["out_row"], lse_orig[r].cpu(), ref["lse_row"])
        probe: Dict[str, Any] = {}
        if check_coords and not _check_actual(probe, t, ctx):
            line["reason"] = f"A/B inputs not compared: {probe.get('status')} {probe.get('reason')}"
            return ref
        mine = _fingerprint(t, link, ctx)
        line.update(ab_q_same=mine["q_sha"] == ref["q_sha"], ab_kv_same=mine["kv_sha"] == ref["kv_sha"],
                    ab_scale_same=mine["scale_sha"] == ref["scale_sha"])
        a, b = dict(zip(ref["keys"], ref["key_digest"])), dict(zip(mine["keys"], mine["key_digest"]))
        line["ab_kv_first_key"] = next((k for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)), None)
        line["ab_config_diff"] = sorted(k for k in set(ref["config"]) | set(mine["config"])
                                        if ref["config"].get(k) != mine["config"].get(k))
    except Exception as exc:
        line["ab_ref"] = f"error:{exc!r}"[:200]
        logger.warning("%s: A/B comparison failed: %r", ORDER_REPLAY_ENV, exc)
    return ref


def _ab_cand(line: dict, ref: Optional[dict], out_c: torch.Tensor, lse_c: torch.Tensor) -> None:
    if ref is None:
        return
    try:
        line["ab_cand"] = _compare_row(out_c.cpu(), ref["out_row"], lse_c.cpu(), ref["lse_row"])
    except Exception as exc:
        line["ab_ref"] = f"error:{exc!r}"[:200]
