"""hc INF-958: replay one target row of a Prims-TS prefill attention call with another key order.

Diagnostic, off unless SGLANG_HC_TOPK_ORDER_REPLAY=1 together with
SGLANG_HC_TOPK_COMPARE_DIR and SGLANG_HC_TOPK_ROW_MIN_LEN. The indexer (dsa_indexer.py)
leaves the keys it chose for the target row in link(); the attention call of the same
layer then reads <DIR>/order-arm.json (written by the reader), and if it holds an order
for the same keys, calls the kernel again with only that row's key order changed and
writes one `order_replay` line with the bitwise comparison. Nothing here raises into
the forward, and the tensors handed back to the request are bit-identical to the
original call's.
"""

from __future__ import annotations

import collections
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

ORDER_REPLAY_ENV = "SGLANG_HC_TOPK_ORDER_REPLAY"
ARM_FILE = "order-arm.json"
ARM_VERSION = 1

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
)
BASE_REPEATS = 2


class Target:
    """One request's target row of the indexer call, as the attention call needs it."""

    __slots__ = ("rid", "row", "qpos", "input_sha256", "order", "unlinked", "raw_offset")

    def __init__(self, rid, row: int, qpos: int, input_sha256: Optional[str],
                 order: Optional[List[int]], unlinked: Optional[str] = None, raw_offset: int = 0):
        self.rid, self.row, self.qpos, self.input_sha256 = rid, row, qpos, input_sha256
        self.order, self.unlinked = order, unlinked
        # What the indexer's result holds beyond request positions: 0 for the unfused top-k,
        # the row's topk_indices_offset for the fused one. A position p >= 0 is p + raw_offset there.
        self.raw_offset = raw_offset


class Link:
    """What the indexer of one forward's target layer hands to the attention of that layer."""

    __slots__ = ("rec", "seq", "layer", "index_topk", "targets")

    def __init__(self, rec, seq: int, layer: int, index_topk: Optional[int], targets: List[Target]):
        self.rec, self.seq, self.layer, self.index_topk, self.targets = rec, seq, layer, index_topk, targets


_link: Optional[Link] = None
_done = False


def set_link(link: Optional[Link]) -> None:
    global _link
    _link = link


def take(layer_id: int) -> Optional[Link]:
    """The link of this layer's attention call (consumed), or None. Every call of the
    link's layer consumes it, so a later decode call never sees a stale one."""
    global _link
    link = _link
    if link is None or _done or link.layer != layer_id:
        return None
    _link = None
    return link


def reset_for_test() -> None:
    global _link, _done
    _link, _done = None, False


class Ctx:
    """What the attention call knows. All tensors are the call's own, not copies."""

    def __init__(self, *, path: str, unsupported: Optional[str], topk_indices: Optional[torch.Tensor],
                 rebuild: Callable[[torch.Tensor], Tuple[torch.Tensor, Optional[torch.Tensor]]],
                 forward: Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]],
                 page_table: torch.Tensor, lengths: torch.Tensor, out: torch.Tensor, lse: torch.Tensor,
                 clamp_width: Optional[int] = None):
        self.path, self.unsupported, self.topk_indices = path, unsupported, topk_indices
        self.rebuild, self.forward = rebuild, forward
        self.page_table, self.lengths, self.out, self.lse = page_table, lengths, out, lse
        self.clamp_width = clamp_width


def _read_arm(directory: str) -> Tuple[Optional[dict], Optional[str]]:
    """(arm, None), (None, None) when there is no arm file, or (None, error)."""
    path = os.path.join(directory, ARM_FILE)
    if not os.path.exists(path):
        return None, None
    try:
        with open(path, "r", encoding="utf-8") as f:
            arm = json.load(f)
        if not isinstance(arm, dict) or arm.get("version") != ARM_VERSION:
            return None, f"version {arm.get('version') if isinstance(arm, dict) else None!r} is not {ARM_VERSION}"
        for k, kind in (("set", str), ("idx", int), ("label", str), ("rid", str), ("input_sha256", str),
                        ("layer", int), ("qpos", int), ("index_topk", int), ("order_logical", list)):
            if not isinstance(arm.get(k), kind) or isinstance(arm.get(k), bool):
                return None, f"{k} missing or not {kind.__name__}"
        if not all(isinstance(x, int) and not isinstance(x, bool) for x in arm["order_logical"]):
            return None, "order_logical holds a non-integer"
        return arm, None
    except Exception as exc:
        return None, repr(exc)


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
        ("qpos", arm["qpos"], t.qpos),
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


def _pick(link: Link, arm: Optional[dict]) -> Target:
    if arm is not None:
        for t in link.targets:
            if t.input_sha256 == arm["input_sha256"]:
                return t
    return link.targets[0]


def run_after_call(link: Link, ctx: Ctx) -> None:
    """Called by the attention call right after the original kernel call. Never raises."""
    global _done
    if _done or not link.targets:
        return
    rec = link.rec
    try:
        arm, arm_error = _read_arm(rec.directory)
    except Exception as exc:
        arm, arm_error = None, repr(exc)
    if arm is None and arm_error is None:
        return  # no arm: not our call, and no later call is spared
    _done = True
    t = _pick(link, arm)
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
        return

    r = t.row
    topk = ctx.topk_indices
    if topk is None or not 0 <= r < topk.shape[0] or r >= ctx.page_table.shape[0]:
        line.update(status="unsupported", reason=f"row {r} is outside the call's rows")
        return

    # Coordinates: this request's own order must map to the call's actual row.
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
        return
    del actual_pt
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
    finally:
        restored = _restore(ctx, out_srv, lse_srv)
        line["restored"] = restored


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
