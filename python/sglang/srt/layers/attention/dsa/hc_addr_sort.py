"""hc INF-958: time a Prims-TS prefill attention call with its long rows' keys in address order.

Diagnostic, on with SGLANG_HC_TOPK_ORDER_REPLAY=1 (see hc_order_replay.py) and then only when
<SGLANG_HC_TOPK_COMPARE_DIR>/addr-sort-arm.json exists. The call that holds the target row of
the arm's `qpos` is run again, on this rank, with the page table's valid cells of every row that
sees more than index_topk keys sorted ascending (-1 cells and lengths stay where they are), and
the GPU time of the original and the sorted call is written as one `addr_sort` line. The tensors
handed back to the request are bit-identical to the original call's.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch

from sglang.srt.layers.attention.dsa import hc_order_replay as _o

logger = logging.getLogger(__name__)

ARM_FILE = "addr-sort-arm.json"
MAX_REPEATS = 20
SUPPORTED_PATHS = ("sharded_dcp", "single")

LINE_KEYS = (
    "forward_seq", "layer", "rid", "row", "qpos", "input_sha256", "arm_label", "arm_written",
    "status", "reason", "error", "path", "rows", "heads", "width", "index_topk", "rows_long",
    "rows_short", "keys_long", "dup_keys", "pad_moved_rows", "len_changed_rows", "rows_changed",
    "short_rows_unsorted", "base_repro", "base_row_mismatch", "base_other_rows_mismatch",
    "short_rows_out_mismatch", "cand", "repeats", "base_ms", "sort_ms", "cand_ms",
    "cand_total_ms", "timer", "device", "restored",
)

_last_written: Optional[str] = None  # the arm this process has run (or refused) last


def reset_for_test() -> None:
    global _last_written
    _last_written = None


# Replaced by tests: CUDA events and the stream synchronisation.
def _new_event():
    return torch.cuda.Event(enable_timing=True)


def _synchronize() -> None:
    torch.cuda.synchronize()


def _device() -> Optional[int]:
    return torch.cuda.current_device() if torch.cuda.is_available() else None


def sort_valid(pt: torch.Tensor, lengths: torch.Tensor, cols: Optional[torch.Tensor] = None) -> torch.Tensor:
    """pt with the cells that hold a key (not -1, inside the row's length) sorted ascending, in
    the positions those cells already occupy. Other cells are left as they are. `cols` is
    arange(width) on pt's device, when the caller has one."""
    if cols is None:
        cols = torch.arange(pt.shape[1], device=pt.device)
    valid = (pt != -1) & (cols[None, :] < lengths[:, None])
    big = torch.iinfo(pt.dtype).max
    ordered = torch.where(valid, pt, torch.full_like(pt, big)).sort(dim=1).values
    rank = (valid.cumsum(dim=1) - 1).clamp(min=0)
    return torch.where(valid, ordered.gather(1, rank), pt)


def _valid(pt: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    return (pt != -1) & (torch.arange(pt.shape[1], device=pt.device)[None, :] < lengths[:, None].to(pt.device))


def _read_arm(directory: str) -> Tuple[Optional[dict], Optional[str], Optional[str]]:
    """(arm, error, written key): (None, None, None) when there is no arm file."""
    path = os.path.join(directory, ARM_FILE)
    if not os.path.exists(path):
        return None, None, None
    key = None
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict) and isinstance(raw.get("written"), str):
            key = raw["written"]
    except Exception as exc:
        return None, repr(exc), f"mtime:{os.stat(path).st_mtime_ns}"
    if key is None:
        key = f"mtime:{os.stat(path).st_mtime_ns}"
    arm, err = _o._read_json(directory, ARM_FILE, (
        ("set", str), ("idx", int), ("label", str), ("layer", int), ("qpos", int), ("seq_len", int),
        ("repeats", int), ("written", str)))
    if arm is not None:
        if arm["seq_len"] != arm["qpos"] + 1:
            return None, f"seq_len {arm['seq_len']} is not qpos + 1 = {arm['qpos'] + 1}", key
        if not 1 <= arm["repeats"] <= MAX_REPEATS:
            return None, f"repeats {arm['repeats']} is outside 1..{MAX_REPEATS}", key
    return arm, err, key


def run_after_call(link: "_o.Link", ctx: "_o.Ctx") -> None:
    """Called by the attention call after the order replays. Never raises."""
    global _last_written
    try:
        if not link.targets:
            return
        rec = link.rec
        arm, err, key = _read_arm(rec.directory)
        if key is None or key == _last_written:
            return
        if arm is None:
            t = link.targets[0]
        else:
            if arm["layer"] != link.layer:
                return
            at = [x for x in link.targets if x.qpos == arm["qpos"]]
            if not at:
                return  # an earlier chunk of the arm's request: the arm is not spent
            t = at[0]
        _last_written = key
        line: Dict[str, Any] = {k: None for k in LINE_KEYS}
        line.update(
            kind="addr_sort", t=rec._now(), forward_seq=link.seq, layer=link.layer, rid=t.rid,
            row=t.row, qpos=t.qpos, input_sha256=t.input_sha256, path=ctx.path,
            rows=int(ctx.page_table.shape[0]), heads=int(ctx.out.shape[1]) if ctx.out.dim() > 1 else None,
            width=int(ctx.page_table.shape[1]), index_topk=link.index_topk, timer="cuda_event",
            arm_written=key, arm_label=arm["label"] if arm is not None else None,
            repeats=arm["repeats"] if arm is not None else None, device=_device(),
        )
        try:
            _measure(line, arm, err, link, ctx)
        except Exception as exc:
            line.update(status="error", error=repr(exc))
            logger.warning("%s: addr sort failed: %r", _o.ORDER_REPLAY_ENV, exc)
        rec._write(line)
    except Exception as exc:
        logger.warning("%s: addr sort step failed: %r", _o.ORDER_REPLAY_ENV, exc)


def _measure(line: dict, arm: Optional[dict], err: Optional[str], link, ctx) -> None:
    if arm is None:
        line.update(status="invalid_arm", error=err)
        return
    if ctx.unsupported is not None:
        line.update(status="unsupported", reason=ctx.unsupported)
        return
    if ctx.path not in SUPPORTED_PATHS:
        line.update(status="unsupported", reason=f"path {ctx.path}")
        return
    if ctx.visible is None or link.index_topk is None:
        line.update(status="unsupported", reason="no per-row key counts or index_topk")
        return
    try:
        visible = ctx.visible()
    except Exception as exc:
        line.update(status="unsupported", reason=f"row key counts: {exc!r}")
        return
    pt, lengths = ctx.page_table, ctx.lengths
    if len(visible) != pt.shape[0]:
        line.update(status="unsupported", reason=f"{len(visible)} row key counts for {pt.shape[0]} rows")
        return
    is_long = torch.tensor([v > link.index_topk for v in visible], dtype=torch.bool, device=pt.device)
    long_idx = is_long.nonzero().flatten()
    short_idx = (~is_long).nonzero().flatten()
    line.update(rows_long=int(long_idx.numel()), rows_short=int(short_idx.numel()))
    if long_idx.numel() == 0:
        line.update(status="unsupported", reason=f"no row sees more than index_topk={link.index_topk} keys")
        return

    out_srv, lse_srv = ctx.out.clone(), ctx.lse.clone()
    restored = False
    try:
        long_pt, long_len = pt[long_idx], lengths[long_idx]
        cols = torch.arange(pt.shape[1], device=pt.device)
        pt_c = pt.clone()  # the candidate buffer; its long rows are put back before every repeat

        def forward_base():
            return ctx.forward(pt, lengths)

        def sort_into_cand():
            pt_c[long_idx] = sort_valid(pt[long_idx], long_len, cols)

        out_b, lse_b = (x.clone() for x in forward_base())
        sort_into_cand()
        _describe(line, long_pt, pt_c[long_idx], long_len, pt[short_idx], lengths[short_idx])
        out_c, lse_c = (x.clone() for x in ctx.forward(pt_c, lengths))
        _check(line, out_srv, lse_srv, out_b, lse_b, out_c, lse_c, long_idx, short_idx, int(line["row"]))

        events = []
        for _ in range(arm["repeats"]):
            pt_c[long_idx] = long_pt  # not timed
            e = [_new_event() for _ in range(5)]
            e[0].record()
            forward_base()
            e[1].record()
            sort_into_cand()
            e[2].record()
            ctx.forward(pt_c, lengths)
            e[3].record()
            forward_base()
            e[4].record()
            events.append(e)
        _synchronize()
        line.update(
            base_ms=[[e[0].elapsed_time(e[1]), e[3].elapsed_time(e[4])] for e in events],
            sort_ms=[e[1].elapsed_time(e[2]) for e in events],
            cand_ms=[e[2].elapsed_time(e[3]) for e in events],
            cand_total_ms=[e[1].elapsed_time(e[3]) for e in events],
        )
        if line["status"] is None:
            line["status"] = "timed"
    finally:
        restored = _o._restore(ctx, out_srv, lse_srv)
        line["restored"] = restored


def _describe(line, long_pt, cand_long, long_len, short_pt, short_len) -> None:
    """Facts about the rows and about what the sort did to the candidate buffer's long rows."""
    valid = _valid(long_pt, long_len)
    n_valid = valid.sum(dim=1)
    line["keys_long"] = int(valid.sum())
    line["rows_changed"] = int((cand_long != long_pt).any(dim=1).sum())
    line["pad_moved_rows"] = int(((cand_long == -1) != (long_pt == -1)).any(dim=1).sum())
    line["len_changed_rows"] = int((_valid(cand_long, long_len).sum(dim=1) != n_valid).sum())
    # A coordinate that appears more than once counts once, as order_replay's dup_keys does.
    big = torch.iinfo(long_pt.dtype).max
    ks = torch.where(valid, long_pt, torch.full_like(long_pt, big)).sort(dim=1).values
    both = torch.arange(1, long_pt.shape[1], device=long_pt.device)[None, :] < n_valid[:, None]
    eq = (ks[:, 1:] == ks[:, :-1]) & both
    starts = eq & ~torch.cat([torch.zeros_like(eq[:, :1]), eq[:, :-1]], dim=1)
    line["dup_keys"] = int(starts.sum())
    line["short_rows_unsorted"] = int((sort_valid(short_pt, short_len) != short_pt).any(dim=1).sum())


def _count_rows(d_out: torch.Tensor, d_lse: torch.Tensor, rows: torch.Tensor) -> int:
    bad = d_out.reshape(d_out.shape[0], -1).any(dim=1) | d_lse.reshape(d_lse.shape[0], -1).any(dim=1)
    return int(bad[rows].sum())


def _check(line, out_srv, lse_srv, out_b, lse_b, out_c, lse_c, long_idx, short_idx, target_row) -> None:
    d_out, d_lse = _o._diff_bits(out_b, out_srv), _o._diff_bits(lse_b, lse_srv)
    repro = not (bool(d_out.any()) or bool(d_lse.any()))
    line["base_repro"] = repro
    if not repro:
        row_bad = int(d_out[target_row].sum()) + int(d_lse[target_row].sum())
        total = int(d_out.sum()) + int(d_lse.sum())
        line.update(base_row_mismatch=row_bad, base_other_rows_mismatch=total - row_bad, status="base_mismatch")
    else:
        line.update(base_row_mismatch=0, base_other_rows_mismatch=0)
    d_out_c, d_lse_c = _o._diff_bits(out_c, out_b), _o._diff_bits(lse_c, lse_b)
    line["short_rows_out_mismatch"] = _count_rows(d_out_c, d_lse_c, short_idx)
    line["cand"] = _compare_rows(out_c, out_b, lse_c, lse_b, long_idx)
    if line["status"] is None and (line["pad_moved_rows"] or line["len_changed_rows"]):
        line["status"] = "shape_changed"
        line["reason"] = "the sort moved a -1 cell or changed a row's key count"


def _compare_rows(out_c, out_b, lse_c, lse_b, rows: torch.Tensor) -> Dict[str, Any]:
    """Bitwise and absolute differences of the candidate and base outputs over `rows`.
    out_first is [row, head, dim, base, cand], lse_first [row, head, base, cand]; row is the call's."""
    oc, ob, lc, lb = out_c[rows], out_b[rows], lse_c[rows], lse_b[rows]
    d_out, d_lse = _o._diff_bits(oc, ob), _o._diff_bits(lc, lb)
    rl = rows.tolist()

    def first(mask, base, cand):
        f = _o._first(mask)
        if f is None:
            return None
        return [rl[f[0]], *f[1:], base[f].item(), cand[f].item()]

    def max_abs(a, b):
        d = (a.float() - b.float()).abs().nan_to_num(nan=float("inf"))
        return float(d.max()) if d.numel() else 0.0

    n_out, n_lse = int(d_out.sum()), int(d_lse.sum())
    return {
        "out_mismatch": n_out, "out_max_abs": max_abs(oc, ob), "out_first": first(d_out, ob, oc),
        "lse_mismatch": n_lse, "lse_max_abs": max_abs(lc, lb), "lse_first": first(d_lse, lb, lc),
        "row_same": n_out == 0 and n_lse == 0,
    }
