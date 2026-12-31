# SPDX-License-Identifier: Apache-2.0
import copy
import os
from dataclasses import replace
from functools import partial

import torch

from sglang.srt.batch_overlap.operations import YieldOperation
from sglang.srt.batch_overlap.two_batch_overlap import (
    TboForwardBatchPreparer,
    _split_array_by_balanced_sum,
    _update_device_and_sum_field_from_cpu_field,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.layer_boundary.layout import _sum_group
from sglang.srt.layers.layer_boundary.output import UnreducedOutput
from sglang.srt.layers.layer_boundary.residual.stream import DeclaredSum, OwedOutput
from sglang.srt.model_executor.forward_batch_info import compute_position
from sglang.srt.model_executor.forward_context import (
    forward_context,
    get_attn_backend,
    get_forward_context,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.forward_batch import (
    get_forward_batch,
    set_forward_batch,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    get_prefill_raw_num_tokens,
    is_in_full_prefill_graph,
    prefill_graph_scope,
    should_zero_prefill_padding,
)
from sglang.srt.runtime_context import attention_backends, get_stream


def prepare_prefill_batch(batch):
    if (
        batch.forward_mode != ForwardMode.EXTEND
        or batch.global_num_tokens_cpu is not None
        or batch.attn_tp_sequence_sharded
        or batch.return_logprob
        or batch.batch_size < 2
        or any(batch.mm_inputs or ())
    ):
        return

    lengths = batch.extend_seq_lens_cpu
    split_seq = _split_array_by_balanced_sum(lengths)
    split_row = sum(lengths[:split_seq])
    total_rows = batch.input_ids.shape[0]
    if not 0 < split_row < total_rows:
        return

    # Embedding and draft inputs are consumed only by the parent forward.
    source = replace(
        batch,
        global_forward_mode=ForwardMode.EXTEND,
        input_embeds=None,
        max_seq_len_host=None,
        spec_info=None,
    )
    a_count, b_count = TboForwardBatchPreparer.compute_tbo_children_num_token_non_padded_raw(
        tbo_split_token_index=split_row, num_token_non_padded=total_rows
    )
    batch.tbo_children = [
        TboForwardBatchPreparer.filter_batch(
            source,
            start_token_index=0,
            end_token_index=split_row,
            start_seq_index=0,
            end_seq_index=split_seq,
            out_num_token_non_padded=a_count,
            out_num_token_non_padded_cpu=split_row,
            pad_to_attn_tp=False,
        ),
        TboForwardBatchPreparer.filter_batch(
            source,
            start_token_index=split_row,
            end_token_index=total_rows,
            start_seq_index=split_seq,
            end_seq_index=batch.batch_size,
            out_num_token_non_padded=b_count,
            out_num_token_non_padded_cpu=total_rows - split_row,
            pad_to_attn_tp=False,
        ),
    ]
    batch.tbo_split_seq_index = split_seq


def prepare_prefill_graph_batch(batch, *, static_num_tokens, counts) -> None:
    """Split at half the graph bucket so each child keeps its captured row count.

    A request that crosses the cut is shared: child A extends its head, child B
    its tail with A's rows as prefix. ``counts`` is the int32[2] device buffer the
    captured graph reads as the children's non-padded row counts.
    """
    # The graph is captured split, so every replay must split; logprobs and
    # multimodal embeddings are handled by the eager code around the graph body.
    if (
        batch.forward_mode != ForwardMode.EXTEND
        or batch.global_num_tokens_cpu is not None
        or batch.attn_tp_sequence_sharded
    ):
        raise RuntimeError(
            "MiniMax M3 graph TBO needs a TP-only extend batch, got "
            f"{batch.forward_mode=} {batch.global_num_tokens_cpu=} "
            f"{batch.attn_tp_sequence_sharded=}"
        )
    split_row = static_num_tokens // 2
    total_rows = batch.input_ids.shape[0]
    a_end_seq, b_start_seq, cut_head = _cut_at_row(
        list(batch.extend_seq_lens_cpu), split_row
    )
    a_rows = min(split_row, total_rows)
    b_rows = total_rows - a_rows
    counts.copy_(torch.tensor([a_rows, b_rows], dtype=torch.int32), non_blocking=True)

    source = replace(
        batch,
        global_forward_mode=ForwardMode.EXTEND,
        input_embeds=None,
        max_seq_len_host=None,
        spec_info=None,
    )
    child_a = TboForwardBatchPreparer.filter_batch(
        source,
        start_token_index=0,
        end_token_index=a_rows,
        start_seq_index=0,
        end_seq_index=a_end_seq,
        out_num_token_non_padded=counts[0],
        out_num_token_non_padded_cpu=a_rows,
        pad_to_attn_tp=False,
    )
    child_b = TboForwardBatchPreparer.filter_batch(
        source,
        start_token_index=a_rows,
        end_token_index=total_rows,
        start_seq_index=b_start_seq,
        end_seq_index=batch.batch_size,
        out_num_token_non_padded=counts[1],
        out_num_token_non_padded_cpu=b_rows,
        pad_to_attn_tp=False,
    )
    if cut_head:
        _share_cut_request(child_a, child_b, head=cut_head)
    batch.tbo_children = [child_a, child_b]
    batch.tbo_split_seq_index = b_start_seq


def _cut_at_row(lengths, split_row):
    """(A's end seq, B's start seq, tokens of the crossing request that go to A)."""
    start = 0
    for index, length in enumerate(lengths):
        if start + length > split_row:
            head = split_row - start
            return (index + 1 if head else index), index, head
        start += length
    return len(lengths), len(lengths), 0


def _share_cut_request(child_a, child_b, *, head):
    tail = child_a.extend_seq_lens_cpu[-1] - head
    child_a.extend_seq_lens_cpu = copy.deepcopy(child_a.extend_seq_lens_cpu)
    child_a.extend_seq_lens_cpu[-1] = head
    child_b.extend_seq_lens_cpu = copy.deepcopy(child_b.extend_seq_lens_cpu)
    child_b.extend_seq_lens_cpu[0] = tail
    for child in (child_a, child_b):
        _update_device_and_sum_field_from_cpu_field(
            batch=child,
            cpu_field="extend_seq_lens_cpu",
            device_field="extend_seq_lens",
            sum_field="extend_num_tokens",
        )
    child_a.seq_lens_cpu = copy.deepcopy(child_a.seq_lens_cpu)
    child_a.seq_lens_cpu[-1] = head + child_a.extend_prefix_lens_cpu[-1]
    _update_device_and_sum_field_from_cpu_field(
        batch=child_a,
        cpu_field="seq_lens_cpu",
        device_field="seq_lens",
        sum_field="seq_lens_sum",
    )
    child_b.extend_prefix_lens_cpu = copy.deepcopy(child_b.extend_prefix_lens_cpu)
    child_b.extend_prefix_lens_cpu[0] += head
    _update_device_and_sum_field_from_cpu_field(
        batch=child_b,
        cpu_field="extend_prefix_lens_cpu",
        device_field="extend_prefix_lens",
    )
    prefill_backend, _ = attention_backends()
    _, child_b.extend_start_loc = compute_position(
        prefill_backend,
        child_b.extend_prefix_lens,
        child_b.extend_seq_lens,
        child_b.extend_num_tokens,
    )


def prefill_operations(layers):
    operations = []
    for layer in layers:
        operations.extend(
            (
                partial(_op_attention, layer),
                YieldOperation(),
                partial(_op_ffn_prepare, layer),
            )
        )
        if layer.is_layer_sparse:
            operations.extend(
                (
                    partial(_op_gate, layer.mlp),
                    partial(_op_experts, layer.mlp),
                    partial(_op_output, layer.mlp),
                )
            )
        else:
            operations.append(partial(_op_dense_ffn, layer.mlp))
        operations.extend((_op_ffn_issue, YieldOperation()))
    operations.append(_op_wait_final_sum)
    return operations


def _issue_sum(state, hidden_states):
    if not isinstance(hidden_states, OwedOutput):
        return hidden_states
    contribution = hidden_states.contribution
    partial_output = contribution.value
    if partial_output is None:
        raise RuntimeError("MiniMax M3 prefill TBO cannot defer MoE finalization")
    if is_in_breakable_cuda_graph():
        return _issue_sum_between_segments(state, contribution)
    compute = torch.cuda.current_stream()
    comm = get_stream("minimax_tbo_comm")
    comm.wait_stream(compute)
    partial_output.record_stream(comm)
    with torch.cuda.stream(comm):
        result = contribution.complete()
        state.sum_ready = comm.record_event()
    result.record_stream(compute)
    return result


def _wait_sum(state):
    if state.get("pending_sum") is not None:
        _wait_on_comm(state.pop("pending_sum"))
    if state.get("sum_ready") is not None:
        torch.cuda.current_stream().wait_event(state.pop("sum_ready"))


class _PendingSum:
    """One eager all-reduce's comm-stream event, from its issue break to its wait break."""

    __slots__ = ("event",)

    def __init__(self):
        self.event = None


def _issue_sum_between_segments(state, contribution):
    # Inside a captured segment the comm stream would be joined at the next
    # graph break, so the all-reduce runs eagerly in a break of its own.
    partial_output, group = _unreduced(contribution)
    pending = _PendingSum()
    _all_reduce_on_comm(partial_output, group, pending)
    contribution.value, contribution.owed = partial_output, None
    state.pending_sum = pending
    return partial_output


def _unreduced(contribution):
    owed = contribution.owed
    if isinstance(owed, DeclaredSum) and owed.complete_sum is None:
        return contribution.value, _sum_group(owed.group)
    if (
        isinstance(owed, UnreducedOutput)
        and owed.complete_sum is None
        and owed.reduce_to_dp_local is None
    ):
        return owed.partial, owed.group
    raise RuntimeError(f"MiniMax M3 graph TBO cannot sum {type(owed).__name__}")


@eager_on_graph
def _all_reduce_on_comm(partial_output, group, pending) -> None:
    if os.environ.get("HC_TBO_COMM_MAIN") == "1":
        reduced = group.all_reduce(partial_output)
        if reduced.data_ptr() != partial_output.data_ptr():
            partial_output.copy_(reduced)
        pending.event = torch.cuda.current_stream().record_event()
        return
    comm = get_stream("minimax_tbo_comm")
    comm.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(comm):
        if os.environ.get("HC_TBO_COMM_PG") == "1":
            torch.distributed.all_reduce(partial_output, group=group.device_group)
        else:
            reduced = group.all_reduce(partial_output)
            if reduced.data_ptr() != partial_output.data_ptr():
                partial_output.copy_(reduced)
        pending.event = comm.record_event()


@eager_on_graph
def _wait_on_comm(pending) -> None:
    torch.cuda.current_stream().wait_event(pending.event)
    pending.event = None


class _ChildScope:
    """Context entered by one child's attention break and left by the next break."""

    __slots__ = ("exits",)

    def __init__(self):
        self.exits = None


@eager_on_graph
def _enter_child(index, backend, scope) -> None:
    # Replay publishes only the parent batch; attention reads the child's.
    child = get_forward_batch().tbo_children[index]
    managers = (
        set_forward_batch(child),
        forward_context(replace(get_forward_context(), attn_backend=backend)),
        prefill_graph_scope(
            full_graph=is_in_full_prefill_graph(),
            raw_num_tokens=(
                None
                if get_prefill_raw_num_tokens() is None
                else child.global_num_token_non_padded_cpu
            ),
            zero_padded_tail=should_zero_prefill_padding(),
        ),
    )
    for manager in managers:
        manager.__enter__()
    scope.exits = managers


@eager_on_graph
def _exit_child(scope) -> None:
    for manager in reversed(scope.exits):
        manager.__exit__(None, None, None)
    scope.exits = None


def _op_attention(layer, *, state, hidden_states, positions, forward_batch, **kwargs):
    _wait_sum(state)
    aux = state.get("aux_hidden_states")
    if aux is None:
        aux = AuxHiddenStateList()
        state.aux_hidden_states = aux
    scope = None
    if is_in_breakable_cuda_graph():
        scope = _ChildScope()
        child_index = 0 if forward_batch.tbo_parent_token_range[0] == 0 else 1
        _enter_child(child_index, get_attn_backend(), scope)
    hidden_states = layer.forward_attention(
        positions=positions,
        hidden_states=hidden_states,
        forward_batch=forward_batch,
        captured_last_layer_outputs=aux if layer._is_layer_to_capture else None,
    )
    if scope is not None:
        _exit_child(scope)
    return dict(
        hidden_states=_issue_sum(state, hidden_states),
        positions=positions,
        forward_batch=forward_batch,
    )


def _op_ffn_prepare(layer, *, state, hidden_states, positions, forward_batch):
    _wait_sum(state)
    state.positions = positions
    state.forward_batch = forward_batch
    state.ffn_input = layer.ffn_boundary.prepare(hidden_states, forward_batch)
    state.ffn_exit = layer.ffn_boundary.exit(forward_batch)
    if state.ffn_exit.defer_moe_finalize:
        raise RuntimeError("MiniMax M3 prefill TBO expects an unfused MoE output")


def _op_gate(moe, *, state):
    hidden_states = state.ffn_input
    state.shared_output = moe._forward_shared_experts(hidden_states)
    state.topk_output = moe._select_experts(hidden_states)


def _op_experts(moe, *, state):
    with state.ffn_exit:
        state.ffn_output = moe._forward_selected_experts(
            state.pop("ffn_input"), state.pop("topk_output")
        )


def _op_output(moe, *, state):
    state.ffn_output = moe._add_shared(
        state.pop("ffn_output"), state.pop("shared_output"), forked=False
    )


def _op_dense_ffn(mlp, *, state):
    with state.ffn_exit:
        state.ffn_output = mlp(
            state.pop("ffn_input"), forward_batch=state.forward_batch
        )


def _op_ffn_issue(*, state):
    hidden_states = state.pop("ffn_exit").finish(state.pop("ffn_output"))
    return dict(
        hidden_states=_issue_sum(state, hidden_states),
        positions=state.pop("positions"),
        forward_batch=state.pop("forward_batch"),
    )


def _op_wait_final_sum(*, state, hidden_states, forward_batch, **kwargs):
    _wait_sum(state)
    return dict(
        hidden_states=hidden_states,
        forward_batch=forward_batch,
        aux_hidden_states=state.pop("aux_hidden_states"),
    )
