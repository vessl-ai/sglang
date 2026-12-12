from __future__ import annotations

import logging
from typing import ClassVar

import torch

WORLD_SIZE = 4
QUERY_LENGTH = 8
HEAD_DIM = 128
PAGE_SIZE = 128
TOPK = 16
MIN_REQUESTS = 54
MAX_REQUESTS = 72
MIN_TOTAL_PAGES = 54 * 816
STOCK = "minimax_stock"
SHARDED = "minimax_request_shard"

logger = logging.getLogger(__name__)


class MiniMaxRequestShardGraphs:
    capture_labels: ClassVar[tuple[str, ...]] = (STOCK, SHARDED)
    capture_batch_sizes: ClassVar[frozenset[int]] = frozenset(range(56, 73, 4))

    def __init__(self):
        self.reported_selection = False

    @staticmethod
    def minimum_balanced_pages(reqs) -> int:
        if not reqs or not MIN_REQUESTS <= len(reqs) <= MAX_REQUESTS:
            return 0
        lower = [0] * WORLD_SIZE
        upper = [0] * WORLD_SIZE
        for row, req in enumerate(reqs):
            budget = req.sampling_params.max_new_tokens
            if (
                type(budget) is not int
                or budget < 0
                or req.to_finish is not None
                or req.input_embeds is not None
                or req.multimodal_inputs is not None
            ):
                return 0
            prompt = len(req.origin_input_ids)
            rank = row % WORLD_SIZE
            lower[rank] += max(0, prompt - 1) // PAGE_SIZE
            # One overlapping verify result can still be in flight at the cap.
            upper[rank] += (prompt + budget + QUERY_LENGTH) // PAGE_SIZE
        total = sum(lower)
        if total < MIN_TOTAL_PAGES:
            return 0
        for rank, max_pages in enumerate(upper):
            min_total_with_rank_at_max = total - lower[rank] + max_pages
            if 10 * WORLD_SIZE * max_pages > 11 * min_total_with_rank_at_max:
                return 0
        return total

    def select(self, forward_batch) -> str:
        lengths = forward_batch.seq_lens_cpu
        if lengths is not None and lengths.device.type == "cpu":
            if not MIN_REQUESTS <= lengths.numel() <= MAX_REQUESTS:
                return STOCK
            loads = [0] * WORLD_SIZE
            for row, length in enumerate(lengths.tolist()):
                loads[row % WORLD_SIZE] += length // PAGE_SIZE
            total = sum(loads)
            if total < MIN_TOTAL_PAGES or 10 * WORLD_SIZE * max(loads) > 11 * total:
                return STOCK
            requests = lengths.numel()
            source = "cpu_lengths"
        else:
            total = getattr(forward_batch.spec_info, "minimax_request_shard_min_pages", 0)
            requests = forward_batch.batch_size
            source = "prompt_and_budget"
            if not total or not MIN_REQUESTS <= requests <= MAX_REQUESTS:
                return STOCK
        if not self.reported_selection:
            logger.info(
                "MiniMax request-sharded Q8KV4 VERIFY selected "
                "(requests=%d, historical pages>=%d, source=%s)",
                requests,
                total,
                source,
            )
            self.reported_selection = True
        return SHARDED


class MiniMaxRequestShardIndexer:
    """Run the stock four-head indexer on every fourth request."""

    def __init__(self, source_plan, group):
        from inference.msa_v1.indexer.decode.plan import BatchDecodeIndexerPlan
        from inference.msa_v1.indexer.decode.q8kv4.interface import (
            BatchDecodeIndexerWithPagedKVCacheWrapper,
        )

        self.comm = group.get_available_pynccl_comm()
        if self.comm is None:
            raise RuntimeError("MiniMax request-sharded indexer requires a TP NCCL communicator")
        self.rank = group.rank_in_group
        self.local_batch = source_plan.batch_size // WORLD_SIZE
        self.source_pages = source_plan.page_table[self.rank::WORLD_SIZE]
        self.source_lengths = source_plan.final_seq_lens[self.rank::WORLD_SIZE]
        self.pages = self.source_pages.contiguous()
        self.lengths = self.source_lengths.contiguous()
        self.schedule = BatchDecodeIndexerPlan(
            self.lengths,
            max_pages=source_plan.max_pages,
            num_index_heads=WORLD_SIZE,
            query_length=QUERY_LENGTH,
        )
        self.schedule.update()
        self.wrapper = BatchDecodeIndexerWithPagedKVCacheWrapper(
            use_cuda_graph=True,
            page_table_buffer=self.pages,
            seq_lens_buffer=self.lengths,
        )
        self.wrapper.plan(
            self.pages,
            self.lengths,
            num_index_heads=WORLD_SIZE,
            query_length=QUERY_LENGTH,
            shared_plan=self.schedule,
        )
        device = source_plan.device
        q_shape = (WORLD_SIZE, self.local_batch, QUERY_LENGTH, HEAD_DIM)
        self.q_send = torch.empty(q_shape, dtype=torch.uint8, device=device)
        self.q_receive = torch.empty_like(self.q_send)
        self.q_local = torch.empty(
            (self.local_batch, QUERY_LENGTH, WORLD_SIZE, HEAD_DIM),
            dtype=torch.float8_e4m3fn,
            device=device,
        )
        self.ids_local = torch.empty(
            (WORLD_SIZE, self.local_batch * QUERY_LENGTH, TOPK),
            dtype=torch.int32,
            device=device,
        )
        self.ids_receive = torch.empty(
            (WORLD_SIZE, self.local_batch, QUERY_LENGTH, TOPK),
            dtype=torch.int32,
            device=device,
        )

    def refresh(self):
        self.pages.copy_(self.source_pages)
        self.lengths.copy_(self.source_lengths)
        self.schedule.update()

    def run(self, q, keys, scales, out):
        query = q.view(torch.uint8).view(self.local_batch, WORLD_SIZE, QUERY_LENGTH, HEAD_DIM)
        self.q_send.copy_(query.transpose(0, 1))
        with self.comm.change_state(enable=True):
            self.comm.all_to_all_single(self.q_receive.view(-1), self.q_send.view(-1))
            self.q_local.view(torch.uint8).copy_(self.q_receive.permute(1, 2, 0, 3))
            self.wrapper.run(
                self.q_local,
                keys,
                k_scale=scales.view(torch.float8_e4m3fn),
                out=self.ids_local,
            )
            self.comm.all_to_all_single(self.ids_receive.view(-1), self.ids_local.view(-1))
        out.view(self.local_batch, WORLD_SIZE, QUERY_LENGTH, TOPK).copy_(
            self.ids_receive.transpose(0, 1)
        )
        return out
