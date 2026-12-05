"""Prefill transfer-queue choice under SGLANG_DISAGG_TRANSFER_SHARD_BY_ROOM."""

import logging
import threading
import unittest
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

NUM_QUEUES = 4
# One decode server: every room has the same destination session.
SESSION = "10.0.0.2:15001"
CONN = "sglang.srt.disaggregation.mooncake.conn"
ROOMS = range(100, 108)
CHUNKS_PER_ROOM = 3


def _manager(shard_by_room: bool) -> SimpleNamespace:
    return SimpleNamespace(
        disaggregation_mode=DisaggregationMode.PREFILL,
        request_status={room: KVPoll.WaitingForInput for room in ROOMS},
        check_status=lambda room: KVPoll.WaitingForInput,
        transfer_infos={room: {SESSION: object()} for room in ROOMS},
        transfer_queues=[SimpleQueue() for _ in range(NUM_QUEUES)],
        transfer_shard_by_room=shard_by_room,
    )


def _queue_of_each_chunk(manager) -> dict:
    """Send every room's chunks and return {room: [queue index per chunk]}."""
    for chunk_id in range(CHUNKS_PER_ROOM):
        for room in ROOMS:
            MooncakeKVManager.add_transfer_request(
                manager,
                room,
                [chunk_id],
                slice(chunk_id, chunk_id + 1),
                chunk_id == CHUNKS_PER_ROOM - 1,
                aux_index=0,
            )
    placed = {room: [] for room in ROOMS}
    for idx, queue in enumerate(manager.transfer_queues):
        while not queue.empty():
            chunk = queue.get_nowait()
            placed[chunk.room].append((idx, chunk.index_slice.start))
    for room, entries in placed.items():
        # Chunks of a room come out of their queue in the order they went in.
        assert [start for _, start in entries] == list(range(CHUNKS_PER_ROOM)), room
    return {room: [idx for idx, _ in entries] for room, entries in placed.items()}


class TestShardByRoom(CustomTestCase):
    def test_on_spreads_rooms_and_keeps_each_room_in_one_queue(self):
        placed = _queue_of_each_chunk(_manager(shard_by_room=True))
        for room, queues in placed.items():
            self.assertEqual(queues, [room % NUM_QUEUES] * CHUNKS_PER_ROOM)
        used = {queues[0] for queues in placed.values()}
        self.assertEqual(used, set(range(NUM_QUEUES)))

    def test_off_sends_every_room_to_the_destination_queue(self):
        placed = _queue_of_each_chunk(_manager(shard_by_room=False))
        port_queue = 15001 % NUM_QUEUES
        for queues in placed.values():
            self.assertEqual(queues, [port_queue] * CHUNKS_PER_ROOM)


def _init_prefill_manager():
    """Run MooncakeKVManager.__init__ for PREFILL with engine and threads stubbed."""

    def common_init(self, args, disaggregation_mode, server_args, is_mla_backend):
        self.disaggregation_mode = disaggregation_mode

    with (
        patch.object(CommonKVManager, "__init__", common_init),
        patch(
            f"{CONN}.check_mooncake_custom_mem_pool_enabled", return_value=(False, None)
        ),
        patch(f"{CONN}._validate_efa_allocator_compatibility"),
        patch(
            f"{CONN}.get_observability",
            return_value=SimpleNamespace(enable_trace=False),
        ),
        patch.object(MooncakeKVManager, "init_engine"),
        patch.object(MooncakeKVManager, "register_buffer_to_engine"),
        patch.object(MooncakeKVManager, "start_prefill_thread"),
        patch.object(MooncakeKVManager, "transfer_worker"),
        patch.object(threading.Thread, "start"),
        envs.SGLANG_ENABLE_FAILED_SESSION_PROBE.override(False),
        envs.SGLANG_DISAGG_STAGING_BUFFER.override(False),
    ):
        return MooncakeKVManager(None, DisaggregationMode.PREFILL, None, False)


class TestShardByRoomStartupLog(CustomTestCase):
    def test_log_only_when_on(self):
        for on in (True, False):
            with self.subTest(on=on):
                with (
                    envs.SGLANG_DISAGG_TRANSFER_SHARD_BY_ROOM.override(on),
                    self.assertLogs(CONN, "INFO") as logs,
                ):
                    manager = _init_prefill_manager()
                    # assertLogs fails on no records at all; keep one.
                    logging.getLogger(CONN).info("end of init")
                self.assertEqual(manager.transfer_shard_by_room, on)
                self.assertEqual(
                    "kv transfer: shard by room" in "\n".join(logs.output), on
                )


if __name__ == "__main__":
    unittest.main()
