"""Prefill tells decode about the requests it failed (early allocation).

Under the ``early`` decode allocation policy prefill learns a decode peer's
address only from the metadata decode sends after pre-allocating KV. A request
prefill fails before that metadata arrives (a bootstrap timeout or an abort)
used to leave decode holding the KV until decode's
``SGLANG_DISAGGREGATION_WAITING_TIMEOUT``: the late metadata reopened the room
on prefill, which no sender owned. With
``SGLANG_DISAGGREGATION_NOTIFY_DECODE_ON_PREFILL_FAILURE`` prefill remembers the
rooms it failed and answers late metadata with Failed, and tells the decode
endpoints it already knows when it fails a room.

The managers are real Mooncake managers built without network (as in
``test_prefill_complete_integration``); the wire is a list, and the prefill
bootstrap thread runs on a scripted receive.
"""

import os
import queue
import threading
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    KVTransferError,
    _pp_abort_key,
    _pp_held_key,
)
from sglang.srt.disaggregation.common.utils import pack_int_lists
from sglang.srt.disaggregation.failed_rooms import FailedRoomTable
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, MooncakeKVSender
from sglang.srt.disaggregation.pp_consensus_store import PPConsensusStore
from sglang.srt.environ import envs
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

ROOM = 7
DECODE = ("decode", 2)
DECODE_B = ("decode-b", 3)


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class TestFailedRoomTable(unittest.TestCase):
    def test_claim_tells_each_endpoint_once(self):
        table = FailedRoomTable(ttl_s=10, max_entries=8)
        self.assertEqual(table.claim(1, [DECODE]), [])  # not failed yet
        table.add(1, "timeout")
        self.assertEqual(table.claim(1, [DECODE, ("d2", 3)]), [DECODE, ("d2", 3)])
        self.assertEqual(table.claim(1, [DECODE]), [])
        table.add(1, "second reason")
        self.assertEqual(table.reason(1), "timeout")
        self.assertEqual(table.claim(1, [DECODE]), [])

    def test_entries_expire_and_are_bounded(self):
        clock = FakeClock()
        table = FailedRoomTable(ttl_s=10, max_entries=3, clock=clock)
        table.add(1, "a")
        clock.now += 5
        table.add(2, "b")
        clock.now += 6  # room 1 is 11 s old
        self.assertIsNone(table.reason(1))
        self.assertEqual(table.reason(2), "b")
        for room in (3, 4, 5):
            table.add(room, "c")
        self.assertEqual(len(table), 3)
        self.assertIsNone(table.reason(2))  # evicted as the oldest
        table.discard(5)
        self.assertIsNone(table.reason(5))

    def test_rejects_non_positive_bounds(self):
        with self.assertRaises(ValueError):
            FailedRoomTable(ttl_s=0, max_entries=1)
        with self.assertRaises(ValueError):
            FailedRoomTable(ttl_s=1, max_entries=0)


class PrefillFailureNoticeTestCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.wire = deque()
        self.prefill = self.manager("prefill", 1)
        self.decode = self.manager("decode", 2)
        self.prefill.failed_rooms = FailedRoomTable(ttl_s=60, max_entries=16)

    def manager(self, ip, port):
        mgr = MooncakeKVManager.__new__(MooncakeKVManager)
        mgr.local_ip, mgr.rank_port = ip, port
        mgr.request_status = {}
        mgr.failure_lock = threading.Lock()
        mgr.failure_records = {}
        mgr.bootstrap_timeout = 300
        mgr.req_to_decode_prefix_len = {}
        mgr.transfer_infos = {}
        mgr._deferred_ack_targets = {}
        mgr._deferred_ack_poisoned_rooms = set()
        mgr._staging_outstanding = {}
        mgr._status_lock = threading.Lock()
        mgr._staging_lock = threading.Lock()
        mgr.enable_trace = False
        mgr.enable_staging = False
        mgr.is_dummy_cp_rank = False
        mgr.is_mla_backend = False
        mgr.enable_deferred_decode_kv_release = True
        mgr.prefill_response_tracker = {}
        mgr.required_prefill_response_num_table = {}
        mgr._prefill_unique_rank = Mock(return_value=0)
        mgr._send_multipart_locked = lambda endpoint, msg, **kw: self.wire.append(
            (endpoint, msg)
        )
        return mgr

    def sender(self, room=ROOM):
        return MooncakeKVSender(self.prefill, "prefill:8998", room)

    def metadata(
        self,
        room=ROOM,
        *,
        dummy=False,
        session="decode-session",
        endpoint=DECODE,
        required=1,
    ):
        """What a decode rank sends after pre-allocating KV for ``room``;
        ``required`` is the room's required_dst_info_num (decode fan-in)."""
        if dummy:
            kv, aux = b"", b""
        else:
            kv, aux = np.array([3, 4], dtype=np.int32).tobytes(), b"0"
        return [
            str(room).encode("ascii"),
            endpoint[0].encode("ascii"),
            str(endpoint[1]).encode("ascii"),
            session.encode("ascii"),
            kv,
            aux,
            pack_int_lists([], "i"),
            str(required).encode("ascii"),
        ]

    def run_bootstrap_thread(self, *messages):
        """Feed ``messages`` through the production prefill bootstrap thread."""
        pending = deque(messages)
        mgr = self.prefill
        mgr._stopped = False
        mgr._worker_threads = []
        mgr.server_socket = None

        def recv():
            if pending:
                return pending.popleft()
            mgr._stopped = True
            return None

        mgr._make_worker_recv = lambda socket: recv
        mgr.start_prefill_thread()
        for thread in mgr._worker_threads:
            thread.join(timeout=5)
            self.assertFalse(thread.is_alive())

    def decode_waits(self, room=ROOM):
        """Decode pre-allocated KV and sent its metadata (send_metadata)."""
        self.decode.request_status[room] = KVPoll.WaitingForInput
        self.decode.prefill_response_tracker[room] = set()
        self.decode.required_prefill_response_num_table[room] = 1

    def flush_to_decode(self):
        delivered = 0
        while self.wire:
            endpoint, msg = self.wire.popleft()
            self.assertEqual(endpoint, "tcp://decode:2")
            room, status, rank, reason = self.decode.parse_kv_status_message(msg)
            self.decode.apply_prefill_status(
                bootstrap_room=room,
                status=status,
                prefill_rank=rank,
                failure_reason=reason,
            )
            delivered += 1
        return delivered

    def carry_reasons(self):
        """Mooncake's legacy status wire has no reason frame, so decode records
        its default reason. Turn the frame on (as NIXL's wire has it) to see the
        reason prefill hands to the wire."""
        self.prefill.kv_status_msg_carries_reason = True
        self.decode.kv_status_msg_carries_reason = True

    def fail_by_bootstrap_timeout(self, sender):
        self.prefill.bootstrap_timeout = 0
        self.assertEqual(sender.poll(), KVPoll.Failed)
        with self.assertRaises(KVTransferError):
            sender.failure_exception()  # what handle_bootstrap_failure does

    def pp_store(self):
        """A PP0 consensus store: it keeps its map local, no replication."""
        store = PPConsensusStore.__new__(PPConsensusStore)
        store._pp_rank = 0
        store._local_map = {}
        store._peer_map = {}
        store._cache_lock = threading.Lock()
        return store

    def assert_room_gone_on_prefill(self, room=ROOM):
        self.assertNotIn(room, self.prefill.request_status)
        self.assertNotIn(room, self.prefill.transfer_infos)
        self.assertNotIn(room, self.prefill.req_to_decode_prefix_len)


class TestLateMetadata(PrefillFailureNoticeTestCase):
    def test_late_metadata_after_bootstrap_timeout_fails_decode_at_once(self):
        self.carry_reasons()
        self.fail_by_bootstrap_timeout(self.sender())
        self.assertEqual(list(self.wire), [])  # decode is not known yet

        self.decode_waits()
        self.run_bootstrap_thread(self.metadata())

        self.assert_room_gone_on_prefill()
        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(self.decode.request_status[ROOM], KVPoll.Failed)
        # The recorded reason, not a generic one.
        self.assertIn("timed out", self.decode.failure_records[ROOM])
        self.assertIn("KVPoll.Bootstrapping", self.decode.failure_records[ROOM])

    def test_late_metadata_under_pp_drops_the_room_from_the_store(self):
        store = self.pp_store()
        self.prefill.request_status = store
        self.fail_by_bootstrap_timeout(self.sender())
        self.assertEqual(store._local_map, {})

        self.decode_waits()
        self.run_bootstrap_thread(self.metadata())

        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(self.decode.request_status[ROOM], KVPoll.Failed)
        self.assertEqual(store._local_map, {})
        self.assert_room_gone_on_prefill()

    def test_without_the_notice_late_metadata_reopens_the_room(self):
        """The pre-existing behaviour the notice replaces, pinned so a change
        to it is noticed: nothing reaches decode, and an ownerless room stays."""
        self.prefill.failed_rooms = None
        self.fail_by_bootstrap_timeout(self.sender())
        self.run_bootstrap_thread(self.metadata())
        self.assertEqual(self.prefill.request_status[ROOM], KVPoll.WaitingForInput)
        self.assertIn(ROOM, self.prefill.transfer_infos)
        self.assertEqual(list(self.wire), [])

    def test_recheck_under_pp_pops_the_opened_room_as_clear_does(self):
        """The re-check after recording: the room failed between the check
        before recording and the recording, so the metadata opened it."""
        store = self.pp_store()
        self.prefill.request_status = store
        self.run_bootstrap_thread(self.metadata())
        self.assertEqual(store._local_map, {ROOM: KVPoll.WaitingForInput})
        store[_pp_abort_key(ROOM)] = 1
        store[_pp_held_key(ROOM)] = 1
        info = self.prefill.transfer_infos[ROOM]["decode-session"]
        self.prefill.failed_rooms.add(ROOM, "Aborted by AbortReq.")
        self.prefill._drop_metadata_for_failed_room(ROOM, "decode-session", info)
        self.assertEqual(len(self.wire), 1)
        self.assertEqual(store._local_map, {})
        self.assert_room_gone_on_prefill()

    def test_duplicate_late_metadata_is_answered_once(self):
        self.fail_by_bootstrap_timeout(self.sender())
        self.decode_waits()
        self.run_bootstrap_thread(self.metadata(), self.metadata())
        self.assertEqual(self.flush_to_decode(), 1)
        self.assert_room_gone_on_prefill()

    def test_dummy_destination_gets_no_status(self):
        self.fail_by_bootstrap_timeout(self.sender())
        self.run_bootstrap_thread(self.metadata(dummy=True))
        self.assertEqual(list(self.wire), [])
        self.assert_room_gone_on_prefill()

    def test_expired_failure_is_forgotten(self):
        clock = FakeClock()
        self.prefill.failed_rooms = FailedRoomTable(
            ttl_s=10, max_entries=16, clock=clock
        )
        self.fail_by_bootstrap_timeout(self.sender())
        clock.now += 11
        self.run_bootstrap_thread(self.metadata())
        self.assertEqual(list(self.wire), [])
        self.assertEqual(self.prefill.request_status[ROOM], KVPoll.WaitingForInput)

    def test_a_new_sender_reclaims_the_room(self):
        self.fail_by_bootstrap_timeout(self.sender())
        self.prefill.bootstrap_timeout = 300
        sender = self.sender()  # a later request reusing the room
        self.run_bootstrap_thread(self.metadata())
        self.assertEqual(list(self.wire), [])
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)

    def test_reused_room_metadata_before_its_sender_is_answered_failed(self):
        """The documented assumption that a room number is not reused within
        the table's TTL, pinned: decode metadata of a later request reusing a
        remembered room that beats its sender is answered Failed, and the
        sender that follows waits for metadata that does not come."""
        self.fail_by_bootstrap_timeout(self.sender())
        self.prefill.bootstrap_timeout = 300
        self.decode_waits()
        self.run_bootstrap_thread(self.metadata())  # the later request's decode
        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(self.decode.request_status[ROOM], KVPoll.Failed)
        self.assert_room_gone_on_prefill()
        sender = self.sender()  # its sender; the stale entry goes now
        self.assertIsNone(self.prefill.failed_rooms.reason(ROOM))
        self.assertEqual(sender.poll(), KVPoll.Bootstrapping)

    def test_normal_early_metadata_still_opens_the_room(self):
        """Metadata that beats its sender is the normal early-policy path."""
        self.run_bootstrap_thread(self.metadata())
        self.assertEqual(self.prefill.request_status[ROOM], KVPoll.WaitingForInput)
        sender = self.sender()
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)
        self.assertEqual(list(self.wire), [])


class TestKnownDecode(PrefillFailureNoticeTestCase):
    def bootstrapped_sender(self):
        sender = self.sender()
        self.run_bootstrap_thread(self.metadata())
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)
        self.decode_waits()
        return sender

    def test_abort_tells_decode_once(self):
        sender = self.bootstrapped_sender()
        sender.abort()
        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(self.decode.request_status[ROOM], KVPoll.Failed)
        sender.clear()
        self.assertEqual(list(self.wire), [])
        self.assert_room_gone_on_prefill()

    def test_abort_with_the_notice_off_tells_decode_as_before(self):
        """An abort already tells the known decode endpoints without the
        notice; nothing is remembered and clear() adds nothing."""
        self.prefill.failed_rooms = None
        sender = self.bootstrapped_sender()
        sender.abort()
        self.assertEqual(self.flush_to_decode(), 1)
        sender.clear()
        self.assertEqual(list(self.wire), [])

    def test_abort_reports_an_earlier_root_cause(self):
        """An abort that lands after a recorded failure keeps that root cause,
        and decode receives it."""
        self.carry_reasons()
        sender = self.bootstrapped_sender()
        self.prefill.record_failure(ROOM, "Transfer worker failed: boom")
        sender.abort()
        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(
            self.decode.failure_records[ROOM], "Transfer worker failed: boom"
        )
        self.assertEqual(
            self.prefill.failed_rooms.reason(ROOM), "Transfer worker failed: boom"
        )

    def test_failure_found_by_poll_tells_decode_on_clear(self):
        self.carry_reasons()
        sender = self.bootstrapped_sender()
        self.prefill.record_failure(ROOM, "KV transfer failed")
        self.prefill.update_status(ROOM, KVPoll.Failed)
        self.assertEqual(sender.poll(), KVPoll.Failed)
        with self.assertRaises(KVTransferError):
            sender.failure_exception()
        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(self.decode.request_status[ROOM], KVPoll.Failed)
        self.assertEqual(self.decode.failure_records[ROOM], "KV transfer failed")

    def test_transfer_failure_is_not_repeated_on_clear(self):
        sender = self.bootstrapped_sender()
        self.prefill.conclude_failure(bootstrap_room=ROOM, failure_reason="boom")
        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(sender.poll(), KVPoll.Failed)
        with self.assertRaises(KVTransferError):
            sender.failure_exception()
        self.assertEqual(list(self.wire), [])  # conclude_failure's own message

    def test_concluded_failure_marks_the_room_failed_before_the_table(self):
        """The bootstrap thread's re-check pops a WaitingForInput room as one
        no sender owns. One that runs as conclude_transfer adds the room to
        the table must find this live sender's room Failed and leave it."""
        sender = self.bootstrapped_sender()
        info = self.prefill.transfer_infos[ROOM]["decode-session"]
        table = self.prefill.failed_rooms
        add = table.add

        def add_then_recheck(room, reason):
            add(room, reason)
            self.prefill._drop_metadata_for_failed_room(ROOM, "decode-session", info)

        with patch.object(table, "add", side_effect=add_then_recheck):
            self.prefill.conclude_failure(bootstrap_room=ROOM, failure_reason="boom")
        self.assertEqual(self.prefill.request_status.get(ROOM), KVPoll.Failed)
        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(sender.poll(), KVPoll.Failed)

    def test_success_sends_no_failure(self):
        sender = self.bootstrapped_sender()
        self.prefill.conclude_transfer(bootstrap_room=ROOM, status=KVPoll.Success)
        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(self.decode.request_status[ROOM], KVPoll.Success)
        self.assertEqual(sender.poll(), KVPoll.Success)
        sender.clear()
        self.assertEqual(list(self.wire), [])
        self.assertEqual(len(self.prefill.failed_rooms), 0)

    def succeed_with_a_chunk_counted(self):
        """The worker sent Success while a chunk of the room is still counted:
        the last chunk before its decrement, or with staging a deferred one."""
        self.prefill.note_send_enqueued(ROOM)
        self.prefill._staging_outstanding[ROOM] = 1
        self.prefill.conclude_transfer(bootstrap_room=ROOM, status=KVPoll.Success)
        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(self.decode.request_status[ROOM], KVPoll.Success)

    def test_abort_after_success_does_not_undo_decode(self):
        """Without staging, Success follows every write: a client abort racing
        it must not flip decode's Success, nor remember the room as failed."""
        sender = self.bootstrapped_sender()
        self.succeed_with_a_chunk_counted()
        sender.abort()
        # The abort got past the landed-transfer early return.
        self.assertEqual(self.prefill.request_status[ROOM], KVPoll.Failed)
        sender.clear()
        self.assertEqual(list(self.wire), [])
        self.assertEqual(self.decode.request_status[ROOM], KVPoll.Success)
        self.assertIsNone(self.prefill.failed_rooms.reason(ROOM))

    def test_abort_after_success_with_staging_tells_decode(self):
        """With staging, Success can precede a deferred chunk decode still
        waits for: the abort tells decode once, as with the notice off, and
        the room is not remembered as failed."""
        self.prefill.enable_staging = True
        sender = self.bootstrapped_sender()
        self.succeed_with_a_chunk_counted()
        sender.abort()
        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(self.decode.request_status[ROOM], KVPoll.Failed)
        sender.clear()
        self.assertEqual(list(self.wire), [])
        self.assertIsNone(self.prefill.failed_rooms.reason(ROOM))
        self.assert_room_gone_on_prefill()

    def test_another_ranks_failure_after_local_success_tells_decode(self):
        """A failure another rank reported (no local record) makes a room this
        rank concluded Success enter the table, and decode gets Failed after
        this rank's Success. Harmless: decode fails the request on the other
        rank's failure anyway."""
        sender = self.bootstrapped_sender()
        self.prefill.conclude_transfer(bootstrap_room=ROOM, status=KVPoll.Success)
        self.assertEqual(self.flush_to_decode(), 1)
        with self.assertRaises(KVTransferError) as ctx:
            sender.failure_exception()
        self.assertTrue(ctx.exception.is_from_another_rank)
        self.assertEqual(len(self.wire), 1)
        self.assertIsNotNone(self.prefill.failed_rooms.reason(ROOM))

    def test_abort_of_a_cleared_sender_marks_nothing(self):
        sender = self.bootstrapped_sender()
        self.prefill.conclude_transfer(bootstrap_room=ROOM, status=KVPoll.Success)
        self.flush_to_decode()
        self.assertEqual(sender.poll(), KVPoll.Success)
        sender.clear()
        sender.abort()
        self.assertEqual(len(self.prefill.failed_rooms), 0)
        self.assertEqual(list(self.wire), [])

    def test_in_flight_write_without_deferred_release_is_not_told(self):
        """Decode would free pages a write may still reach; it keeps its
        waiting timeout, as with the notice off, even after clear()."""
        self.prefill.enable_deferred_decode_kv_release = False
        sender = self.bootstrapped_sender()
        self.prefill.note_send_enqueued(ROOM)
        sender.abort()
        sender.clear()
        self.assertEqual(list(self.wire), [])

    def test_in_flight_write_with_deferred_release_is_told(self):
        """Decode holds the pages until prefill's drain ACK, so it may know."""
        sender = self.bootstrapped_sender()
        self.prefill.note_send_enqueued(ROOM)
        sender.abort()
        self.assertEqual(self.flush_to_decode(), 1)

    def test_clear_and_late_metadata_race_tells_decode_once(self):
        """Either order of the scheduler-side failure and the bootstrap-thread
        check reaches the endpoint exactly once."""
        sender = self.sender()
        self.run_bootstrap_thread(self.metadata())
        info = self.prefill.transfer_infos[ROOM]["decode-session"]
        # The scheduler fails the room (its notice collects the endpoint)...
        sender.abort()
        # ...and the bootstrap thread checks the same metadata afterwards.
        self.prefill._drop_metadata_for_failed_room(ROOM, "decode-session", info)
        sender.clear()
        self.assertEqual(len(self.wire), 1)
        # The other order: the bootstrap thread checks between the scheduler
        # marking the room failed and its notice collecting the endpoints.
        self.wire.clear()
        sender = self.sender()  # a new request; the room is no longer failed
        self.run_bootstrap_thread(self.metadata())
        info = self.prefill.transfer_infos[ROOM]["decode-session"]
        self.prefill.update_status(ROOM, KVPoll.Failed)
        self.prefill.failed_rooms.add(ROOM, "Aborted by AbortReq.")
        self.prefill._drop_metadata_for_failed_room(ROOM, "decode-session", info)
        self.assertEqual(len(self.wire), 1)
        sender.abort()
        sender.clear()
        self.assertEqual(len(self.wire), 1)
        self.assert_room_gone_on_prefill()


class TestFanIn(PrefillFailureNoticeTestCase):
    """Two decode endpoints feed one room (required_dst_info_num = 2), and the
    deferred decode KV release is off. A's metadata arrived, B's has not, and
    the room's last send is held until B's arrives."""

    def setUp(self):
        super().setUp()
        self.prefill.disaggregation_mode = DisaggregationMode.PREFILL
        self.prefill.enable_deferred_decode_kv_release = False
        self.prefill.transfer_queues = [queue.Queue()]

    def endpoints_told(self):
        return [endpoint for endpoint, _ in self.wire]

    def half_bootstrapped_sender_with_a_held_send(self):
        sender = self.sender()
        self.run_bootstrap_thread(self.metadata(session="a:1", required=2))
        self.assertEqual(sender.poll(), KVPoll.Bootstrapping)
        self.decode_waits()
        self.prefill.add_transfer_request(
            ROOM,
            np.array([1, 2], dtype=np.int32),
            slice(0, 2),
            is_last_chunk=True,
            aux_index=0,
        )
        self.assertEqual(self.prefill.send_counts(ROOM), (1, 0))
        self.assertEqual(self.prefill.sends_in_worker(ROOM), 0)
        self.assertTrue(self.prefill.transfer_queues[0].empty())
        return sender

    def test_abort_with_a_held_send_tells_the_known_endpoint(self):
        """Nothing reached decode's pages: A is told at once, as with the
        notice off, and B's late metadata is answered."""
        sender = self.half_bootstrapped_sender_with_a_held_send()
        sender.abort()
        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(self.decode.request_status[ROOM], KVPoll.Failed)
        sender.clear()
        self.assertEqual(list(self.wire), [])
        self.run_bootstrap_thread(
            self.metadata(session="b:2", endpoint=DECODE_B, required=2)
        )
        self.assertEqual(self.endpoints_told(), ["tcp://decode-b:3"])
        self.assertTrue(self.prefill.transfer_queues[0].empty())
        self.assert_room_gone_on_prefill()

    def test_held_send_dropped_for_the_failed_room_does_not_block_the_notice(self):
        sender = self.half_bootstrapped_sender_with_a_held_send()
        self.prefill.bootstrap_timeout = 0
        self.assertEqual(sender.poll(), KVPoll.Failed)
        self.prefill._queue_held_sends(ROOM)  # drops the held send
        # The page-move accounting still counts it queued.
        self.assertEqual(self.prefill.send_counts(ROOM), (1, 0))
        self.assertEqual(self.prefill.sends_in_worker(ROOM), 0)
        with self.assertRaises(KVTransferError):
            sender.failure_exception()
        self.assertEqual(self.flush_to_decode(), 1)
        self.assertEqual(self.decode.request_status[ROOM], KVPoll.Failed)
        self.assertTrue(self.prefill.transfer_queues[0].empty())

    def test_abort_after_the_held_send_reached_the_worker_is_not_told(self):
        """B's metadata queued the held send: a write may now reach decode's
        pages, so without the deferred release decode is not told."""
        sender = self.half_bootstrapped_sender_with_a_held_send()
        self.run_bootstrap_thread(
            self.metadata(session="b:2", endpoint=DECODE_B, required=2)
        )
        self.assertEqual(sender.poll(), KVPoll.WaitingForInput)
        self.assertEqual(self.prefill.transfer_queues[0].qsize(), 1)
        self.assertEqual(self.prefill.sends_in_worker(ROOM), 1)
        sender.abort()
        sender.clear()
        self.assertEqual(list(self.wire), [])


NOTICE_ENV = envs.SGLANG_DISAGGREGATION_NOTIFY_DECODE_ON_PREFILL_FAILURE
TTL_ENV = envs.SGLANG_DISAGGREGATION_FAILED_ROOM_TTL
MAX_ENTRIES_ENV = envs.SGLANG_DISAGGREGATION_FAILED_ROOM_MAX_ENTRIES
CONN_LOGGER = "sglang.srt.disaggregation.common.conn"


class TestStartupCondition(CustomTestCase):
    """Which managers build the failed-room table at startup."""

    def manager(self, **overrides):
        mgr = MooncakeKVManager.__new__(MooncakeKVManager)
        mgr.disaggregation_mode = DisaggregationMode.PREFILL
        mgr.deferred_bootstrap = None
        mgr.enable_deferred_decode_kv_release = True
        mgr.transfer_backend = "mooncake"
        for name, value in overrides.items():
            setattr(mgr, name, value)
        return mgr

    def test_off_by_default(self):
        with patch.dict(os.environ):
            os.environ.pop(NOTICE_ENV.name, None)
            self.assertFalse(NOTICE_ENV.get())
            self.assertIsNone(self.manager()._make_failed_room_table())

    def test_mooncake_prefill_builds_the_table(self):
        with NOTICE_ENV.override(True), self.assertNoLogs(CONN_LOGGER, "WARNING"):
            table = self.manager()._make_failed_room_table()
        self.assertIsInstance(table, FailedRoomTable)

    def test_decode_builds_nothing(self):
        mgr = self.manager(disaggregation_mode=DisaggregationMode.DECODE)
        with NOTICE_ENV.override(True), self.assertNoLogs(CONN_LOGGER, "WARNING"):
            self.assertIsNone(mgr._make_failed_room_table())

    def test_other_backend_logs_and_builds_nothing(self):
        mgr = SimpleNamespace(
            disaggregation_mode=DisaggregationMode.PREFILL,
            supports_prefill_failure_notice=False,
            deferred_bootstrap=None,
            enable_deferred_decode_kv_release=True,
            transfer_backend="nixl",
        )
        with NOTICE_ENV.override(True), self.assertLogs(CONN_LOGGER, "WARNING") as logs:
            self.assertIsNone(CommonKVManager._make_failed_room_table(mgr))
        self.assertIn("nixl", logs.output[0])

    def test_prefill_complete_logs_and_builds_nothing(self):
        mgr = self.manager(deferred_bootstrap=object())
        with NOTICE_ENV.override(True), self.assertLogs(CONN_LOGGER, "WARNING") as logs:
            self.assertIsNone(mgr._make_failed_room_table())
        self.assertIn("prefill_complete", logs.output[0])

    def test_without_deferred_release_warns_and_builds(self):
        mgr = self.manager(enable_deferred_decode_kv_release=False)
        with NOTICE_ENV.override(True), self.assertLogs(CONN_LOGGER, "WARNING") as logs:
            table = mgr._make_failed_room_table()
        self.assertIsInstance(table, FailedRoomTable)
        self.assertIn("DEFERRED_DECODE_KV_RELEASE", logs.output[0])

    def test_non_positive_bounds_raise_naming_the_env_var(self):
        for env in (TTL_ENV, MAX_ENTRIES_ENV):
            with (
                self.subTest(env=env.name),
                NOTICE_ENV.override(True),
                env.override(0),
                self.assertRaisesRegex(ValueError, env.name),
            ):
                self.manager()._make_failed_room_table()

    def test_hooks_are_no_ops_without_a_table(self):
        self.assertTrue(MooncakeKVManager.supports_prefill_failure_notice)
        self.assertIsNone(MooncakeKVManager.failed_rooms)
        manager = MooncakeKVManager.__new__(MooncakeKVManager)
        manager.notify_prefill_failure(ROOM, "x")
        self.assertFalse(
            manager.answer_failed_room_metadata(ROOM, DECODE, is_dummy=False)
        )


if __name__ == "__main__":
    unittest.main()
