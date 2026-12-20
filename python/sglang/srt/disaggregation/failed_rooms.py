"""Failed-room table for prefill/decode disaggregation.

``FailedRoomTable`` holds the bootstrap rooms a prefill server failed (bootstrap
timeout, abort, transfer failure), kept for a bounded time.
Under the ``early`` allocation policy prefill does not know a decode peer until
the peer pre-allocates KV and sends its metadata. When that metadata arrives
for a room prefill already failed, the prefill answers with ``KVPoll.Failed`` at
once, so decode frees the pages instead of holding them for
``SGLANG_DISAGGREGATION_WAITING_TIMEOUT``. The table also remembers which decode
endpoints the failure notice already covered, so the notice paths do not tell
an endpoint twice.

It depends on nothing beyond the standard library, so it can be tested without
torch.
"""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Optional, Set, Tuple

Endpoint = Tuple[str, int]


@dataclass(slots=True)
class _FailedRoom:
    expires_at: float
    reason: str
    notified: Set[Endpoint] = field(default_factory=set)


class FailedRoomTable:
    """Rooms this prefill failed, kept until ``ttl_s`` passes or the table holds
    ``max_entries`` newer rooms. Safe to use from the scheduler thread and the
    transfer and bootstrap threads at once.

    Entries expire in insertion order because every entry gets the same TTL, so
    an ``OrderedDict`` gives O(1) expiry from the front.
    """

    def __init__(
        self,
        ttl_s: float,
        max_entries: int,
        clock: Callable[[], float] = time.monotonic,
    ):
        if ttl_s <= 0:
            raise ValueError(f"ttl_s must be positive, got {ttl_s}")
        if max_entries <= 0:
            raise ValueError(f"max_entries must be positive, got {max_entries}")
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self._clock = clock
        self._rooms: OrderedDict[int, _FailedRoom] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            self._expire(self._clock())
            return len(self._rooms)

    def add(self, room: int, reason: str) -> None:
        """Record that prefill failed ``room``. A room already recorded keeps its
        first reason and its notified endpoints, and its TTL restarts."""
        now = self._clock()
        with self._lock:
            entry = self._rooms.pop(room, None)
            if entry is None:
                entry = _FailedRoom(expires_at=0.0, reason=reason)
            entry.expires_at = now + self.ttl_s
            self._rooms[room] = entry
            self._expire(now)
            while len(self._rooms) > self.max_entries:
                self._rooms.popitem(last=False)

    def discard(self, room: int) -> None:
        """Forget ``room``: a new request now owns it."""
        with self._lock:
            self._rooms.pop(room, None)

    def reason(self, room: int) -> Optional[str]:
        """The recorded reason while ``room`` is failed, else None."""
        with self._lock:
            entry = self._live(room)
            return None if entry is None else entry.reason

    def claim(self, room: int, endpoints: Iterable[Endpoint]) -> List[Endpoint]:
        """Mark ``endpoints`` as told about ``room`` and return those not told
        before. Returns [] when ``room`` is not failed."""
        with self._lock:
            entry = self._live(room)
            if entry is None:
                return []
            fresh = []
            for endpoint in endpoints:
                if endpoint not in entry.notified:
                    entry.notified.add(endpoint)
                    fresh.append(endpoint)
            return fresh

    def _live(self, room: int) -> Optional[_FailedRoom]:
        entry = self._rooms.get(room)
        if entry is None:
            return None
        if entry.expires_at <= self._clock():
            del self._rooms[room]
            return None
        return entry

    def _expire(self, now: float) -> None:
        while self._rooms:
            room, entry = next(iter(self._rooms.items()))
            if entry.expires_at > now:
                return
            del self._rooms[room]
