"""Format fingerprint and payload checksum for HiCacheFile pages.

A HiCacheFile page is raw host-pool bytes. Its key names the token chain, the
model and the KV dtype, but not how the bytes are laid out: three host layouts
of one pool have the same byte count in different orders, so a file written
under one layout passes the size check when read under another. A page whose
data blocks never reached the disk after a crash has the right size too.

With integrity enabled every file ends in a fixed footer::

    offset size field
    0      8    magic            b"SGLHCF\\x00\\x01"
    8      2    footer version   1
    10     2    checksum algo    1 = zlib.crc32 of the payload
    12     4    flags            0 (reserved)
    16     8    payload length   bytes before the footer
    24     16   fingerprint      sha256 prefix of the host pool's format fields
    40     8    key digest       sha256 prefix of the suffixed storage key
    48     4    payload checksum
    52     8    reserved         zero
    60     4    footer checksum  zlib.crc32 of bytes 0..59

The footer sits after the payload so the payload still reads straight into the
destination page. This module has no torch dependency.
"""

from __future__ import annotations

import hashlib
import json
import logging
import struct
import threading
import time
import zlib
from typing import Any, Dict, Mapping, Optional

logger = logging.getLogger(__name__)

MAGIC = b"SGLHCF\x00\x01"
FOOTER_VERSION = 1
ALGO_CRC32 = 1

_BODY = struct.Struct("<8sHHIQ16s8sI8x")
_CRC = struct.Struct("<I")
FOOTER_SIZE = _BODY.size + _CRC.size
assert FOOTER_SIZE == 64

# Mismatch kinds, one counter each.
LEGACY = "legacy"  # size equals the bare payload: written without a footer
SIZE = "size"  # any other unexpected file size
SHORT_READ = "short_read"
MAGIC_MISMATCH = "magic"
FOOTER_CHECKSUM = "footer_checksum"
VERSION = "version"
ALGO = "algo"
PAYLOAD_LENGTH = "payload_length"
FINGERPRINT = "fingerprint"
KEY = "key"
CHECKSUM = "checksum"
MISMATCH_KINDS = (
    LEGACY,
    SIZE,
    SHORT_READ,
    MAGIC_MISMATCH,
    FOOTER_CHECKSUM,
    VERSION,
    ALGO,
    PAYLOAD_LENGTH,
    FINGERPRINT,
    KEY,
    CHECKSUM,
)

# Host pool attributes that decide how a page's bytes are interpreted. Absent
# attributes are skipped, so one list serves every pool type. Capacity, device,
# pinning and allocator are deliberately left out: they differ between
# deployments that can share files without changing a page's bytes.
FINGERPRINT_ATTRS = (
    "layout",
    "dtype",
    "page_size",
    "storage_page_span",
    "storage_pages_per_key",
    "dcp_size",
    "layer_num",
    "target_layer_num",
    "start_layer",
    "end_layer",
    "size_per_token",
    # MHA
    "head_num",
    "head_dim",
    "v_head_dim",
    "head_group_num",
    # MLA
    "kv_lora_rank",
    "qk_rope_head_dim",
    "kv_cache_dim",
    "override_kv_cache_dim",
    "_v_dtype",
    # DSA index-K
    "indexer_dtype",
    "indexer_page_stride_size",
    # Mamba / KDA state
    "num_mamba_layers",
    "conv_dtype",
    "temporal_dtype",
    "conv_state_shapes",
    "temporal_state_shape",
    # pool-declared format markers
    "storage_format_tag",
    "stores_page_envelope",
)


def _normalize(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):  # torch.Size is a tuple
        return [_normalize(v) for v in value]
    return str(value)  # torch.dtype and anything else


def pool_fingerprint_fields(pool: Any, identity: Optional[str] = None) -> Dict:
    """The format fields of one host pool, plus an optional deployment identity."""
    fields: Dict[str, Any] = {
        "footer_version": FOOTER_VERSION,
        "pool_class": None if pool is None else type(pool).__name__,
    }
    if pool is not None:
        for name in FINGERPRINT_ATTRS:
            try:
                value = getattr(pool, name)
            except Exception:
                continue
            if callable(value):
                continue
            fields[name] = _normalize(value)
    if identity:
        fields["identity"] = identity
    return fields


def fingerprint_digest(fields: Mapping[str, Any]) -> bytes:
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).digest()[:16]


def key_digest(suffixed_key: str) -> bytes:
    return hashlib.sha256(suffixed_key.encode()).digest()[:8]


def payload_checksum(buf) -> int:
    """CRC32 of a C-contiguous buffer. CPython releases the GIL above 5 KiB."""
    return zlib.crc32(buf) & 0xFFFFFFFF


def encode_footer(
    payload_length: int, fingerprint: bytes, key: bytes, checksum: int
) -> bytes:
    body = _BODY.pack(
        MAGIC, FOOTER_VERSION, ALGO_CRC32, 0, payload_length, fingerprint, key, checksum
    )
    return body + _CRC.pack(zlib.crc32(body) & 0xFFFFFFFF)


def check_footer(
    footer: bytes,
    *,
    payload,
    payload_length: int,
    fingerprint: bytes,
    key: bytes,
) -> Optional[str]:
    """Return None when the page is valid, else the first mismatch kind.

    The payload checksum is computed last, only after every cheap field agreed.
    """
    if len(footer) != FOOTER_SIZE:
        return SHORT_READ
    body = footer[: _BODY.size]
    if body[:8] != MAGIC:
        return MAGIC_MISMATCH
    (stored_footer_crc,) = _CRC.unpack(footer[_BODY.size :])
    if zlib.crc32(body) & 0xFFFFFFFF != stored_footer_crc:
        return FOOTER_CHECKSUM
    _, version, algo, _, length, stored_fp, stored_key, stored_crc = _BODY.unpack(body)
    if version != FOOTER_VERSION:
        return VERSION
    if algo != ALGO_CRC32:
        return ALGO
    if length != payload_length:
        return PAYLOAD_LENGTH
    if stored_fp != fingerprint:
        return FINGERPRINT
    if stored_key != key:
        return KEY
    if payload_checksum(payload) != stored_crc:
        return CHECKSUM
    return None


class IntegrityStats:
    """Thread-safe counters with bounded logging.

    The first ``first_n`` mismatches of each kind are logged one by one; after
    that a summary is logged at most once per ``summary_interval`` seconds.
    """

    def __init__(
        self,
        name: str = "HiCacheFile",
        first_n: int = 5,
        summary_interval: float = 60.0,
        clock=time.monotonic,
    ):
        self._name = name
        self._first_n = first_n
        self._interval = summary_interval
        self._clock = clock
        self._lock = threading.Lock()
        self.counts: Dict[str, int] = {kind: 0 for kind in MISMATCH_KINDS}
        self.verified = 0
        self.written = 0
        self.discarded = 0
        self.discard_failed = 0
        self._pending = 0
        self._last_summary = clock()

    def record_ok(self) -> None:
        with self._lock:
            self.verified += 1

    def record_written(self) -> None:
        with self._lock:
            self.written += 1

    def record_discard(self, ok: bool) -> None:
        with self._lock:
            if ok:
                self.discarded += 1
            else:
                self.discard_failed += 1

    def record_mismatch(self, kind: str, key: str) -> None:
        summary = None
        with self._lock:
            self.counts[kind] = self.counts.get(kind, 0) + 1
            nth = self.counts[kind]
            if nth > self._first_n:
                self._pending += 1
                now = self._clock()
                if now - self._last_summary >= self._interval:
                    summary = (self._pending, dict(self.counts), self.verified)
                    self._pending = 0
                    self._last_summary = now
        if nth <= self._first_n:
            logger.warning(
                "%s integrity: page %s failed verification (%s), treated as a miss "
                "(%d/%d of this kind logged individually).",
                self._name,
                key,
                kind,
                nth,
                self._first_n,
            )
        elif summary is not None:
            pending, counts, verified = summary
            logger.warning(
                "%s integrity: %d more failed pages since the last summary; "
                "totals by kind %s; verified pages %d.",
                self._name,
                pending,
                {k: v for k, v in counts.items() if v},
                verified,
            )

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "mismatch": dict(self.counts),
                "verified": self.verified,
                "written": self.written,
                "discarded": self.discarded,
                "discard_failed": self.discard_failed,
            }
