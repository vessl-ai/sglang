"""HiCacheFile with real host pools: byte-exact round trips and page integrity.

A HiCacheFile page is the raw bytes of one host-pool page. Its file name holds
the token chain, the model and the KV dtype but not the host layout, and the
three layouts of a pool have the same byte count in different orders. Before
the integrity footer, a page written under ``page_first`` was read back under
``layer_first`` (``--hicache-io-backend`` or ``--hicache-mem-layout`` changed,
same directory) as valid KV, and a zero-filled page of the right size (data
blocks lost in a crash) passed the size check too.

These tests fill pages with random bytes (constants hide token/layer
permutations), go through ``HiCacheFile`` with the real MLA, MHA, DSA index-K
and Mamba host pools, and compare bytes. With ``integrity`` on, every damaged,
foreign or footerless page must be a miss that leaves the host pool untouched
and is removed so the next write replaces it.

Pure CPU test; no server, no CUDA.
"""

import logging
import os
import shutil
import tempfile
import unittest
from unittest import mock

import torch

from sglang.srt.mem_cache import hicache_file_integrity as l3_integrity
from sglang.srt.mem_cache.device_pool_info import (
    IndexKeyBufferInfo,
    IndexKeyLayout,
    MambaStateBufferInfo,
)
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MLATokenToKVPool
from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

PAGE = 4
LAYERS = 3
LAYOUTS = ("layer_first", "page_first", "page_first_direct")
_ENV_VARS = (
    "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR",
    "SGLANG_HICACHE_FILE_BACKEND_INTEGRITY",
    "SGLANG_HICACHE_FILE_BACKEND_INTEGRITY_IDENTITY",
    "SGLANG_HICACHE_FILE_BACKEND_FSYNC",
)


def _mla_host(layout):
    device = MLATokenToKVPool(
        size=8 * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        kv_lora_rank=8,
        qk_rope_head_dim=4,
        layer_num=LAYERS,
        device="cpu",
        enable_memory_saver=False,
    )
    return MLATokenToKVPoolHost(
        device.get_device_pool_infos()[0].buffer_info,
        host_to_device_ratio=2.0,
        host_size=0,
        page_size=PAGE,
        layout=layout,
        pin_memory=False,
        device="cpu",
        device_capacity_tokens=device.size,
        start_layer=device.start_layer,
        end_layer=device.end_layer,
        target_layer_num=device.layer_num,
    )


def _mha_host(layout):
    device = MHATokenToKVPool(
        size=8 * PAGE,
        page_size=PAGE,
        dtype=torch.float16,
        head_num=2,
        head_dim=4,
        layer_num=LAYERS,
        device="cpu",
        enable_memory_saver=False,
    )
    return MHATokenToKVPoolHost(
        buffer_info=device.get_device_pool_infos()[0].buffer_info,
        host_to_device_ratio=2.0,
        host_size=0,
        page_size=PAGE,
        layout=layout,
        pin_memory=False,
        device="cpu",
        device_capacity_tokens=device.size,
        start_layer=device.start_layer,
        end_layer=device.end_layer,
    )


def _indexer_host(anchor, storage_pages_per_key=1):
    page_bytes = IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES.page_bytes(PAGE)
    info = IndexKeyBufferInfo(
        page_size=PAGE,
        buffers=tuple(
            torch.zeros((8, page_bytes), dtype=torch.uint8) for _ in range(2)
        ),
        compress_ratio=1,
        key_layout=IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES,
    )
    return DSAIndexerPoolHost(
        info,
        layer_mapping={0: 0, 1: 1},
        target_device_layer_num=2,
        num_host_pages=anchor.page_num,
        transfer_page_size=anchor.page_size,
        layout=anchor.layout,
        buffer_device="cpu",
        dtype=torch.bfloat16,
        storage_pages_per_key=storage_pages_per_key,
        pin_memory=False,
    )


def _mamba_host(layout="page_first"):
    state = MambaStateBufferInfo(
        temporal=torch.zeros(2, 6, 2, 3, dtype=torch.float32),
        conv=(torch.zeros(2, 6, 4, 5, dtype=torch.bfloat16),),
    )
    return MambaPoolHost(
        state,
        host_to_device_ratio=2,
        host_size=0,
        device_capacity=6,
        layout=layout,
        pin_memory=False,
    )


def _page_bytes(host, index):
    return host.get_data_page(index, flat=True).contiguous().view(torch.uint8).clone()


def _fill_random(host, index, seed):
    dummy = host.get_dummy_flat_data_page()
    nbytes = dummy.numel() * dummy.element_size()
    gen = torch.Generator().manual_seed(seed)
    data = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=gen)
    host.set_from_flat_data_page(index, data.view(dummy.dtype))
    return data


def _mla_logical(flat_bytes, host):
    """[layer][token][dim] view of one flat MLA page, whatever the layout."""
    L, P, D = host.layer_num, host.page_size, host.kv_cache_dim
    t = flat_bytes.view(host.dtype)
    if host.layout == "page_first":
        return t.reshape(P, L, D).transpose(0, 1).contiguous()
    return t.reshape(L, P, D)  # layer_first and page_first_direct


def _restore(backend, host, key, index):
    """What the controller's generic KV path does: scratch read, then commit."""
    page = backend.get(key, host.get_dummy_flat_data_page())
    if page is None:
        return False
    host.set_from_flat_data_page(index, page)
    return True


class _Base(CustomTestCase):
    def setUp(self):
        self._saved_env = {k: os.environ.pop(k, None) for k in _ENV_VARS}
        self.dir = tempfile.mkdtemp(prefix="hicache-integrity-")
        self._hosts = []

    def tearDown(self):
        for host in self._hosts:
            host.destroy()
        shutil.rmtree(self.dir, ignore_errors=True)
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def host(self, make, *args, **kwargs):
        host = make(*args, **kwargs)
        self._hosts.append(host)
        return host

    def backend(self, anchor, sidecars=(), *, integrity, **extra):
        config = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=True,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="integrity-test",
            extra_config={"integrity": integrity, **extra},
        )
        backend = HiCacheFile(config, file_path=self.dir)
        backend.register_mem_pool_host(anchor)
        for name, pool in sidecars:
            backend.register_mem_host_pool_v2(pool, name)
        return backend

    def path(self, backend, key):
        return os.path.join(self.dir, backend._get_suffixed_key(key) + ".bin")


class TestRoundTrip(_Base):
    def test_kv_round_trip_is_byte_exact(self):
        for make in (_mla_host, _mha_host):
            for layout in LAYOUTS:
                for integrity in (False, True):
                    with self.subTest(pool=make.__name__, layout=layout, on=integrity):
                        host = self.host(make, layout)
                        written = _fill_random(host, PAGE, seed=1)
                        writer = self.backend(host, integrity=integrity)
                        key = f"{make.__name__}-{layout}-{integrity}"
                        self.assertTrue(writer.set(key, host.get_data_page(PAGE)))
                        size = os.path.getsize(self.path(writer, key))
                        footer = l3_integrity.FOOTER_SIZE if integrity else 0
                        self.assertEqual(size, written.numel() + footer)

                        reader = self.backend(host, integrity=integrity)
                        self.assertTrue(_restore(reader, host, key, 2 * PAGE))
                        self.assertTrue(
                            torch.equal(_page_bytes(host, 2 * PAGE), written)
                        )

    def test_sidecar_round_trip_is_byte_exact(self):
        cases = (
            ("indexer", lambda a: _indexer_host(a), PoolName.INDEXER, PAGE),
            ("indexer-spk2", lambda a: _indexer_host(a, 2), PoolName.INDEXER, 2 * PAGE),
            ("mamba", lambda a: _mamba_host(), PoolName.MAMBA, 1),
        )
        for label, make, name, span in cases:
            for layout in ("layer_first", "page_first"):
                if name == PoolName.MAMBA and layout == "layer_first":
                    continue
                with self.subTest(pool=label, layout=layout):
                    anchor = self.host(_mla_host, layout)
                    side = make(anchor)
                    self._hosts.append(side)
                    src, dst = 0, 2 * span
                    written = _fill_random(side, src, seed=7)
                    writer = self.backend(anchor, [(name, side)], integrity=True)
                    key = f"side-{label}-{layout}"
                    out = writer.batch_set_v2(
                        [
                            PoolTransfer(
                                name,
                                host_indices=torch.arange(src, src + span),
                                keys=[key],
                            )
                        ]
                    )
                    self.assertEqual(out[name], [True])
                    reader = self.backend(anchor, [(name, side)], integrity=True)
                    got = reader.batch_get_v2(
                        [
                            PoolTransfer(
                                name,
                                host_indices=torch.arange(dst, dst + span),
                                keys=[key],
                            )
                        ]
                    )
                    self.assertEqual(got[name], [True])
                    self.assertTrue(torch.equal(_page_bytes(side, dst), written))


class TestLayoutCollision(_Base):
    PAIRS = (("page_first", "layer_first"), ("page_first", "page_first_direct"))

    def _write(self, layout, integrity, key="chain"):
        writer_host = self.host(_mla_host, layout)
        written = _fill_random(writer_host, PAGE, seed=3)
        writer = self.backend(writer_host, integrity=integrity)
        self.assertTrue(writer.set(key, writer_host.get_data_page(PAGE)))
        return writer_host, written

    def test_without_integrity_a_foreign_layout_reads_wrong_bytes(self):
        """Pins the defect when the footer is off: a hit with permuted KV."""
        for write_layout, read_layout in self.PAIRS:
            with self.subTest(write=write_layout, read=read_layout):
                key = f"{write_layout}->{read_layout}"
                writer_host, written = self._write(write_layout, False, key)
                reader_host = self.host(_mla_host, read_layout)
                reader = self.backend(reader_host, integrity=False)
                self.assertTrue(_restore(reader, reader_host, key, PAGE))
                expected = _mla_logical(written, writer_host)
                got = _mla_logical(_page_bytes(reader_host, PAGE), reader_host)
                self.assertFalse(
                    torch.equal(expected.view(torch.uint8), got.view(torch.uint8))
                )

    def test_with_integrity_a_foreign_layout_is_a_miss(self):
        for write_layout, read_layout in self.PAIRS:
            with self.subTest(write=write_layout, read=read_layout):
                key = f"{write_layout}->{read_layout}"
                self._write(write_layout, True, key)
                reader_host = self.host(_mla_host, read_layout)
                sentinel = _fill_random(reader_host, PAGE, seed=99)
                reader = self.backend(reader_host, integrity=True)
                path = self.path(reader, key)
                self.assertFalse(_restore(reader, reader_host, key, PAGE))
                self.assertTrue(torch.equal(_page_bytes(reader_host, PAGE), sentinel))
                self.assertEqual(reader.integrity_stats()["mismatch"]["fingerprint"], 1)
                # Removed, so this layout's next write replaces it.
                self.assertFalse(os.path.exists(path))
                fresh = _fill_random(reader_host, 2 * PAGE, seed=5)
                self.assertTrue(reader.set(key, reader_host.get_data_page(2 * PAGE)))
                self.assertTrue(_restore(reader, reader_host, key, 3 * PAGE))
                self.assertTrue(torch.equal(_page_bytes(reader_host, 3 * PAGE), fresh))

    def test_fingerprints_differ_by_layout_and_identity(self):
        digests = set()
        for layout in LAYOUTS:
            host = self.host(_mla_host, layout)
            fields = l3_integrity.pool_fingerprint_fields(host)
            self.assertEqual(fields["layout"], layout)
            digests.add(l3_integrity.fingerprint_digest(fields))
        host = self.host(_mla_host, "page_first")
        for identity in ("rev-a", "rev-b"):
            digests.add(
                l3_integrity.fingerprint_digest(
                    l3_integrity.pool_fingerprint_fields(host, identity)
                )
            )
        self.assertEqual(len(digests), len(LAYOUTS) + 2)

    def test_identity_mismatch_is_a_miss(self):
        host = self.host(_mla_host, "page_first")
        _fill_random(host, PAGE, seed=4)
        writer = self.backend(host, integrity=True, integrity_identity="rev-a")
        self.assertTrue(writer.set("k", host.get_data_page(PAGE)))
        reader = self.backend(host, integrity=True, integrity_identity="rev-b")
        self.assertFalse(_restore(reader, host, "k", 2 * PAGE))
        self.assertEqual(reader.integrity_stats()["mismatch"]["fingerprint"], 1)


def _flip(path, offset_from_end=None, offset=None):
    with open(path, "r+b") as f:
        size = os.fstat(f.fileno()).st_size
        pos = size - offset_from_end if offset_from_end is not None else offset
        f.seek(pos)
        b = f.read(1)
        f.seek(pos)
        f.write(bytes([b[0] ^ 0x01]))


def _zero_whole(path):
    size = os.path.getsize(path)
    with open(path, "r+b") as f:
        f.write(b"\0" * size)


def _zero_payload(path):
    size = os.path.getsize(path) - l3_integrity.FOOTER_SIZE
    with open(path, "r+b") as f:
        f.write(b"\0" * size)


def _truncate(n):
    def damage(path):
        os.truncate(path, os.path.getsize(path) - n)

    return damage


def _append(path):
    with open(path, "ab") as f:
        f.write(b"x")


def _strip_footer(path):
    _truncate(l3_integrity.FOOTER_SIZE)(path)


FOOTER = l3_integrity.FOOTER_SIZE
DAMAGES = (
    ("zero-filled file", _zero_whole, "magic"),
    ("zero payload, intact footer", _zero_payload, "checksum"),
    ("one payload byte flipped", lambda p: _flip(p, offset=5), "checksum"),
    ("magic byte flipped", lambda p: _flip(p, offset_from_end=FOOTER), "magic"),
    (
        "fingerprint byte flipped",
        lambda p: _flip(p, offset_from_end=FOOTER - 30),
        "footer_checksum",
    ),
    (
        "footer checksum byte flipped",
        lambda p: _flip(p, offset_from_end=1),
        "footer_checksum",
    ),
    ("truncated by one byte", _truncate(1), "size"),
    ("footer removed (legacy shape)", _strip_footer, "legacy"),
    ("one byte appended", _append, "size"),
)


class TestDamagedPages(_Base):
    def test_damaged_kv_page_is_a_miss_and_is_replaced(self):
        for label, damage, kind in DAMAGES:
            with self.subTest(damage=label):
                host = self.host(_mla_host, "page_first")
                original = _fill_random(host, PAGE, seed=11)
                backend = self.backend(host, integrity=True)
                key = f"kv-{label}"
                self.assertTrue(backend.set(key, host.get_data_page(PAGE)))
                path = self.path(backend, key)
                damage(path)

                sentinel = _fill_random(host, 2 * PAGE, seed=12)
                self.assertFalse(_restore(backend, host, key, 2 * PAGE))
                self.assertTrue(torch.equal(_page_bytes(host, 2 * PAGE), sentinel))
                self.assertEqual(backend.integrity_stats()["mismatch"][kind], 1)
                self.assertFalse(os.path.exists(path))

                self.assertTrue(backend.set(key, host.get_data_page(PAGE)))
                self.assertTrue(_restore(backend, host, key, 3 * PAGE))
                self.assertTrue(torch.equal(_page_bytes(host, 3 * PAGE), original))

    def test_key_mismatch_is_a_miss(self):
        host = self.host(_mla_host, "page_first")
        _fill_random(host, PAGE, seed=13)
        backend = self.backend(host, integrity=True)
        self.assertTrue(backend.set("a", host.get_data_page(PAGE)))
        shutil.copyfile(self.path(backend, "a"), self.path(backend, "b"))
        self.assertFalse(_restore(backend, host, "b", 2 * PAGE))
        self.assertEqual(backend.integrity_stats()["mismatch"]["key"], 1)
        self.assertTrue(_restore(backend, host, "a", 2 * PAGE))

    def test_short_read_is_a_miss_and_the_file_is_kept(self):
        host = self.host(_mla_host, "page_first")
        _fill_random(host, PAGE, seed=14)
        backend = self.backend(host, integrity=True)
        self.assertTrue(backend.set("k", host.get_data_page(PAGE)))
        real_open = open

        class _Short:
            def __init__(self, f):
                self._f = f

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self._f.close()

            def fileno(self):
                return self._f.fileno()

            def readinto(self, buf):
                return self._f.readinto(memoryview(buf)[:-1])

            def read(self, n):
                return self._f.read(n)

        def fake_open(path, *args, **kwargs):
            f = real_open(path, *args, **kwargs)
            return _Short(f) if str(path).endswith(".bin") else f

        with mock.patch("builtins.open", fake_open):
            self.assertFalse(_restore(backend, host, "k", 2 * PAGE))
        self.assertEqual(backend.integrity_stats()["mismatch"]["short_read"], 1)
        self.assertTrue(os.path.exists(self.path(backend, "k")))

    def test_damaged_sidecar_pages_are_misses(self):
        for label, make, name, span in (
            ("indexer", _indexer_host, PoolName.INDEXER, PAGE),
            ("mamba", lambda a: _mamba_host(), PoolName.MAMBA, 1),
        ):
            for dlabel, damage, kind in (DAMAGES[1], DAMAGES[7]):
                with self.subTest(pool=label, damage=dlabel):
                    anchor = self.host(_mla_host, "page_first")
                    side = make(anchor)
                    self._hosts.append(side)
                    _fill_random(side, 0, seed=21)
                    backend = self.backend(anchor, [(name, side)], integrity=True)
                    key = f"{label}-{dlabel}"
                    write = PoolTransfer(
                        name, host_indices=torch.arange(0, span), keys=[key]
                    )
                    self.assertEqual(backend.batch_set_v2([write])[name], [True])
                    damage(self.path(backend, f"{key}.{name.value}"))
                    sentinel = _fill_random(side, 2 * span, seed=22)
                    read = PoolTransfer(
                        name, host_indices=torch.arange(2 * span, 3 * span), keys=[key]
                    )
                    self.assertEqual(backend.batch_get_v2([read])[name], [False])
                    self.assertTrue(torch.equal(_page_bytes(side, 2 * span), sentinel))
                    self.assertEqual(backend.integrity_stats()["mismatch"][kind], 1)


class TestOnOffCoexistence(_Base):
    def test_shared_directory(self):
        host = self.host(_mla_host, "page_first")
        original = _fill_random(host, PAGE, seed=31)
        off = self.backend(host, integrity=False)
        on = self.backend(host, integrity=True)

        # Off writes a bare page; on reads it as a miss and removes it.
        self.assertTrue(off.set("old", host.get_data_page(PAGE)))
        self.assertFalse(_restore(on, host, "old", 2 * PAGE))
        self.assertEqual(on.integrity_stats()["mismatch"]["legacy"], 1)
        self.assertFalse(os.path.exists(self.path(on, "old")))

        # On replaces a bare page at write time instead of skipping it.
        self.assertTrue(off.set("old2", host.get_data_page(PAGE)))
        self.assertTrue(on.set("old2", host.get_data_page(PAGE)))
        self.assertEqual(
            os.path.getsize(self.path(on, "old2")), original.numel() + FOOTER
        )
        self.assertTrue(_restore(on, host, "old2", 2 * PAGE))

        # Off reads a footer page as a size mismatch (miss), keeps it, and its
        # own write skips the existing key: a lasting miss, never a wrong hit.
        self.assertTrue(on.set("new", host.get_data_page(PAGE)))
        self.assertFalse(_restore(off, host, "new", 2 * PAGE))
        self.assertTrue(off.set("new", host.get_data_page(PAGE)))
        self.assertFalse(_restore(off, host, "new", 2 * PAGE))
        self.assertTrue(_restore(on, host, "new", 3 * PAGE))
        self.assertTrue(torch.equal(_page_bytes(host, 3 * PAGE), original))

    def test_env_toggle_and_fsync(self):
        host = self.host(_mla_host, "page_first")
        _fill_random(host, PAGE, seed=41)
        os.environ["SGLANG_HICACHE_FILE_BACKEND_INTEGRITY"] = "1"
        os.environ["SGLANG_HICACHE_FILE_BACKEND_FSYNC"] = "1"
        config = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=True,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="integrity-test",
        )
        backend = HiCacheFile(config, file_path=self.dir)
        backend.register_mem_pool_host(host)
        with mock.patch("os.fsync", wraps=os.fsync) as fsync:
            self.assertTrue(backend.set("k", host.get_data_page(PAGE)))
        self.assertEqual(fsync.call_count, 1)
        self.assertEqual(
            os.path.getsize(self.path(backend, "k")),
            host.get_data_page(PAGE).numel() * host.dtype.itemsize + FOOTER,
        )
        self.assertTrue(_restore(backend, host, "k", 2 * PAGE))


class TestFooter(CustomTestCase):
    def _args(self, payload=b"payload" * 100):
        return dict(
            payload=payload,
            payload_length=len(payload),
            fingerprint=b"F" * 16,
            key=l3_integrity.key_digest("k"),
        )

    def test_valid_footer_round_trips(self):
        args = self._args()
        footer = l3_integrity.encode_footer(
            args["payload_length"],
            args["fingerprint"],
            args["key"],
            l3_integrity.payload_checksum(args["payload"]),
        )
        self.assertEqual(len(footer), FOOTER)
        self.assertIsNone(l3_integrity.check_footer(footer, **args))

    def test_each_field_is_checked(self):
        args = self._args()
        good = l3_integrity.encode_footer(
            args["payload_length"],
            args["fingerprint"],
            args["key"],
            l3_integrity.payload_checksum(args["payload"]),
        )
        check = l3_integrity.check_footer
        self.assertEqual(check(good[:-1], **args), "short_read")
        self.assertEqual(check(b"\0" * FOOTER, **args), "magic")
        self.assertEqual(
            check(good[:20] + b"\xff" + good[21:], **args), "footer_checksum"
        )
        self.assertEqual(
            check(good, **{**args, "fingerprint": b"G" * 16}), "fingerprint"
        )
        self.assertEqual(check(good, **{**args, "key": b"\0" * 8}), "key")
        self.assertEqual(check(good, **{**args, "payload_length": 1}), "payload_length")
        self.assertEqual(check(good, **{**args, "payload": b"x" * 700}), "checksum")


class TestLogging(CustomTestCase):
    def test_first_n_then_periodic_summary(self):
        now = [0.0]
        stats = l3_integrity.IntegrityStats(
            first_n=2, summary_interval=60.0, clock=lambda: now[0]
        )
        with self.assertLogs(l3_integrity.logger, level=logging.WARNING) as logs:
            for _ in range(10):
                stats.record_mismatch("checksum", "k")
            now[0] = 61.0
            stats.record_mismatch("checksum", "k")
            stats.record_mismatch("checksum", "k")
        self.assertEqual(len(logs.records), 3)
        self.assertIn("more failed pages", logs.records[-1].getMessage())
        self.assertEqual(stats.snapshot()["mismatch"]["checksum"], 12)


if __name__ == "__main__":
    unittest.main()
