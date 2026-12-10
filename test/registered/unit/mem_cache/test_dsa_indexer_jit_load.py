"""DSAIndexerPoolHost loads index-K to the device with the JIT HiCache kernel.

The AOT per-layer kernel moves 8 bytes per thread per host round trip; the
JIT kernel the KV host pool uses issues all loads of an element first. It
takes elements of a multiple of 128 bytes, so one layer's index-K page
(64 x 132 = 8448 bytes for DSA) is handed to it as 22 elements of 384 bytes,
addressed by element indices built from the page indices.

On CPU the kernel itself cannot run. These tests replace it with a reference
that does what the kernel's contract says (copy element ``indices_src[i]`` of
the source, viewed as rows of ``element_dim``, to element ``indices_dst[i]``
of the destination) and enforces the checks its launcher makes, and compare
the result with the pages the host pool holds, for both host layouts, every
layer and a packed MTP draft layer.

TestJitLoadOnCuda runs the real kernel on one GPU, with real device pools and
host memory allocated the way a server allocates it, and compares whole
device buffers with the host's own bytes and with the AOT kernel's result. It
is skipped without a GPU; TestRealPoolScenarioOnCpu runs the same scenario
with the reference kernel so its setup is exercised on CPU.

Every scenario unregisters the host memory it registered with CUDA before
the memory is unmapped (TestRealPoolScenarioCleanup), so each test of
TestJitLoadOnCuda passes on its own and in any order within one process.
"""

import gc
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.mem_cache.pool_host import dsa as pool_host_dsa
from sglang.srt.mem_cache.pool_host.common import (
    _CUDA_HOST_REGISTERED_RANGES_ATTR,
    ALLOC_MEMORY_FUNCS,
    _cuda_host_unregister,
    alloc_with_host_register,
    alloc_with_pin_memory,
)
from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
# TestJitLoadOnCuda runs the real kernels; it is skipped without a GPU.
register_cuda_ci(est_time=60, stage="base-b", runner_config="1-gpu-small")

PAGE = 64
# 128-dim index key plus one 4-byte scale per 128-dim quant block, per token.
INDEX_PAGE_BYTES = PAGE * (128 + 4)
JIT_LOAD_ENV = "SGLANG_HICACHE_DSA_INDEXER_JIT_LOAD"


def _dsa_pool(*, layer_num, size=8 * PAGE, seed=0):
    """CPU stand-in for a DSATokenToKVPool with DSA's index-K row."""
    pool = object.__new__(DSATokenToKVPool)
    pool.size = size
    pool.page_size = PAGE
    pool.layer_num = layer_num
    pool.start_layer = 0
    pool.end_layer = layer_num
    pool.device = "cpu"
    pool.store_dtype = torch.uint8
    pool.kv_lora_rank = 16
    pool.qk_rope_head_dim = 0
    pool.index_head_dim = 128
    pool.skip_topk_layers = [False] * layer_num
    num_pages = (size + PAGE + 1) // PAGE
    g = torch.Generator().manual_seed(seed)
    pool.index_key_cache = SimpleNamespace(
        buffer=[
            torch.randint(
                0, 256, (num_pages, INDEX_PAGE_BYTES), dtype=torch.uint8, generator=g
            )
            for _ in range(layer_num)
        ]
    )
    pool.kv_buffer = [
        torch.zeros((size + PAGE, 1, 16), dtype=torch.uint8) for _ in range(layer_num)
    ]
    pool.data_ptrs = torch.tensor(
        [buf.data_ptr() for buf in pool.kv_buffer], dtype=torch.uint64
    )
    return pool


def _host(layout, *, target_layers=3, with_draft=True):
    kv_pool = _dsa_pool(layer_num=target_layers, seed=1)
    drafts = (_dsa_pool(layer_num=1, seed=2),) if with_draft else ()
    kv_host = MLATokenToKVPoolHost(
        kv_pool,
        host_to_device_ratio=2,
        host_size=0,
        page_size=PAGE,
        layout=layout,
        pin_memory=False,
        mtp_draft_device_pools=drafts,
    )
    host = DSAIndexerPoolHost(kv_pool, kv_host, layout, pin_memory=False)
    g = torch.Generator().manual_seed(3)
    host.index_k_with_scale_buffer.copy_(
        torch.randint(
            0,
            256,
            host.index_k_with_scale_buffer.shape,
            dtype=torch.uint8,
            generator=g,
        )
    )
    return host, kv_pool, drafts


def _token_indices(pages):
    return torch.cat(
        [torch.arange(p * PAGE, (p + 1) * PAGE, dtype=torch.int64) for p in pages]
    )


def _host_page(host, layer, page):
    if host.layout == "layer_first":
        return host.index_k_with_scale_buffer[layer, page]
    return host.index_k_with_scale_buffer[page, layer, 0]


class _ReferenceKernel:
    """What transfer_hicache_one_layer_mla does, with its launcher's checks."""

    def __init__(self):
        self.calls = []

    def __call__(self, *, cache_dst, indices_dst, cache_src, indices_src, element_dim):
        assert indices_src.dtype == torch.int64 and indices_dst.dtype == torch.int64
        assert indices_src.dim() == 1 and indices_src.shape == indices_dst.shape
        # The wrapper views both sides as rows of element_dim: they must be
        # contiguous, and the element a multiple of 128 bytes.
        src = cache_src.view(-1, element_dim)
        dst = cache_dst.view(-1, element_dim)
        assert element_dim * cache_dst.element_size() % 128 == 0
        assert src.dtype == dst.dtype
        assert int(indices_src.min()) >= 0 and int(indices_src.max()) < src.shape[0]
        assert int(indices_dst.min()) >= 0 and int(indices_dst.max()) < dst.shape[0]
        assert indices_dst.unique().numel() == indices_dst.numel()
        dst[indices_dst] = src[indices_src]
        self.calls.append((element_dim, indices_src.numel()))


class TestElementSize(CustomTestCase):
    def test_largest_16_byte_load_element_that_divides_the_page(self):
        pick = DSAIndexerPoolHost._jit_load_element_bytes
        self.assertEqual(pick(INDEX_PAGE_BYTES), 384)  # 8448 = 22 x 384
        self.assertEqual(pick(4 * 512), 512)
        self.assertEqual(pick(3 * 256), 384)
        self.assertEqual(pick(5 * 128), 128)
        self.assertIsNone(pick(132))  # page size 1: not a multiple of 128
        self.assertIsNone(pick(8448 + 8))


class TestJitLoad(CustomTestCase):
    HOST_PAGES = [5, 0, 9, 2]
    DEVICE_PAGES = [3, 7, 1, 4]

    def _load_all_layers(self, host, kv_pool, drafts):
        host_indices = _token_indices(self.HOST_PAGES)
        device_indices = _token_indices(self.DEVICE_PAGES)
        for layer in range(kv_pool.layer_num):
            host.load_to_device_per_layer(
                kv_pool, host_indices, device_indices, layer, "kernel"
            )
        for depth, draft in enumerate(drafts):
            host.load_to_device_per_layer(
                draft,
                host_indices,
                device_indices,
                kv_pool.layer_num + depth,
                "kernel",
                is_draft=True,
            )

    def _check(self, layout):
        host, kv_pool, drafts = _host(layout)
        self.assertIsNone(host.jit_load_element_size)  # CPU: the AOT path
        host.jit_load_element_size = 384
        before = [
            buf.clone()
            for pool in (kv_pool, *drafts)
            for buf in pool.index_k_with_scale_buffer
        ]
        kernel = _ReferenceKernel()
        with patch.object(pool_host_dsa, "jit_transfer_hicache_one_layer_mla", kernel):
            self._load_all_layers(host, kv_pool, drafts)
        # One launch per layer, 22 elements per page.
        self.assertEqual(
            kernel.calls, [(384, 22 * len(self.HOST_PAGES))] * (kv_pool.layer_num + 1)
        )
        device_buffers = [
            buf for pool in (kv_pool, *drafts) for buf in pool.index_k_with_scale_buffer
        ]
        self.assertEqual(len(device_buffers), host.layer_num)
        for host_layer, (buf, old) in enumerate(zip(device_buffers, before)):
            for host_page, device_page in zip(self.HOST_PAGES, self.DEVICE_PAGES):
                self.assertTrue(
                    torch.equal(
                        buf[device_page], _host_page(host, host_layer, host_page)
                    ),
                    (layout, host_layer, host_page),
                )
            untouched = [p for p in range(buf.shape[0]) if p not in self.DEVICE_PAGES]
            self.assertTrue(torch.equal(buf[untouched], old[untouched]))

    def test_page_first(self):
        self._check("page_first")

    def test_layer_first(self):
        self._check("layer_first")

    def test_same_bytes_as_the_page_copy_it_replaces(self):
        """The AOT kernel copies page p of the host layer to page q of the
        device layer as one item; the element copy must move the same bytes."""
        for layout in ("page_first", "layer_first"):
            with self.subTest(layout=layout):
                host, kv_pool, drafts = _host(layout, with_draft=False)
                expected = [buf.clone() for buf in kv_pool.index_k_with_scale_buffer]
                for layer, buf in enumerate(expected):
                    for hp, dp in zip(self.HOST_PAGES, self.DEVICE_PAGES):
                        buf[dp] = _host_page(host, layer, hp)
                host.jit_load_element_size = 384
                with patch.object(
                    pool_host_dsa,
                    "jit_transfer_hicache_one_layer_mla",
                    _ReferenceKernel(),
                ):
                    self._load_all_layers(host, kv_pool, drafts)
                for buf, want in zip(kv_pool.index_k_with_scale_buffer, expected):
                    self.assertTrue(torch.equal(buf, want))

    def test_other_element_sizes_move_the_same_bytes(self):
        for element in (128, 256):
            with self.subTest(element=element):
                host, kv_pool, drafts = _host("page_first", with_draft=False)
                host.jit_load_element_size = element
                kernel = _ReferenceKernel()
                with patch.object(
                    pool_host_dsa, "jit_transfer_hicache_one_layer_mla", kernel
                ):
                    self._load_all_layers(host, kv_pool, drafts)
                self.assertEqual(kernel.calls[0][0], element)
                for layer, buf in enumerate(kv_pool.index_k_with_scale_buffer):
                    for hp, dp in zip(self.HOST_PAGES, self.DEVICE_PAGES):
                        self.assertTrue(
                            torch.equal(buf[dp], _host_page(host, layer, hp))
                        )

    def test_without_the_jit_kernel_the_aot_call_is_unchanged(self):
        host, kv_pool, _ = _host("page_first", with_draft=False)
        self.assertIsNone(host.jit_load_element_size)
        calls = []
        with (
            patch.object(
                pool_host_dsa,
                "transfer_kv_per_layer_mla_pf_lf",
                lambda **kwargs: calls.append(kwargs),
                create=True,
            ),
            patch.object(pool_host_dsa, "jit_transfer_hicache_one_layer_mla") as jit,
        ):
            host.load_to_device_per_layer(
                kv_pool,
                _token_indices(self.HOST_PAGES),
                _token_indices(self.DEVICE_PAGES),
                1,
                "kernel",
            )
        jit.assert_not_called()
        (call,) = calls
        self.assertIs(call["src"], host.index_k_with_scale_buffer)
        self.assertIs(call["dst"], kv_pool.index_k_with_scale_buffer[1])
        self.assertEqual(call["src_indices"].tolist(), self.HOST_PAGES)
        self.assertEqual(call["dst_indices"].tolist(), self.DEVICE_PAGES)
        self.assertEqual(
            (call["layer_id"], call["item_size"], call["src_layout_dim"]),
            (1, INDEX_PAGE_BYTES, INDEX_PAGE_BYTES * host.layer_num),
        )

    def test_direct_backend_does_not_use_the_jit_kernel(self):
        host, kv_pool, _ = _host("layer_first", with_draft=False)
        host.jit_load_element_size = 384
        with (
            patch.object(
                pool_host_dsa, "transfer_kv_direct", lambda **kwargs: None, create=True
            ),
            patch.object(pool_host_dsa, "jit_transfer_hicache_one_layer_mla") as jit,
        ):
            host.load_to_device_per_layer(
                kv_pool,
                _token_indices(self.HOST_PAGES),
                _token_indices(self.DEVICE_PAGES),
                0,
                "direct",
            )
        jit.assert_not_called()


class TestJitLoadDecision(CustomTestCase):
    """_init_jit_load: on only with CUDA, the env, a kernel layout and a
    kernel that builds for the element size."""

    def _decide(self, *, cuda=True, env=None, kernel_ok=True, layout="page_first"):
        host, _, _ = _host("page_first" if layout != "layer_first" else layout)
        host.layout = layout
        seen = []

        def can_use(*, element_size):
            seen.append(element_size)
            return kernel_ok

        overrides = {} if env is None else {JIT_LOAD_ENV: env}
        with (
            patch.object(pool_host_dsa, "_is_cuda", cuda),
            patch.object(pool_host_dsa, "can_use_hicache_jit_kernel", can_use),
            patch.dict("os.environ", overrides),
        ):
            return host._init_jit_load(), seen

    def test_on_with_cuda(self):
        with self.assertLogs(pool_host_dsa.logger, "INFO") as logs:
            self.assertEqual(self._decide(), (384, [384]))
        self.assertIn("uses the JIT HiCache kernel", logs.output[-1])
        self.assertIn("384-byte elements, 22 per page", logs.output[-1])

    def test_layer_first_too(self):
        self.assertEqual(self._decide(layout="layer_first")[0], 384)

    def test_off_without_cuda(self):
        self.assertEqual(self._decide(cuda=False), (None, []))

    def test_off_by_env(self):
        self.assertEqual(self._decide(env="0"), (None, []))

    def test_off_for_the_direct_layout(self):
        self.assertEqual(self._decide(layout="page_first_direct"), (None, []))

    def test_falls_back_when_the_host_buffer_is_not_16_byte_aligned(self):
        self._check_misaligned("host", "the host index buffer")

    def test_falls_back_when_a_device_buffer_is_not_16_byte_aligned(self):
        self._check_misaligned("device", "device index buffer 2")

    def _check_misaligned(self, which, name):
        host, _, _ = _host("page_first")
        self.assertIsNone(host._jit_load_misaligned_buffer())

        def shifted(buffer):
            # The same bytes, starting 8 bytes into a 16-byte aligned block.
            raw = torch.zeros(buffer.numel() + 8, dtype=torch.uint8)
            assert raw.data_ptr() % 16 == 0
            out = raw[8:].view(buffer.shape)
            out.copy_(buffer)
            return out

        if which == "host":
            host.index_k_with_scale_buffer = shifted(host.index_k_with_scale_buffer)
        else:
            host.packed_device_index_buffers[2] = shifted(
                host.packed_device_index_buffers[2]
            )
        built = []
        with (
            patch.object(pool_host_dsa, "_is_cuda", True),
            patch.object(
                pool_host_dsa,
                "can_use_hicache_jit_kernel",
                lambda *, element_size: built.append(element_size) or True,
            ),
            self.assertLogs(pool_host_dsa.logger, "WARNING") as logs,
        ):
            self.assertIsNone(host._init_jit_load())
        self.assertEqual(built, [])  # decided before building the kernel
        self.assertIn("falls back to the AOT kernel", logs.output[-1])
        self.assertIn(f"{name} does not start on a 16-byte boundary", logs.output[-1])

    def test_empty_device_buffers_are_not_checked_for_alignment(self):
        host, _, _ = _host("page_first")
        host.packed_device_index_buffers[1] = torch.zeros((0, INDEX_PAGE_BYTES))
        self.assertIsNone(host._jit_load_misaligned_buffer())

    def test_falls_back_when_the_kernel_does_not_build(self):
        with self.assertLogs(pool_host_dsa.logger, "WARNING") as logs:
            self.assertEqual(self._decide(kernel_ok=False), (None, [384]))
        self.assertIn("falls back to the AOT kernel", logs.output[-1])


class _RealPoolScenario:
    """Real DSATokenToKVPool device pools (a target of 3 layers and a packed
    MTP draft of 1) under a real KV host pool and DSAIndexerPoolHost, with
    index-K bytes that differ in every page and layer, on the device and on
    the host. Used on CUDA with the real kernels, and on CPU (unpinned, with
    the reference kernel) so that everything short of the kernels is run
    before a GPU ever sees it.

    close() must run before the scenario is dropped. A host buffer of
    alloc_with_host_register is unmapped when its tensor is freed, but CUDA
    keeps the registration of that address range until cudaHostUnregister:
    a later mmap or device allocation that lands on the range then fails
    with cudaErrorHostMemoryAlreadyRegistered (712)."""

    TARGET_LAYERS = 3
    DEVICE_PAGES = 64
    # host page -> device page: unsorted, non-contiguous, the first and the
    # last usable pages included.
    SCATTERED = (
        [37, 0, 126, 5, 64, 91, 2, 77, 18, 63, 100, 41],
        [9, 62, 0, 33, 4, 21, 63, 50, 17, 1, 40, 58],
    )
    ONE_PAGE = ([113], [29])
    # 60 pages (1320 elements): several passes of the kernel's workers.
    MANY = (
        [(i * 37) % 127 for i in range(60)],
        [(i * 23) % 64 for i in range(60)],
    )
    # Later loads overwrite pages of earlier ones.
    LOADS = (MANY, SCATTERED, ONE_PAGE)

    def __init__(self, *, device: str, layout: str, pin_memory: bool, alloc=None):
        self.device = device
        self.layout = layout
        self.pools = []
        self.kv_host = None
        self.host = None
        self.initial = []
        self.closed = False
        try:
            self._build(pin_memory, alloc)
        except BaseException:
            # A half-built scenario must not leave registered host memory.
            self.close()
            raise

    def _build(self, pin_memory, alloc):
        device, layout = self.device, self.layout
        size = self.DEVICE_PAGES * PAGE
        # One set the host pool is built on (JIT path), one for the AOT path.
        self.pools = [self._device_pools(size) for _ in range(2)]
        target, draft = self.pools[0]
        original_alloc = ALLOC_MEMORY_FUNCS[device]
        if alloc is not None:
            ALLOC_MEMORY_FUNCS[device] = alloc
        try:
            self.kv_host = MLATokenToKVPoolHost(
                device_pool=target,
                host_to_device_ratio=2.0,
                host_size=0,
                page_size=PAGE,
                layout=layout,
                pin_memory=pin_memory,
                device="cpu",
                allocator_type="default",
                override_kv_cache_dim=target.kv_cache_dim,
                mtp_draft_device_pools=(draft,),
            )
            self.host = DSAIndexerPoolHost(
                device_pool=target,
                anchor_host=self.kv_host,
                layout=layout,
                pin_memory=pin_memory,
                device="cpu",
                allocator_type="default",
            )
        finally:
            ALLOC_MEMORY_FUNCS[device] = original_alloc
        g = torch.Generator().manual_seed(11)
        self.host.index_k_with_scale_buffer.copy_(
            torch.randint(
                0,
                256,
                self.host.index_k_with_scale_buffer.shape,
                dtype=torch.uint8,
                generator=g,
            )
        )
        # Both sets start from the same bytes, different in every page.
        self.initial = []
        for buf_a, buf_b in zip(self.buffers(0), self.buffers(1)):
            data = torch.randint(0, 256, buf_a.shape, dtype=torch.uint8, generator=g)
            buf_a.copy_(data)
            buf_b.copy_(data)
            self.initial.append(data)

    def _device_pools(self, size):
        def pool(layer_num):
            return DSATokenToKVPool(
                size=size,
                page_size=PAGE,
                kv_lora_rank=128,
                dtype=torch.bfloat16,
                qk_rope_head_dim=32,
                layer_num=layer_num,
                device=self.device,
                enable_memory_saver=False,
                kv_cache_dim=576,
                index_head_dim=128,
            )

        return pool(self.TARGET_LAYERS), pool(1)

    def host_buffers(self):
        """Host memory the scenario allocated: the KV host pool's buffer(s)
        and the indexer host pool's."""
        found = []
        kv = getattr(self.kv_host, "kv_buffer", None)
        found.extend(kv if isinstance(kv, (list, tuple)) else [kv])
        found.append(getattr(self.host, "index_k_with_scale_buffer", None))
        return [buffer for buffer in found if buffer is not None]

    def registered_range_counts(self):
        """Per host buffer, the number of ranges registered with CUDA."""
        return [
            len(getattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, None) or [])
            for buffer in self.host_buffers()
        ]

    def close(self):
        """Unregister the host memory this scenario registered with CUDA,
        then drop the pools. Returns the number of ranges unregistered.
        Idempotent; also the cleanup of a scenario that failed half-built.

        HostKVCache.destroy() is not used: it unregisters only kv_buffer,
        which DSAIndexerPoolHost does not have, and it would call
        cudaHostUnregister on torch's own pinned memory (alloc_with_pin_memory).
        """
        if self.closed:
            return 0
        self.closed = True
        if self.device == "cuda":
            torch.cuda.synchronize()
        unregistered = 0
        still_registered = []
        for buffer in self.host_buffers():
            ranges = getattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR, None)
            if not ranges:
                continue
            unregistered += len(ranges)
            _cuda_host_unregister(buffer)
            still_registered += getattr(buffer, _CUDA_HOST_REGISTERED_RANGES_ATTR)
        self.pools = []
        self.kv_host = None
        self.host = None
        self.initial = []
        gc.collect()
        if still_registered:
            raise RuntimeError(
                f"cudaHostUnregister failed for {len(still_registered)} range(s); "
                "host memory is still registered with CUDA"
            )
        return unregistered

    def buffers(self, which):
        """Device index-K buffers of a set in host layer order."""
        target, draft = self.pools[which]
        return [*target.index_k_with_scale_buffer, *draft.index_k_with_scale_buffer]

    def load(self, which, host_pages, device_pages):
        """Load every layer of the pages into a device set, as a load-back
        does: target layers by layer id, then the packed draft layer."""
        target, draft = self.pools[which]
        host_indices = _token_indices(host_pages).to(self.device)
        device_indices = _token_indices(device_pages).to(self.device)
        for layer in range(self.TARGET_LAYERS):
            self.host.load_to_device_per_layer(
                target, host_indices, device_indices, layer, "kernel"
            )
        self.host.load_to_device_per_layer(
            draft,
            host_indices,
            device_indices,
            self.TARGET_LAYERS,
            "kernel",
            is_draft=True,
        )

    def expected(self, loads):
        """Whole device buffers after the loads, from the host's own bytes."""
        want = [data.clone() for data in self.initial]
        for host_pages, device_pages in loads:
            for host_layer, buf in enumerate(want):
                for hp, dp in zip(host_pages, device_pages):
                    buf[dp] = _host_page(self.host, host_layer, hp)
        return want

    def check(self, test, which, loads, label):
        got = [buf.cpu() for buf in self.buffers(which)]
        want = self.expected(loads)
        test.assertEqual(len(got), self.host.layer_num)
        for host_layer, (buf, exp) in enumerate(zip(got, want)):
            wrong = (buf != exp).any(dim=1).nonzero().flatten().tolist()
            test.assertEqual(wrong, [], f"{label}: layer {host_layer}, wrong pages")


def _run_gate(test, scenario, label, sync):
    """Load through the JIT path, then through the AOT path, and require
    whole device buffers equal to the host's own bytes and to each other."""
    host = scenario.host
    loads = scenario.LOADS
    for host_pages, device_pages in loads:
        scenario.load(0, host_pages, device_pages)
    sync()
    scenario.check(test, 0, loads, f"JIT {label}")
    host.jit_load_element_size = None
    for host_pages, device_pages in loads:
        scenario.load(1, host_pages, device_pages)
    sync()
    scenario.check(test, 1, loads, f"AOT {label}")
    for jit, aot in zip(scenario.buffers(0), scenario.buffers(1)):
        test.assertTrue(torch.equal(jit, aot), label)


def _run_registered_gate(test, *, device, layout, alloc, sync):
    """A test of TestJitLoadOnCuda: the gate on host memory allocated with
    ``alloc`` (None: the server's alloc_with_host_register), then the check
    that all of it was unregistered. Run on CPU by TestRealPoolScenarioCleanup."""
    test.assertIs(ALLOC_MEMORY_FUNCS[device], alloc_with_host_register)
    scenario = _RealPoolScenario(
        device=device, layout=layout, pin_memory=True, alloc=alloc
    )
    # Also on a failure below, so that the next test starts clean.
    test.addCleanup(scenario.close)
    label = f"{layout}/{'host_register' if alloc is None else alloc.__name__}"
    registered = scenario.registered_range_counts()
    if alloc is None:
        # The KV host buffer and the indexer host buffer, each registered.
        test.assertEqual(len(registered), 2, label)
        test.assertTrue(all(registered), f"{label}: {registered}")
    else:
        test.assertEqual(sum(registered), 0, label)
    # The JIT kernel must be the one in use: a fallback fails the gate.
    test.assertEqual(scenario.host.jit_load_element_size, 384, label)
    test.assertEqual(scenario.host.layer_num, scenario.TARGET_LAYERS + 1)
    _run_gate(test, scenario, label, sync)
    # Every registered range is unregistered before its memory is freed.
    test.assertEqual(scenario.close(), sum(registered), label)


def _reference_aot_layer_first(*, src, dst, src_indices, dst_indices, item_size):
    """transfer_kv_per_layer_mla: item i of a layer_first source layer."""
    dst.view(-1, item_size)[dst_indices] = src.view(-1, item_size)[src_indices]


def _reference_aot_page_first(
    *, src, dst, src_indices, dst_indices, layer_id, item_size, src_layout_dim
):
    """transfer_kv_per_layer_mla_pf_lf: the item at byte
    page * src_layout_dim + layer_id * item_size of a page_first source."""
    flat = src.view(-1)
    rows = dst.view(-1, item_size)
    for src_page, dst_page in zip(src_indices.tolist(), dst_indices.tolist()):
        start = src_page * src_layout_dim + layer_id * item_size
        rows[dst_page] = flat[start : start + item_size]


class TestRealPoolScenarioOnCpu(CustomTestCase):
    """The gate of the CUDA test below, on CPU: the same pools, host pools,
    data, loads and checks, with reference implementations in place of the
    two kernels and unpinned host memory."""

    def _scenario(self, layout):
        scenario = _RealPoolScenario(device="cpu", layout=layout, pin_memory=False)
        host = scenario.host
        self.assertEqual(host.layer_num, scenario.TARGET_LAYERS + 1)
        self.assertEqual(host.indexer_page_stride_size, INDEX_PAGE_BYTES)
        self.assertIsNone(host._jit_load_misaligned_buffer())
        self.assertIsNone(host.jit_load_element_size)
        host.jit_load_element_size = 384
        return scenario

    def _kernels(self):
        return (
            patch.object(
                pool_host_dsa, "jit_transfer_hicache_one_layer_mla", _ReferenceKernel()
            ),
            patch.object(
                pool_host_dsa,
                "transfer_kv_per_layer_mla",
                _reference_aot_layer_first,
                create=True,
            ),
            patch.object(
                pool_host_dsa,
                "transfer_kv_per_layer_mla_pf_lf",
                _reference_aot_page_first,
                create=True,
            ),
        )

    def test_gate_with_reference_kernels(self):
        for layout in ("page_first", "layer_first"):
            with self.subTest(layout=layout):
                jit, aot_lf, aot_pf = self._kernels()
                with jit, aot_lf, aot_pf:
                    _run_gate(self, self._scenario(layout), layout, lambda: None)

    def test_the_check_sees_a_missing_load_and_a_stray_byte(self):
        scenario = self._scenario("page_first")
        loads = scenario.LOADS
        jit, aot_lf, aot_pf = self._kernels()
        with jit, aot_lf, aot_pf:
            for host_pages, device_pages in loads:
                scenario.load(0, host_pages, device_pages)
        scenario.check(self, 0, loads, "loaded")
        with self.assertRaises(AssertionError):
            scenario.check(self, 1, loads, "not loaded")
        # One byte written to a page no load touched, in the draft layer.
        draft = scenario.buffers(0)[scenario.TARGET_LAYERS]
        loaded = {page for _, device_pages in loads for page in device_pages}
        stray_page = min(set(range(draft.shape[0])) - loaded)
        draft[stray_page, 8000] ^= 1
        with self.assertRaisesRegex(AssertionError, r"layer 3, wrong pages"):
            scenario.check(self, 0, loads, "stray")


class _CudaError:
    """What torch's cudart binding returns: int() converts it, and
    cudaGetErrorString accepts nothing else, a plain int included."""

    def __init__(self, code):
        self.code = code

    def __int__(self):
        return self.code


class _RegistryCudart:
    """The host-registration behaviour of the CUDA runtime that a test must
    respect: a registered range stays registered until cudaHostUnregister,
    whatever becomes of the mapping, and a range that overlaps a registered
    one is refused with cudaErrorHostMemoryAlreadyRegistered."""

    ALREADY_REGISTERED = 712
    NOT_REGISTERED = 713
    MESSAGES = {
        ALREADY_REGISTERED: "part or all of the requested memory range is "
        "already mapped",
        NOT_REGISTERED: "pointer does not correspond to a registered memory region",
    }

    def __init__(self, fail_on_registration=None, fail_unregister=False):
        self.live = {}
        self.registered = []
        self.unregistered = []
        self.calls = 0
        self.fail_on_registration = fail_on_registration
        self.fail_unregister = fail_unregister

    def cudaHostRegister(self, ptr, size, flags):
        self.calls += 1
        overlaps = any(
            ptr < base + length and base < ptr + size
            for base, length in self.live.items()
        )
        if overlaps or self.calls == self.fail_on_registration:
            return _CudaError(self.ALREADY_REGISTERED)
        self.live[ptr] = size
        self.registered.append((ptr, size))
        return _CudaError(0)

    def cudaHostUnregister(self, ptr):
        if self.fail_unregister or ptr not in self.live:
            return _CudaError(self.NOT_REGISTERED)
        del self.live[ptr]
        self.unregistered.append(ptr)
        return _CudaError(0)

    def cudaGetErrorString(self, error):
        if not isinstance(error, _CudaError):
            raise TypeError("cudaGetErrorString(): incompatible function arguments")
        return self.MESSAGES[int(error)]


def _alloc_unregistered(
    dims, dtype, device, pin_memory, allocator, registration_granularity_bytes=None
):
    """Host memory CUDA holds no registration of ours for, as with
    alloc_with_pin_memory (which needs a GPU)."""
    return allocator.allocate(dims, dtype=dtype, device=device)


class TestRealPoolScenarioCleanup(CustomTestCase):
    """A scenario unregisters the host memory it registered before the memory
    is freed. On CPU, with host buffers registered the way a server registers
    them (alloc_with_host_register) against a stand-in for the CUDA runtime."""

    def _cudart(self, **kwargs):
        cudart = _RegistryCudart(**kwargs)
        patcher = patch("torch.cuda.cudart", return_value=cudart)
        patcher.start()
        self.addCleanup(patcher.stop)
        return cudart

    def _scenario(self, layout, alloc=None):
        self.assertIs(ALLOC_MEMORY_FUNCS["cpu"], alloc_with_host_register)
        scenario = _RealPoolScenario(
            device="cpu", layout=layout, pin_memory=True, alloc=alloc
        )
        self.addCleanup(scenario.close)
        return scenario

    def test_close_unregisters_every_range_the_scenario_registered(self):
        for layout in ("page_first", "layer_first"):
            with self.subTest(layout=layout):
                cudart = self._cudart()
                scenario = self._scenario(layout)
                buffers = scenario.host_buffers()
                # The KV host buffer and the indexer host buffer.
                self.assertEqual(len(buffers), 2)
                want = {buffer.data_ptr(): buffer.nbytes for buffer in buffers}
                self.assertEqual(cudart.live, want)
                self.assertEqual(scenario.registered_range_counts(), [1, 1])
                self.assertEqual(scenario.close(), 2)
                self.assertEqual(cudart.live, {})
                self.assertEqual(sorted(cudart.unregistered), sorted(want))
                self.assertEqual(scenario.host_buffers(), [])
                self.assertEqual(scenario.close(), 0)
                self.assertEqual(len(cudart.unregistered), 2)

    def test_the_cuda_gate_in_its_order_leaves_nothing_registered(self):
        # What TestJitLoadOnCuda's tests run, in the order one process runs
        # them, with reference kernels and the stand-in runtime.
        cudart = self._cudart()
        patches = (
            patch.object(pool_host_dsa, "_is_cuda", True),
            patch.object(pool_host_dsa, "can_use_hicache_jit_kernel", lambda **_: True),
            patch.object(
                pool_host_dsa, "can_use_write_back_jit_kernel", lambda **_: False
            ),
            patch.object(
                pool_host_dsa, "jit_transfer_hicache_one_layer_mla", _ReferenceKernel()
            ),
            patch.object(
                pool_host_dsa,
                "transfer_kv_per_layer_mla",
                _reference_aot_layer_first,
                create=True,
            ),
            patch.object(
                pool_host_dsa,
                "transfer_kv_per_layer_mla_pf_lf",
                _reference_aot_page_first,
                create=True,
            ),
        )
        for item in patches:
            item.start()
            self.addCleanup(item.stop)
        for layout, alloc in (
            ("layer_first", None),
            ("layer_first", _alloc_unregistered),
            ("page_first", None),
            ("page_first", _alloc_unregistered),
        ):
            _run_registered_gate(
                self, device="cpu", layout=layout, alloc=alloc, sync=lambda: None
            )
            self.assertEqual(cudart.live, {})
        self.assertEqual(len(cudart.registered), 4)
        self.assertEqual(len(cudart.unregistered), 4)

    def test_a_failed_build_unregisters_what_it_registered(self):
        # The indexer host buffer's registration fails after the KV host
        # buffer's succeeded.
        cudart = self._cudart(fail_on_registration=2)
        with self.assertRaisesRegex(
            RuntimeError, r"cudaHostRegister failed \(rc=712, part or all of"
        ):
            self._scenario("page_first")
        self.assertEqual(len(cudart.registered), 1)
        self.assertEqual(cudart.unregistered, [cudart.registered[0][0]])
        self.assertEqual(cudart.live, {})

    def test_close_reports_a_range_it_could_not_unregister(self):
        cudart = self._cudart()
        scenario = self._scenario("layer_first")
        cudart.fail_unregister = True
        with self.assertLogs(level="WARNING") as logs:
            with self.assertRaisesRegex(RuntimeError, r"2 range\(s\)"):
                scenario.close()
        self.assertIn("rc=713, pointer does not correspond", "\n".join(logs.output))
        self.assertEqual(len(cudart.live), 2)


@unittest.skipUnless(torch.cuda.is_available() and is_cuda(), "needs CUDA")
class TestJitLoadOnCuda(unittest.TestCase):
    """The real JIT kernel on one GPU: whole device buffers against the
    host's own bytes, and against the AOT kernel it replaces. Meant as a gate
    before a server uses this path; not run in the CPU CI."""

    def _run(self, layout, alloc):
        # "host_register": what a server uses (mmap, then cudaHostRegister),
        # the default for CUDA. "pin_memory": torch's pinned allocation.
        _run_registered_gate(
            self,
            device="cuda",
            layout=layout,
            alloc=alloc_with_pin_memory if alloc == "pin_memory" else None,
            sync=torch.cuda.synchronize,
        )

    def test_page_first_host_register(self):
        self._run("page_first", "host_register")

    def test_layer_first_host_register(self):
        self._run("layer_first", "host_register")

    def test_page_first_pin_memory(self):
        self._run("page_first", "pin_memory")

    def test_layer_first_pin_memory(self):
        self._run("layer_first", "pin_memory")


if __name__ == "__main__":
    unittest.main()
