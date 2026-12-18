"""Block-FP8 scales spread to MegaMoE's per-32 UE8M0 scales (SGLANG_HC_GLM_MEGA_MOE)."""

import unittest

import torch

from sglang.srt.layers.moe.hc_glm_mega_moe import (
    block_scales_per_32,
    block_scales_per_row,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _pack_like_deep_gemm(sf: torch.Tensor) -> torch.Tensor:
    """fp8_utils.transform_scale_ue8m0 with the torch packer (DeepGEMM's test
    implementation): rows expanded from the 128-row blocks, UE8M0 bytes packed
    four per int32 word, MN-major with the row count padded for TMA."""
    e, n_blocks, k_blocks = sf.shape
    sf = sf.repeat_interleave(128, dim=-2)
    mn = n_blocks * 128
    ue8m0 = (sf.view(torch.int) >> 23).to(torch.uint8)
    aligned_mn = (mn + 3) // 4 * 4
    aligned_k = (k_blocks + 3) // 4 * 4
    padded = torch.zeros((e, aligned_mn, aligned_k), dtype=torch.uint8)
    padded[:, :mn, :k_blocks] = ue8m0
    padded = padded.view(-1).view(torch.int).view(e, aligned_mn, aligned_k // 4)
    transposed = torch.zeros((e, aligned_k // 4, aligned_mn), dtype=torch.int).mT
    transposed[:, :, :] = padded
    return transposed[:, :mn, :]


def _block_fp8(e, n, k, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn((e, n, k), generator=g) * 100).to(torch.float8_e4m3fn)
    exps = torch.randint(-12, 6, (e, n // 128, k // 128), generator=g)
    return w, torch.pow(2.0, exps.float())


def _dequant(w, sf, rows, cols):
    sf = sf.repeat_interleave(rows, dim=-2).repeat_interleave(cols, dim=-1)
    return w.float() * sf


class TestBlockScalesPer32(unittest.TestCase):
    def test_packed_scales_dequantize_bit_identically(self):
        # K of 640 has five 128-blocks: the last packed word is partly padding.
        for n, k in ((256, 512), (384, 640), (4096, 2048)):
            w, sf = _block_fp8(3, n, k)
            per32 = block_scales_per_32(_pack_like_deep_gemm(sf), n, k)
            self.assertEqual(per32.shape, (3, n, k // 32))
            self.assertTrue(torch.equal(_dequant(w, per32, 1, 32), _dequant(w, sf, 128, 128)))

    def test_fp32_block_scales(self):
        w, sf = _block_fp8(2, 256, 512, seed=1)
        per32 = block_scales_per_32(sf, 256, 512)
        self.assertTrue(torch.equal(_dequant(w, per32, 1, 32), _dequant(w, sf, 128, 128)))

    def test_rejects_scales_that_are_not_ue8m0(self):
        _, sf = _block_fp8(1, 256, 256, seed=2)
        sf[0, 1, 0] = 0.75
        with self.assertRaises(RuntimeError):
            block_scales_per_row(sf, 256, 256)

    def test_rejects_wrong_shape(self):
        with self.assertRaises(RuntimeError):
            block_scales_per_row(torch.ones((1, 3, 2)), 256, 256)

    def test_matches_fp8_utils_packer(self):
        try:
            from sglang.srt.layers.quantization.fp8_utils import transform_scale_ue8m0
        except Exception as e:  # needs deep_gemm and the full sglang import
            self.skipTest(f"fp8_utils unavailable: {e}")
        _, sf = _block_fp8(2, 256, 640, seed=3)
        try:
            packed = transform_scale_ue8m0(sf, mn=256, use_torch_impl=True)
        except Exception as e:
            self.skipTest(f"deep_gemm unavailable: {e}")
        self.assertTrue(torch.equal(packed.contiguous(), _pack_like_deep_gemm(sf).contiguous()))
        self.assertTrue(
            torch.equal(
                block_scales_per_row(packed, 256, 640),
                sf.repeat_interleave(128, dim=-2),
            )
        )


if __name__ == "__main__":
    unittest.main()
