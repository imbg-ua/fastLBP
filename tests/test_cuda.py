"""
Tests of the CUDA pipeline.

`TestCudaPipelineLogic` replaces the GPU kernel by the CPU implementation, so the pipeline logic
(chunking, padding, masks, raw features, caching) is tested on any machine.
`TestCudaKernel` runs the real kernel and is skipped unless a CUDA device is available.
"""

import numpy as np
import pytest

import fastlbp
import fastlbp.fastlbp as pipeline
import fastlbp.workers as workers
from fastlbp import get_p_for_r, run_cuda_fastlbp, run_fastlbp
from fastlbp.lbp import uniform_lbp_uint8_padded_absolute

RADII = [1, 2, 3, 4, 5]
NPOINTS = get_p_for_r(RADII)


def fake_cuda_lbp(image, out, P, R, row_origin=0, col_origin=0):
    """CPU stand-in with the same signature and semantics as `fastlbp._lbp_gpu.cuda_lbp`."""
    out[...] = uniform_lbp_uint8_padded_absolute(
        np.ascontiguousarray(image), int(P), float(R), row_origin, col_origin, [0, 0, 0, 0]
    )


@pytest.fixture
def mock_cuda(patch_attr):
    patch_attr.setattr(workers, "cuda_lbp", fake_cuda_lbp)
    patch_attr.setattr(workers, "_HAS_CUDA_EXT", True)
    patch_attr.setattr(pipeline, "cuda_build_available", lambda: True)


class TestCudaPipelineLogic:
    @pytest.mark.parametrize("chunksize", [None, 1, 3, 100])
    def test_matches_cpu(self, mock_cuda, small_rgb_image, chunksize):
        expected = run_fastlbp(small_rgb_image, RADII, NPOINTS, patchsize=16, ncpus=1)
        result, raw = run_cuda_fastlbp(small_rgb_image, RADII, NPOINTS, patchsize=16, chunksize=chunksize)
        assert raw is None
        np.testing.assert_array_equal(result, expected)

    def test_matches_reference_file(self, mock_cuda, tex_image, expected_small_features):
        result, _ = run_cuda_fastlbp(tex_image, RADII, NPOINTS, patchsize=50, chunksize=4)
        np.testing.assert_array_equal(result, expected_small_features)

    @pytest.mark.parametrize("chunksize", [None, 3])
    def test_img_mask(self, mock_cuda, small_rgb_image, disk_mask, chunksize):
        expected = run_fastlbp(small_rgb_image, RADII, NPOINTS, patchsize=16, ncpus=1, img_mask=disk_mask)
        result, _ = run_cuda_fastlbp(
            small_rgb_image, RADII, NPOINTS, patchsize=16, chunksize=chunksize, img_mask=disk_mask
        )
        np.testing.assert_array_equal(result, expected)

    @pytest.mark.parametrize("chunksize", [None, 3])
    def test_raw_features(self, mock_cuda, small_rgb_image, chunksize):
        _, raw = run_cuda_fastlbp(
            small_rgb_image, RADII, NPOINTS, patchsize=16, chunksize=chunksize, return_raw_features=True
        )
        h, w, c = small_rgb_image.shape
        assert raw.shape == (h, w, c * len(RADII))
        covered_h, covered_w = (h, w) if chunksize is None else (h // 16 * 16, w // 16 * 16)
        for ch in range(c):
            channel = np.ascontiguousarray(small_rgb_image[:, :, ch])
            for k, (r, p) in enumerate(zip(RADII, NPOINTS)):
                expected = fastlbp.lbp.uniform_lbp_uint8(channel, int(p), float(r))
                np.testing.assert_array_equal(
                    raw[:covered_h, :covered_w, ch * len(RADII) + k], expected[:covered_h, :covered_w]
                )

    def test_cache(self, mock_cuda, small_rgb_image):
        kwargs = dict(patchsize=16, chunksize=3, img_name="gpu", histograms_cache_dir="c", lbp_codes_cache_dir="c")
        first, _ = run_cuda_fastlbp(small_rgb_image, RADII, NPOINTS, **kwargs)
        second, _ = run_cuda_fastlbp(np.zeros_like(small_rgb_image), RADII, NPOINTS, **kwargs)
        np.testing.assert_array_equal(first, second)

    def test_savefile(self, mock_cuda, small_rgb_image):
        result, _ = run_cuda_fastlbp(small_rgb_image, [1], [8], patchsize=16, savefile="gpu.npy")
        assert np.load(result.output_abspath).shape == (8, 10, 30)


def test_helpful_error_without_cuda(patch_attr, small_rgb_image):
    patch_attr.setattr(pipeline, "cuda_build_available", lambda: False)
    with pytest.raises(ImportError, match="without CUDA support"):
        run_cuda_fastlbp(small_rgb_image, [1], [8], patchsize=16)


def test_availability_helpers():
    assert isinstance(fastlbp.is_cuda_available(), bool)
    assert isinstance(fastlbp.cuda_build_available(), bool)
    if not fastlbp.cuda_build_available():
        assert not fastlbp.is_cuda_available()
    info = fastlbp.show_config()
    assert info["fastlbp"] == fastlbp.__version__


@pytest.mark.skipif(not fastlbp.is_cuda_available(), reason="no CUDA device or fastlbp built without CUDA")
class TestCudaKernel:
    def test_kernel_matches_cpu(self, small_rgb_image):
        from fastlbp._lbp_gpu import cuda_lbp

        channel = np.ascontiguousarray(small_rgb_image[:, :, 0])
        for r, p in zip(RADII + [7.5], list(NPOINTS) + [24]):
            out = np.zeros(channel.shape, dtype=np.uint16)
            cuda_lbp(channel, out, int(p), float(r))
            np.testing.assert_array_equal(out, fastlbp.lbp.uniform_lbp_uint8(channel, int(p), float(r)))

    @pytest.mark.parametrize("chunksize", [None, 3])
    def test_pipeline_matches_cpu(self, tex_image, expected_small_features, chunksize):
        result, _ = run_cuda_fastlbp(tex_image, RADII, NPOINTS, patchsize=50, chunksize=chunksize)
        np.testing.assert_array_equal(result, expected_small_features)
