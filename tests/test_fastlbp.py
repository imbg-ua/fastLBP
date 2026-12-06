import logging
import os

import numpy as np
import pytest

import fastlbp
from fastlbp import get_p_for_r, run_chunked_fastlbp, run_fastlbp, run_patch_fastlbp
from fastlbp.lbp import uniform_lbp_uint8
from fastlbp.utils import patch_histograms

RADII = [1, 2, 3, 4, 5]
NPOINTS = get_p_for_r(RADII)


def reference_features(img, radii, npoints, patchsize, patch_mask=None):
    """Straightforward single-process implementation used as ground truth."""
    if img.ndim == 2:
        img = img[:, :, None]
    feats = []
    for c in range(img.shape[2]):
        channel = np.ascontiguousarray(img[:, :, c])
        for r, p in zip(radii, npoints):
            codes = uniform_lbp_uint8(channel, int(p), float(r))
            feats.append(patch_histograms(codes, patchsize, int(p) + 2, patch_mask))
    return np.concatenate(feats, axis=-1)


class TestRunFastlbp:
    def test_matches_reference_file(self, tex_image, expected_small_features):
        result = run_fastlbp(tex_image, RADII, NPOINTS, patchsize=50, ncpus=1)
        assert result.dtype == expected_small_features.dtype
        np.testing.assert_array_equal(result, expected_small_features)

    def test_multiprocessing_gives_same_result(self, tex_image, expected_small_features):
        result = run_fastlbp(tex_image, RADII, NPOINTS, patchsize=50, ncpus=2)
        np.testing.assert_array_equal(result, expected_small_features)

    def test_savefile(self, tex_image, expected_small_features):
        result = run_fastlbp(tex_image, RADII, NPOINTS, patchsize=50, ncpus=1, savefile="out/features")
        assert result.output_abspath == os.path.abspath("out/features.npy")
        assert result.patch_mask is None
        np.testing.assert_array_equal(np.load(result.output_abspath), expected_small_features)

    def test_does_not_overwrite_output(self, small_rgb_image, caplog):
        with open("features.npy", "wb") as f:
            f.write(b"sentinel")
        with caplog.at_level(logging.ERROR, logger="fastlbp"):
            result = run_fastlbp(small_rgb_image, [1], [8], patchsize=10, ncpus=1, savefile="features.npy")
        assert result.patch_mask is None
        assert open("features.npy", "rb").read() == b"sentinel"

        result = run_fastlbp(
            small_rgb_image, [1], [8], patchsize=10, ncpus=1, savefile="features.npy", overwrite_output=True
        )
        assert np.load(result.output_abspath).shape == (13, 17, 3 * 10)

    def test_grayscale_2d_input(self, small_rgb_image):
        gray = np.ascontiguousarray(small_rgb_image[:, :, 0])
        result = run_fastlbp(gray, RADII, NPOINTS, patchsize=16, ncpus=1)
        np.testing.assert_array_equal(result, reference_features(gray, RADII, NPOINTS, 16))

    def test_non_contiguous_input(self, small_rgb_image):
        view = small_rgb_image[::-1, :, ::-1]  # negative strides
        result = run_fastlbp(view, [1, 2], [8, 13], patchsize=16, ncpus=1)
        np.testing.assert_array_equal(result, reference_features(view, [1, 2], [8, 13], 16))

    @pytest.mark.parametrize("method", ["any", "all"])
    def test_img_mask(self, small_rgb_image, disk_mask, method):
        result = run_fastlbp(
            small_rgb_image, RADII, NPOINTS, patchsize=16, ncpus=1, img_mask=disk_mask, mask_method=method
        )
        patch_mask = fastlbp.patchify_image_mask(disk_mask, 16, method=method)
        assert 0 < patch_mask.sum() < patch_mask.size
        expected = reference_features(small_rgb_image, RADII, NPOINTS, 16, patch_mask)
        np.testing.assert_array_equal(result, expected)

    def test_patch_mask_is_returned(self, small_rgb_image, disk_mask):
        result = run_fastlbp(small_rgb_image, [1], [8], patchsize=16, ncpus=1, img_mask=disk_mask, savefile="f.npy")
        np.testing.assert_array_equal(result.patch_mask, fastlbp.patchify_image_mask(disk_mask, 16))

    def test_img_patch_mask(self, small_rgb_image):
        patch_mask = np.zeros((130 // 16, 170 // 16), dtype=np.uint8)
        patch_mask[2:5, 3:9] = 1
        result = run_fastlbp(small_rgb_image, RADII, NPOINTS, patchsize=16, ncpus=1, img_patch_mask=patch_mask)
        expected = reference_features(small_rgb_image, RADII, NPOINTS, 16, patch_mask)
        np.testing.assert_array_equal(result, expected)


class TestCache:
    def test_histograms_cache_is_used(self, tex_image, expected_small_features):
        kwargs = dict(patchsize=50, ncpus=1, img_name="cache_test", histograms_cache_dir="cache")
        first = run_fastlbp(tex_image, RADII, NPOINTS, **kwargs)
        np.testing.assert_array_equal(first, expected_small_features)
        assert os.path.isdir("cache")

        # The cache id does not depend on image contents, so the result must come from the cache.
        second = run_fastlbp(np.zeros_like(tex_image), RADII, NPOINTS, **kwargs)
        np.testing.assert_array_equal(second, expected_small_features)

    def test_lbp_codes_cache_is_used(self, small_rgb_image):
        kwargs = dict(patchsize=16, ncpus=1, img_name="codes", lbp_codes_cache_dir="codes_cache")
        first = run_fastlbp(small_rgb_image, RADII, NPOINTS, **kwargs)
        second = run_fastlbp(np.zeros_like(small_rgb_image), RADII, NPOINTS, **kwargs)
        np.testing.assert_array_equal(first, second)

    def test_chunked_cache_is_used(self, small_rgb_image):
        kwargs = dict(
            patchsize=16, ncpus=1, chunksize=3, img_name="chunks", histograms_cache_dir="c", lbp_codes_cache_dir="c"
        )
        first = run_fastlbp(small_rgb_image, RADII, NPOINTS, **kwargs)
        second = run_fastlbp(np.zeros_like(small_rgb_image), RADII, NPOINTS, **kwargs)
        np.testing.assert_array_equal(first, second)

    def test_lbp_codes_cache_is_reused_across_patch_sizes(self, small_rgb_image):
        kwargs = dict(ncpus=1, img_name="codes", lbp_codes_cache_dir="codes_cache")
        run_fastlbp(small_rgb_image, RADII, NPOINTS, patchsize=16, **kwargs)
        # different patch size, zero image: the result can only be right if the cached codes are used
        result = run_fastlbp(np.zeros_like(small_rgb_image), RADII, NPOINTS, patchsize=10, **kwargs)
        np.testing.assert_array_equal(result, reference_features(small_rgb_image, RADII, NPOINTS, 10))

    def test_lbp_codes_cache_with_mask_is_not_shared_across_patch_sizes(self, small_rgb_image, disk_mask):
        kwargs = dict(ncpus=1, img_name="codes", lbp_codes_cache_dir="codes_cache", img_mask=disk_mask)
        run_fastlbp(small_rgb_image, RADII, NPOINTS, patchsize=16, **kwargs)
        zeros = np.zeros_like(small_rgb_image)
        result = run_fastlbp(zeros, RADII, NPOINTS, patchsize=10, **kwargs)
        patch_mask = fastlbp.patchify_image_mask(disk_mask, 10)
        np.testing.assert_array_equal(result, reference_features(zeros, RADII, NPOINTS, 10, patch_mask))

    def test_new_radius_is_computed(self, small_rgb_image):
        kwargs = dict(patchsize=16, ncpus=1, img_name="incr", histograms_cache_dir="cache")
        run_fastlbp(small_rgb_image, [1, 2], [8, 13], **kwargs)
        result = run_fastlbp(small_rgb_image, [1, 2, 3], [8, 13, 19], **kwargs)
        np.testing.assert_array_equal(result, reference_features(small_rgb_image, [1, 2, 3], [8, 13, 19], 16))


class TestChunks:
    @pytest.mark.parametrize("chunksize", [None, 1, 2, 3, 7, 100])
    def test_result_does_not_depend_on_chunksize(self, small_rgb_image, chunksize):
        expected = reference_features(small_rgb_image, RADII, NPOINTS, 16)
        result = run_fastlbp(small_rgb_image, RADII, NPOINTS, patchsize=16, ncpus=2, chunksize=chunksize)
        np.testing.assert_array_equal(result, expected)

    def test_matches_reference_file(self, tex_image, expected_small_features):
        result = run_fastlbp(tex_image, RADII, NPOINTS, patchsize=50, ncpus=2, chunksize=4)
        np.testing.assert_array_equal(result, expected_small_features)

    @pytest.mark.parametrize("method", ["any", "all"])
    def test_img_mask(self, small_rgb_image, disk_mask, method):
        kwargs = dict(patchsize=16, ncpus=1, img_mask=disk_mask, mask_method=method)
        single = run_fastlbp(small_rgb_image, RADII, NPOINTS, **kwargs)
        chunked = run_fastlbp(small_rgb_image, RADII, NPOINTS, chunksize=3, **kwargs)
        np.testing.assert_array_equal(single, chunked)

    def test_invalid_chunksize(self, small_rgb_image):
        with pytest.raises(ValueError, match="chunksize"):
            run_fastlbp(small_rgb_image, [1], [8], patchsize=16, ncpus=1, chunksize=0)

    def test_deprecated_run_chunked_fastlbp(self, small_rgb_image):
        expected = run_fastlbp(small_rgb_image, RADII, NPOINTS, patchsize=16, ncpus=1)
        with pytest.warns(DeprecationWarning, match="run_chunked_fastlbp"):
            result = run_chunked_fastlbp(small_rgb_image, RADII, NPOINTS, 16, 1, chunksize=2)
        np.testing.assert_array_equal(result, expected)


class TestThreads:
    @pytest.mark.parametrize("ncpus", [1, 2, 4])
    def test_threads_do_not_change_result(self, small_rgb_image, ncpus):
        """Few jobs and several CPUs: the leftover CPUs are used as OpenMP threads inside each job."""
        gray = np.ascontiguousarray(small_rgb_image[:, :, 1])
        result = run_fastlbp(gray, [3], [19], patchsize=16, ncpus=ncpus)
        np.testing.assert_array_equal(result, reference_features(gray, [3], [19], 16))

    def test_split_cpus(self):
        import fastlbp.fastlbp as pipeline

        split_cpus = getattr(pipeline, "__split_cpus")  # avoid name mangling inside the class
        threads = 4 if fastlbp.lbp.openmp_enabled() else 1
        assert split_cpus(8, 2) == (2, threads)
        assert split_cpus(8, 100) == (8, 1)
        assert split_cpus(1, 5) == (1, 1)


class TestPatch:
    def test_matches_regular(self, small_rgb_image):
        patchsize = 16
        expected = reference_features(small_rgb_image, RADII, NPOINTS, patchsize)
        offset = (patchsize - 1) // 2
        patches = [(0, 0), (3, 5), (7, 9), (2, 0)]  # (patch row, patch col), includes image borders
        centers = [(pr * patchsize + offset, pc * patchsize + offset) for pr, pc in patches]

        features, raw = run_patch_fastlbp(small_rgb_image, centers, RADII, NPOINTS, patchsize, ncpus=2)
        assert raw is None
        assert len(features) == len(patches)
        for (pr, pc), f in zip(patches, features):
            np.testing.assert_array_equal(f, expected[pr, pc])

    def test_return_raw_features(self, small_rgb_image):
        features, raw = run_patch_fastlbp(small_rgb_image, [(40, 40)], [1], [8], 16, ncpus=1, return_raw_features=True)
        assert len(raw) == 3  # 3 channels x 1 radius x 1 patch
        assert all(r.shape == (16, 16) for r in raw)

    def test_patch_outside_image(self, small_rgb_image):
        with pytest.raises(ValueError, match="does not fit"):
            run_patch_fastlbp(small_rgb_image, [(2, 2)], [1], [8], 16, ncpus=1)


class TestValidation:
    @pytest.mark.parametrize(
        "kwargs, exc",
        [
            (dict(img_data=np.zeros((50, 50), dtype=np.float32)), TypeError),
            (dict(img_data=np.zeros((50,), dtype=np.uint8)), ValueError),
            (dict(radii_list=[1, 2], npoints_list=[8]), ValueError),
            (dict(radii_list=[], npoints_list=[]), ValueError),
            (dict(npoints_list=[0]), ValueError),
            (dict(patchsize=0), ValueError),
            (dict(patchsize=100), ValueError),
            (dict(ncpus=0), ValueError),
            (dict(img_mask=np.ones((10, 10), dtype=np.uint8)), ValueError),
            (dict(img_mask=np.ones((50, 50), dtype=bool)), TypeError),
            (dict(img_patch_mask=np.ones((3, 3), dtype=np.uint8)), ValueError),
        ],
    )
    def test_invalid_arguments(self, kwargs, exc):
        args = dict(
            img_data=np.zeros((50, 50), dtype=np.uint8), radii_list=[1], npoints_list=[8], patchsize=10, ncpus=1
        )
        args.update(kwargs)
        with pytest.raises(exc):
            run_fastlbp(**args)

    def test_logger_level_is_restored_after_error(self):
        log = logging.getLogger("fastlbp")
        before = log.level
        with pytest.raises(ValueError):
            run_fastlbp(np.zeros((50, 50), dtype=np.uint8), [1], [8], patchsize=0, ncpus=1, verbosity=4)
        assert log.level == before


class TestWorkerErrors:
    def test_worker_exception_propagates(self, small_rgb_image, patch_attr):
        """A failing job must fail the pipeline instead of silently producing zeros."""
        import fastlbp.workers as workers

        def boom(*args, **kwargs):
            raise RuntimeError("boom")

        patch_attr.setattr(workers, "uniform_lbp_uint8_padded_absolute", boom)
        with pytest.raises(RuntimeError, match="boom"):
            run_fastlbp(small_rgb_image, [1], [8], patchsize=16, ncpus=1)

    def test_shared_memory_is_released_on_error(self, small_rgb_image, patch_attr):
        import fastlbp.fastlbp as pipeline
        import fastlbp.workers as workers

        created = []
        original = pipeline.shared_memory.SharedMemory

        def tracking(*args, **kwargs):
            shm = original(*args, **kwargs)
            if kwargs.get("create"):
                created.append(shm.name)
            return shm

        patch_attr.setattr(pipeline.shared_memory, "SharedMemory", tracking)
        patch_attr.setattr(workers, "uniform_lbp_uint8_padded_absolute", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            run_fastlbp(small_rgb_image, [1], [8], patchsize=16, ncpus=1)

        assert created
        for name in created:
            with pytest.raises(FileNotFoundError):
                original(name=name)
