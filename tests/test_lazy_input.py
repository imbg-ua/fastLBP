"""run_fastlbp with lazy input (Zarr arrays, paths, other sliceable array-likes)."""

import math

import numpy as np
import pytest

import fastlbp
from fastlbp import get_p_for_r, run_fastlbp, run_patch_fastlbp
from fastlbp.sources import is_lazy_source

zarr = pytest.importorskip("zarr")

RADII = [1, 2, 3, 4, 5]
NPOINTS = get_p_for_r(RADII)


class RecordingArray:
    """A picklable numpy-backed array-like that records the regions it is asked for."""

    def __init__(self, data: np.ndarray):
        self.data = data
        self.reads: list[tuple[slice, ...]] = []

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    def __getitem__(self, selection):
        self.reads.append(selection)
        return self.data[selection]


def to_zarr(img: np.ndarray, store=None, chunks=(32, 32)):
    chunks = chunks + img.shape[2:]
    arr = zarr.create_array(store if store is not None else {}, shape=img.shape, chunks=chunks, dtype=img.dtype)
    arr[...] = img
    return arr


@pytest.fixture(scope="module")
def numpy_features(small_rgb_image):
    return run_fastlbp(small_rgb_image, RADII, NPOINTS, patchsize=16, ncpus=1)


def test_is_lazy_source(small_rgb_image):
    assert not is_lazy_source(small_rgb_image)
    assert is_lazy_source("image.zarr")
    assert is_lazy_source(to_zarr(small_rgb_image))
    assert is_lazy_source(RecordingArray(small_rgb_image))
    assert not is_lazy_source([[1, 2], [3, 4]])


@pytest.mark.parametrize("ncpus", [1, 3])
@pytest.mark.parametrize("chunksize", [None, 1, 3, 100])
def test_zarr_matches_numpy(small_rgb_image, numpy_features, ncpus, chunksize):
    result = run_fastlbp(to_zarr(small_rgb_image), RADII, NPOINTS, patchsize=16, ncpus=ncpus, chunksize=chunksize)
    assert result.dtype == numpy_features.dtype
    np.testing.assert_array_equal(result, numpy_features)


def test_matches_reference_file(tex_image, expected_small_features):
    result = run_fastlbp(to_zarr(tex_image, chunks=(100, 100)), RADII, NPOINTS, patchsize=50, ncpus=2, chunksize=4)
    np.testing.assert_array_equal(result, expected_small_features)


def test_path_input(small_rgb_image, numpy_features, tmp_path):
    path = tmp_path / "img.zarr"
    to_zarr(small_rgb_image, store=str(path))
    for img in (str(path), path):
        result = run_fastlbp(img, RADII, NPOINTS, patchsize=16, ncpus=2)
        np.testing.assert_array_equal(result, numpy_features)


def test_large_radius_reaches_beyond_neighbour_chunks(small_rgb_image):
    """The halo (ceil(R) + 1 = 31 px) is larger than a chunk (16 px)."""
    radii, npoints = [30.0], [16]
    expected = run_fastlbp(small_rgb_image, radii, npoints, patchsize=16, ncpus=1)
    result = run_fastlbp(to_zarr(small_rgb_image, chunks=(8, 8)), radii, npoints, patchsize=16, ncpus=2, chunksize=1)
    np.testing.assert_array_equal(result, expected)


def test_grayscale_2d_zarr(small_rgb_image):
    gray = np.ascontiguousarray(small_rgb_image[:, :, 1])
    expected = run_fastlbp(gray, RADII, NPOINTS, patchsize=16, ncpus=1)
    result = run_fastlbp(to_zarr(gray), RADII, NPOINTS, patchsize=16, ncpus=2, chunksize=2)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("method", ["any", "all"])
def test_img_mask(small_rgb_image, disk_mask, method):
    kwargs = dict(patchsize=16, ncpus=2, img_mask=disk_mask, mask_method=method)
    expected = run_fastlbp(small_rgb_image, RADII, NPOINTS, chunksize=2, **kwargs)
    result = run_fastlbp(to_zarr(small_rgb_image), RADII, NPOINTS, chunksize=2, **kwargs)
    np.testing.assert_array_equal(result, expected)


def test_reads_only_chunk_plus_halo(small_rgb_image, numpy_features):
    """No job reads more than its chunk plus a halo of ceil(R) + 1 pixels (in-process run)."""
    src = RecordingArray(small_rgb_image)
    chunksize, patchsize = 2, 16
    result = run_fastlbp(src, RADII, NPOINTS, patchsize=patchsize, ncpus=1, chunksize=chunksize)
    np.testing.assert_array_equal(result, numpy_features)

    chunk_px = chunksize * patchsize
    max_halo = math.ceil(max(RADII)) + 1
    nchunks = math.ceil((small_rgb_image.shape[0] // patchsize) / chunksize) * math.ceil(
        (small_rgb_image.shape[1] // patchsize) / chunksize
    )
    assert len(src.reads) == nchunks * len(RADII) * small_rgb_image.shape[2]
    for rows, cols, channel in src.reads:
        assert isinstance(channel, int)
        assert rows.stop - rows.start <= chunk_px + 2 * max_halo
        assert cols.stop - cols.start <= chunk_px + 2 * max_halo


def test_default_chunksize_for_lazy_input(small_rgb_image, patch_attr):
    patch_attr.setattr(fastlbp.fastlbp, "LAZY_CHUNK_PIXELS", 48)  # 3 patches of 16 px
    src = RecordingArray(small_rgb_image)
    result = run_fastlbp(src, [1], [8], patchsize=16, ncpus=1)
    np.testing.assert_array_equal(result, run_fastlbp(small_rgb_image, [1], [8], patchsize=16, ncpus=1))
    # 130x170 px -> 8x10 patches -> 3x4 chunks of 3x3 patches, 3 channels, 1 radius
    assert len(src.reads) == 3 * 4 * 3


def test_histogram_cache_resumes(small_rgb_image, numpy_features, tmp_path):
    kwargs = dict(patchsize=16, ncpus=2, chunksize=3, histograms_cache_dir=str(tmp_path / "cache"))
    first = run_fastlbp(to_zarr(small_rgb_image), RADII, NPOINTS, **kwargs)
    np.testing.assert_array_equal(first, numpy_features)
    src = RecordingArray(small_rgb_image)
    second = run_fastlbp(src, RADII, NPOINTS, **{**kwargs, "ncpus": 1})
    np.testing.assert_array_equal(second, numpy_features)
    assert src.reads == []  # everything came from the cache


def test_savefile(small_rgb_image, numpy_features):
    result = run_fastlbp(to_zarr(small_rgb_image), RADII, NPOINTS, patchsize=16, ncpus=2, savefile="feats.npy")
    np.testing.assert_array_equal(np.load(result.output_abspath), numpy_features)


def test_rejects_wrong_dtype_and_shape(small_rgb_image):
    with pytest.raises(TypeError, match="uint8"):
        run_fastlbp(to_zarr(small_rgb_image.astype(np.uint16)), [1], [8], patchsize=16, ncpus=1)
    with pytest.raises(ValueError, match="shape"):
        run_fastlbp(to_zarr(small_rgb_image[None]), [1], [8], patchsize=16, ncpus=1)


def test_other_pipelines_reject_lazy_input(small_rgb_image):
    with pytest.raises(TypeError, match="supported by run_fastlbp"):
        run_patch_fastlbp(to_zarr(small_rgb_image), [(20, 20)], [1], [8], patchsize=16, ncpus=1)


def test_in_process_run_restores_zarr_config(small_rgb_image):
    before = zarr.config.get("threading.max_workers")
    run_fastlbp(to_zarr(small_rgb_image), [1], [8], patchsize=16, ncpus=1)
    assert zarr.config.get("threading.max_workers") == before
