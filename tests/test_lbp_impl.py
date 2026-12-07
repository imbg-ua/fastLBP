import numpy as np
import pytest
import skimage as ski

from fastlbp import get_p_for_r
from fastlbp.lbp import (
    local_binary_pattern,
    uniform_lbp_uint8,
    uniform_lbp_uint8_masked,
    uniform_lbp_uint8_padded_absolute,
    uniform_lbp_uint8_padded_absolute_masked,
    uniform_lbp_uint8_padded_absolute_patch_masked,
    uniform_lbp_uint8_patch_masked,
)

RADII = [1, 1.5, 2, 3, 5, 8, 14]


def _random_image(rng, h, w):
    return rng.integers(0, 256, size=(h, w), dtype=np.uint8)


@pytest.mark.parametrize("R", RADII)
def test_uniform_lbp_matches_skimage(R):
    rng = np.random.default_rng(int(R * 10))
    P = int(get_p_for_r(R)[0])
    for _ in range(3):
        h, w = rng.integers(20, 150, 2)
        data = _random_image(rng, h, w)
        expected = ski.feature.local_binary_pattern(data, P=P, R=R, method="uniform").astype(np.uint16)
        result = uniform_lbp_uint8(data, P=P, R=R)
        assert result.dtype == np.uint16
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("P, R", [(8, 1), (4, 2), (16, 3)])
def test_uniform_lbp_non_default_npoints(P, R):
    data = _random_image(np.random.default_rng(0), 64, 80)
    expected = ski.feature.local_binary_pattern(data, P=P, R=R, method="uniform").astype(np.uint16)
    np.testing.assert_array_equal(uniform_lbp_uint8(data, P=P, R=R), expected)


@pytest.mark.parametrize("method", ["default", "ror", "uniform", "nri_uniform", "var"])
def test_local_binary_pattern_matches_skimage(method):
    data = _random_image(np.random.default_rng(1), 40, 50).astype(np.float64)
    expected = ski.feature.local_binary_pattern(data, P=8, R=1.5, method=method)
    np.testing.assert_allclose(local_binary_pattern(data, 8, 1.5, method), expected, equal_nan=True)


@pytest.mark.parametrize("R", [1, 3, 5])
def test_padded_absolute_matches_full_image(R):
    """Computing a padded sub-region gives the same codes as the full image."""
    P = int(get_p_for_r(R)[0])
    data = _random_image(np.random.default_rng(2), 100, 120)
    full = uniform_lbp_uint8(data, P, R)

    pad = R + 1
    r0, c0, h, w = 30, 40, 25, 35
    region = np.ascontiguousarray(data[r0 - pad : r0 + h + pad, c0 - pad : c0 + w + pad])
    result = uniform_lbp_uint8_padded_absolute(region, P, R, r0, c0, [pad, pad, pad, pad])
    np.testing.assert_array_equal(result, full[r0 : r0 + h, c0 : c0 + w])


def test_padded_absolute_masked_uses_region_coordinates():
    """Regression: the pixel mask used to be indexed with (r - top, c - bottom) instead of (r - top, c - left)."""
    rng = np.random.default_rng(3)
    data = _random_image(rng, 60, 70)
    top, bottom, left, right = 2, 5, 7, 1
    region = (slice(top, 60 - bottom), slice(left, 70 - right))
    mask = (rng.random((60, 70)) > 0.5).astype(np.uint8)
    expected = uniform_lbp_uint8_masked(data, mask, 13, 2)[region]
    result = uniform_lbp_uint8_padded_absolute_masked(
        data, np.ascontiguousarray(mask[region]), 13, 2, top, left, [top, bottom, left, right]
    )
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("num_threads", [2, 3, 8])
def test_num_threads_gives_identical_results(num_threads):
    rng = np.random.default_rng(4)
    data = _random_image(rng, 97, 83)
    mask = (rng.random(data.shape) > 0.3).astype(np.uint8)
    patch_mask = (rng.random((97 // 10, 83 // 10)) > 0.3).astype(np.uint8)
    for fn, args in [
        (uniform_lbp_uint8, (data, 19, 3)),
        (uniform_lbp_uint8_masked, (data, mask, 19, 3)),
        (uniform_lbp_uint8_patch_masked, (data, patch_mask, 10, 19, 3)),
        (uniform_lbp_uint8_padded_absolute, (data, 19, 3, 5, 6, [5, 4, 6, 3])),
        (
            uniform_lbp_uint8_padded_absolute_patch_masked,
            (data, patch_mask[:8, :7], 10, 19, 3, 5, 6, [5, 4, 6, 3]),
        ),
    ]:
        np.testing.assert_array_equal(fn(*args, num_threads=num_threads), fn(*args))


def test_read_only_input():
    data = _random_image(np.random.default_rng(5), 30, 30)
    data.setflags(write=False)
    np.testing.assert_array_equal(uniform_lbp_uint8(data, 8, 1), uniform_lbp_uint8(data.copy(), 8, 1))


def test_input_validation():
    with pytest.raises(AssertionError):
        uniform_lbp_uint8(np.zeros((10, 10), dtype=np.float32), 8, 1)
    with pytest.raises(AssertionError):
        uniform_lbp_uint8(np.zeros((10, 10, 3), dtype=np.uint8), 8, 1)


@pytest.mark.slow
@pytest.mark.parametrize("R", [2, 3, 4])
def test_uniform_lbp_matches_skimage_big(R):
    rng = np.random.default_rng(R)
    P = int(get_p_for_r(R)[0])
    data = _random_image(rng, 2000, 3000)
    expected = ski.feature.local_binary_pattern(data, P=P, R=R, method="uniform").astype(np.uint16)
    np.testing.assert_array_equal(uniform_lbp_uint8(data, P=P, R=R), expected)


@pytest.mark.parametrize("R", [1.5, 8, 30])
@pytest.mark.parametrize("num_threads", [1, 4])
def test_padded_absolute_regions_across_tiles(R, num_threads):
    """Sub-images of many shapes/offsets (smaller than, equal to and straddling the 64 px kernel tiles)
    give the codes of the full image, with any thread count."""
    rng = np.random.default_rng(7)
    img = _random_image(rng, 301, 263)
    P = int(get_p_for_r(R)[0])
    full = uniform_lbp_uint8(img, P, R)
    h, w = img.shape
    pad = int(np.ceil(R)) + 1
    for r0, c0, dr, dc in [(0, 0, 1, 1), (5, 70, 63, 65), (64, 64, 64, 64), (100, 3, 130, 7), (37, 1, 200, 129)]:
        top, left = min(pad, r0), min(pad, c0)
        bottom, right = min(pad, h - r0 - dr), min(pad, w - c0 - dc)
        sub = np.ascontiguousarray(img[r0 - top : r0 + dr + bottom, c0 - left : c0 + dc + right])
        codes = uniform_lbp_uint8_padded_absolute(sub, P, R, r0, c0, [top, bottom, left, right], num_threads)
        np.testing.assert_array_equal(codes, full[r0 : r0 + dr, c0 : c0 + dc])
