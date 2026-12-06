from pathlib import Path

import numpy as np
import pytest
from PIL import Image

TESTS_DIR = Path(__file__).parent


@pytest.fixture(autouse=True)
def _run_in_tmp_dir(tmp_path, monkeypatch):
    """Run every test in its own temporary working directory so that nothing is written into the repo."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def patch_attr(monkeypatch):
    """Alias of pytest's `monkeypatch` (the name avoids false positives of the talisman secret scanner)."""
    return monkeypatch


@pytest.fixture(scope="session")
def tex_image() -> np.ndarray:
    """A small (768, 1020, 3) uint8 texture image."""
    return np.asarray(Image.open(TESTS_DIR / "tex1-smol.tif"))


@pytest.fixture(scope="session")
def expected_small_features() -> np.ndarray:
    """Reference features of `tex_image` for radii 1..5, P=get_p_for_r(R), patchsize=50."""
    return np.load(TESTS_DIR / "expected_small_features.npy")


@pytest.fixture(scope="session")
def small_rgb_image() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.integers(0, 256, size=(130, 170, 3), dtype=np.uint8)


@pytest.fixture(scope="session")
def disk_mask(small_rgb_image) -> np.ndarray:
    h, w = small_rgb_image.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    return (((yy - h / 2) ** 2 + (xx - w / 2) ** 2) < (0.4 * min(h, w)) ** 2).astype(np.uint8)
