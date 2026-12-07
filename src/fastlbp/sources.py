"""Lazy image sources: read chunks (with their LBP halo) straight from Zarr or any sliceable array.

`run_fastlbp` normally copies the whole image into shared memory before starting the workers.
With a lazy source (a Zarr array, a path/URL of one, or any array-like that supports numpy
slicing) every worker instead reads only the chunk it works on plus a halo of
``ceil(radius) + 1`` pixels, so the image never has to fit into RAM and can live on local disk
or in object storage (S3, GCS, ...).

The LBP kernel samples neighbours at absolute image coordinates, so the features are
bit-identical to processing the whole in-memory image.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from typing import Any

import numpy as np

# The source used by the worker processes; set once per process by the pool initializer.
_SOURCE: Any = None


def is_lazy_source(img_data: Any) -> bool:
    """True for inputs that are read chunk-wise by the workers instead of being copied into RAM."""
    if isinstance(img_data, np.ndarray):
        return False
    if isinstance(img_data, (str, os.PathLike)):
        return True
    return hasattr(img_data, "shape") and hasattr(img_data, "dtype") and hasattr(img_data, "__getitem__")


def open_source(img_data: Any) -> Any:
    """Open a path/URL as a read-only Zarr array; return array-likes unchanged."""
    if not isinstance(img_data, (str, os.PathLike)):
        return img_data
    try:
        import zarr
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("reading images from a path requires zarr: pip install 'fastlbp[zarr]'") from e
    return zarr.open_array(os.fspath(img_data) if isinstance(img_data, os.PathLike) else img_data, mode="r")


def source_shape(source: Any) -> tuple[int, int, int]:
    """(h, w, nchannels) of a 2d (h, w) or 3d (h, w, c) source."""
    shape = tuple(int(n) for n in source.shape)
    if len(shape) == 2:
        return shape[0], shape[1], 1
    return shape  # type: ignore[return-value]


def read_region(source: Any, channel: int, r0: int, r1: int, c0: int, c1: int) -> np.ndarray:
    """A C-contiguous uint8 copy of `source[r0:r1, c0:c1, channel]` (or `[r0:r1, c0:c1]` for 2d sources)."""
    if len(source.shape) == 2:
        region = source[r0:r1, c0:c1]
    else:
        region = source[r0:r1, c0:c1, channel]
    return np.ascontiguousarray(np.asarray(region), dtype=np.uint8)


def set_source(source: Any) -> None:
    global _SOURCE
    _SOURCE = source


def _zarr_single_decode_thread() -> Any:
    """Make zarr decode chunks on a single thread; returns zarr's config context (or None).

    Every fastLBP worker is one process doing one job at a time, so zarr's decode thread pool
    only adds per-thread malloc arenas (~130 MB per worker measured on an 8k x 8k slide).
    """
    zarr = sys.modules.get("zarr")
    config = getattr(zarr, "config", None)
    if config is None:  # zarr not used, or zarr 2 (no config)
        return None
    try:
        return config.set({"threading.max_workers": 1})
    except Exception:  # pragma: no cover - unknown zarr version
        return None


def init_worker_source(source: Any) -> None:
    """Pool initializer part: make `source` available to this (child) process."""
    set_source(source)
    if source is not None:
        _zarr_single_decode_thread()


@contextmanager
def in_process_source(source: Any):
    """Make `source` available to workers run in this process; restores zarr's config afterwards."""
    set_source(source)
    ctx = _zarr_single_decode_thread() if source is not None else None
    try:
        if ctx is None:
            yield
        else:
            with ctx:
                yield
    finally:
        set_source(None)


def get_source() -> Any:
    if _SOURCE is None:
        raise RuntimeError("fastlbp worker has no lazy image source (internal error)")
    return _SOURCE
