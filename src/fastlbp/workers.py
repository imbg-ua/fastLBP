"""Worker functions executed in the process pool (or sequentially for CUDA).

Each worker receives a ``(row_id, job)`` tuple produced by ``DataFrame.iterrows()``
where ``job`` describes one (channel, radius[, chunk/patch]) unit of work and
the names of the shared memory segments holding the input image, the optional
patch mask and the output feature array.

Workers log and **re-raise** exceptions so that a failing job aborts the whole
pipeline instead of silently leaving zeros in the output.
"""

import logging
import os
import time
from contextlib import ExitStack
from multiprocessing import shared_memory

import numpy as np

from .common import _features_dtype, _raw_features_dtype
from .lbp import (
    uniform_lbp_uint8,
    uniform_lbp_uint8_padded_absolute,
    uniform_lbp_uint8_padded_absolute_patch_masked,
    uniform_lbp_uint8_patch_masked,
)
from .utils import get_padded_region, patch_histograms

try:
    from ._lbp_gpu import cuda_lbp

    _HAS_CUDA_EXT = True
except ImportError:
    cuda_lbp = None
    _HAS_CUDA_EXT = False

log = logging.getLogger("fastlbp")


#####
# helpers


def _attach(stack: ExitStack, name: str) -> shared_memory.SharedMemory:
    """Attach to an existing shared memory segment and close it when `stack` exits."""
    shm = shared_memory.SharedMemory(name=name)
    stack.callback(shm.close)
    return shm


def _shm_array(stack: ExitStack, name: str, shape, dtype) -> np.ndarray:
    return np.ndarray(shape, dtype=dtype, buffer=_attach(stack, name).buf)


def _patch_mask_name(job) -> str:
    name = job.get("patch_mask_shm_name", "")
    return name if isinstance(name, str) else ""


def _try_load(path: str, caller: str, jobname: str, what: str):
    if not path:
        return None
    try:
        return np.load(path, mmap_mode="r")
    except (OSError, ValueError):
        log.debug(f"{caller}: worker {jobname}({os.getpid()}): no usable {what} cache at {path}")
        return None


def _try_save(path: str, arr: np.ndarray, caller: str, jobname: str, what: str) -> None:
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.save(path, arr)
    except OSError:
        log.warning(f"{caller}: worker {jobname}({os.getpid()}): computation successful, but cannot save {what} cache")


def _run_job_with_cache(job, caller: str, job_hist: np.ndarray, patchsize: int, patch_mask, compute_codes):
    """
    Shared caching logic of all pipelines.

    - `job_hist` is the (nprows, npcols, P+2) output view for this job.
    - `compute_codes()` returns the 2d array of LBP codes for the region covered by `job_hist`.
    - `patch_mask` is the (nprows, npcols) patch mask of that region or None.

    Returns the computed LBP codes or None if they were not computed (i.e. cache was used).
    """
    jobname = job["label"]
    tmp_fpath = job["tmp_fpath"]
    tmp_fpath_pixel = job["tmp_fpath_pixel"]
    nbins = job_hist.shape[-1]

    cached_hist = _try_load(tmp_fpath, caller, jobname, "histograms")
    cached_codes = _try_load(tmp_fpath_pixel, caller, jobname, "lbp codes")

    if cached_hist is not None:
        log.info(f"{caller}: worker {jobname}({os.getpid()}): cache found! copying to output.")
        np.copyto(job_hist, cached_hist)
    elif cached_codes is not None:
        log.info(f"{caller}: worker {jobname}({os.getpid()}): lbp codes cache found! Grouping into patches.")
        patch_histograms(cached_codes, patchsize, nbins, patch_mask, out=job_hist)
        if tmp_fpath:
            _try_save(tmp_fpath, job_hist, caller, jobname, "histograms")

    # Compute LBP codes if
    # 1. nothing was cached, or
    # 2. the lbp codes cache was requested but is missing (histograms cannot be "ungrouped").
    if cached_codes is not None or (cached_hist is not None and not tmp_fpath_pixel):
        return None

    codes = compute_codes()

    if cached_hist is None:
        patch_histograms(codes, patchsize, nbins, patch_mask, out=job_hist)
        if tmp_fpath:
            _try_save(tmp_fpath, job_hist, caller, jobname, "histograms")

    if tmp_fpath_pixel:
        _try_save(tmp_fpath_pixel, codes, caller, jobname, "lbp codes")

    return codes


def _chunk_geometry(job, h: int, w: int):
    """Pixel/patch coordinates and LBP paddings of a chunk job."""
    patchsize = job["patchsize"]
    chunksize = job["chunksize"]
    padding_radius = int(np.ceil(job["radius"])) + 1

    chunk_dim_0, chunk_dim_1 = int(job["chunk_dim_0"]), int(job["chunk_dim_1"])  # pixel-wise
    row_px = int(job["chunk_origin_0"]) * chunksize * patchsize
    col_px = int(job["chunk_origin_1"]) * chunksize * patchsize

    return dict(
        row_patches=row_px // patchsize,
        col_patches=col_px // patchsize,
        dim0_patches=chunk_dim_0 // patchsize,
        dim1_patches=chunk_dim_1 // patchsize,
        row_px=row_px,
        col_px=col_px,
        dim0=chunk_dim_0,
        dim1=chunk_dim_1,
        top=min(padding_radius, row_px),
        bottom=min(padding_radius, h - (row_px + chunk_dim_0)),
        left=min(padding_radius, col_px),
        right=min(padding_radius, w - (col_px + chunk_dim_1)),
    )


#####
# workers


def __worker_fastlbp(args):
    """Whole-image job: one (channel, radius) pair."""
    _, job = args
    caller = "run_fastlbp"
    jobname = job["label"]
    pid = os.getpid()
    log.info(f"{caller}: worker {pid}: starting job {jobname}")
    t0 = time.perf_counter()

    try:
        with ExitStack() as stack:
            shape = job["img_shape_0"], job["img_shape_1"], job["img_shape_2"]
            nchannels, h, w = shape
            patchsize = job["patchsize"]
            nprows, npcols = h // patchsize, w // patchsize
            offset, nbins = job["output_offset"], job["npoints"] + 2

            all_hist = _shm_array(
                stack, job["output_shm_name"], (nprows, npcols, job["total_nfeatures"]), _features_dtype
            )
            job_hist = all_hist[:, :, offset : offset + nbins]

            patch_mask = None
            if _patch_mask_name(job):
                patch_mask = _shm_array(stack, _patch_mask_name(job), (nprows, npcols), np.uint8)

            def compute_codes():
                img = _shm_array(stack, job["img_shm_name"], shape, job["img_pixel_dtype"])
                channel = img[job["channel"]]
                if patch_mask is not None:
                    log.debug(f"{caller}: worker {jobname}({pid}): using patch mask")
                    return uniform_lbp_uint8_patch_masked(
                        image=channel, patch_mask=patch_mask, patchsize=patchsize, P=job["npoints"], R=job["radius"]
                    )
                return uniform_lbp_uint8(image=channel, P=job["npoints"], R=job["radius"])

            _run_job_with_cache(job, caller, job_hist, patchsize, patch_mask, compute_codes)
    except Exception:
        log.exception(f"{caller}: worker {jobname}({pid}): exception! Aborting execution.")
        raise

    log.info(f"{caller}: worker {pid}: finished job {jobname} in {time.perf_counter()-t0:.5g}s")
    return 0


def __chunked_worker_fastlbp(df_row_args):
    """Chunked job: one (channel, radius, chunk) triple. The chunk is padded by radius+1 pixels."""
    _, job = df_row_args
    caller = "run_chunked_fastlbp"
    jobname = job["label"]
    pid = os.getpid()
    log.info(f"{caller}: worker {pid}: starting job {jobname}")
    t0 = time.perf_counter()

    try:
        with ExitStack() as stack:
            shape = job["img_shape_0"], job["img_shape_1"], job["img_shape_2"]
            nchannels, h, w = shape
            patchsize = job["patchsize"]
            nprows, npcols = h // patchsize, w // patchsize
            offset, nbins = job["output_offset"], job["npoints"] + 2
            g = _chunk_geometry(job, h, w)

            all_hist = _shm_array(
                stack, job["output_shm_name"], (nprows, npcols, job["total_nfeatures"]), _features_dtype
            )
            rows = slice(g["row_patches"], g["row_patches"] + g["dim0_patches"])
            cols = slice(g["col_patches"], g["col_patches"] + g["dim1_patches"])
            job_hist = all_hist[rows, cols, offset : offset + nbins]

            patch_mask_chunk = None
            if _patch_mask_name(job):
                patch_mask = _shm_array(stack, _patch_mask_name(job), (nprows, npcols), np.uint8)
                patch_mask_chunk = np.ascontiguousarray(patch_mask[rows, cols])

            def compute_codes():
                img = _shm_array(stack, job["img_shm_name"], shape, job["img_pixel_dtype"])
                chunk = np.ascontiguousarray(
                    get_padded_region(
                        img[job["channel"]],
                        g["row_px"],
                        g["col_px"],
                        g["dim0"],
                        g["dim1"],
                        g["top"],
                        g["bottom"],
                        g["left"],
                        g["right"],
                    )
                )
                common = dict(
                    image=chunk,
                    P=job["npoints"],
                    R=job["radius"],
                    abs_r=g["row_px"],
                    abs_c=g["col_px"],
                    paddings_top_bottom_left_right=[g["top"], g["bottom"], g["left"], g["right"]],
                )
                if patch_mask_chunk is not None:
                    log.debug(f"{caller}: worker {jobname}({pid}): using patch mask")
                    return uniform_lbp_uint8_padded_absolute_patch_masked(
                        patch_mask=patch_mask_chunk, patchsize=patchsize, **common
                    )
                return uniform_lbp_uint8_padded_absolute(**common)

            _run_job_with_cache(job, caller, job_hist, patchsize, patch_mask_chunk, compute_codes)
    except Exception:
        log.exception(f"{caller}: worker {jobname}({pid}): exception! Aborting execution.")
        raise

    log.info(f"{caller}: worker {pid}: finished job {jobname} in {time.perf_counter()-t0:.5g}s")
    return 0


def __single_patch_fastlbp_worker(df_row_args):
    """Single patch job: one (channel, radius, patch center) triple."""
    _, job = df_row_args
    caller = "run_patch_fastlbp"
    jobname = job["label"]
    pid = os.getpid()
    log.info(f"{caller}: worker {pid}: starting job {jobname}")
    t0 = time.perf_counter()

    try:
        with ExitStack() as stack:
            shape = job["img_shape_0"], job["img_shape_1"], job["img_shape_2"]
            nchannels, h, w = shape
            patchsize = job["patchsize"]
            offset, nbins = job["output_offset"], job["npoints"] + 2

            # patch extent around its center
            before = (patchsize - 1) // 2
            after = patchsize - 1 - before
            padding_radius = int(np.ceil(job["radius"])) + 1
            center_0, center_1 = job["patch_center_coords"]

            # absolute coordinates of the patch itself (without the LBP padding)
            top_0, left_0 = center_0 - before, center_1 - before
            bottom_0, right_0 = center_0 + after + 1, center_1 + after + 1
            if top_0 < 0 or left_0 < 0 or bottom_0 > h or right_0 > w:
                raise ValueError(f"patch centered at {(center_0, center_1)} does not fit into the image {(h, w)}")

            pad_top = min(padding_radius, top_0)
            pad_left = min(padding_radius, left_0)
            pad_bottom = min(padding_radius, h - bottom_0)
            pad_right = min(padding_radius, w - right_0)

            img = _shm_array(stack, job["img_shm_name"], shape, job["img_pixel_dtype"])
            padded_patch = np.ascontiguousarray(
                img[job["channel"]][top_0 - pad_top : bottom_0 + pad_bottom, left_0 - pad_left : right_0 + pad_right]
            )

            lbp_results = uniform_lbp_uint8_padded_absolute(
                image=padded_patch,
                P=job["npoints"],
                R=job["radius"],
                abs_r=top_0,
                abs_c=left_0,
                paddings_top_bottom_left_right=[pad_top, pad_bottom, pad_left, pad_right],
            )
            assert lbp_results.shape == (patchsize, patchsize)

            all_hist = _shm_array(stack, job["output_shm_name"], (job["total_nfeatures"],), _features_dtype)
            all_hist[offset : offset + nbins] = np.bincount(lbp_results.ravel(), minlength=nbins)
    except Exception:
        log.exception(f"{caller}: worker {jobname}({pid}): exception! Aborting execution.")
        raise

    log.info(f"{caller}: worker {pid}: finished job {jobname} in {time.perf_counter()-t0:.5g}s")
    return lbp_results if job["return_raw_features"] else 0


def __cuda_worker_fastlbp(df_row_args):
    """CUDA job: one (channel, radius, chunk) triple, executed in the main process."""
    if not _HAS_CUDA_EXT:
        raise ImportError(
            "fastlbp was built without CUDA support. Reinstall with a CUDA toolkit available, e.g. "
            "`FASTLBP_CUDA=1 CUDA_HOME=/usr/local/cuda pip install --no-binary fastlbp fastlbp`."
        )

    _, job = df_row_args
    caller = "run_cuda_fastlbp"
    jobname = job["label"]
    pid = os.getpid()
    log.info(f"{caller}: starting job {jobname}")
    t0 = time.perf_counter()

    try:
        with ExitStack() as stack:
            shape = job["img_shape_0"], job["img_shape_1"], job["img_shape_2"]
            nchannels, h, w = shape
            patchsize = job["patchsize"]
            nprows, npcols = h // patchsize, w // patchsize
            offset, nbins = job["output_offset"], job["npoints"] + 2
            g = _chunk_geometry(job, h, w)

            all_hist = _shm_array(
                stack, job["output_shm_name"], (nprows, npcols, job["total_nfeatures"]), _features_dtype
            )
            rows = slice(g["row_patches"], g["row_patches"] + g["dim0_patches"])
            cols = slice(g["col_patches"], g["col_patches"] + g["dim1_patches"])
            job_hist = all_hist[rows, cols, offset : offset + nbins]

            patch_mask_chunk = None
            if _patch_mask_name(job):
                patch_mask = _shm_array(stack, _patch_mask_name(job), (nprows, npcols), np.uint8)
                patch_mask_chunk = np.ascontiguousarray(patch_mask[rows, cols])

            def compute_codes():
                img = _shm_array(stack, job["img_shm_name"], shape, job["img_pixel_dtype"])
                chunk = np.ascontiguousarray(
                    get_padded_region(
                        img[job["channel"]],
                        g["row_px"],
                        g["col_px"],
                        g["dim0"],
                        g["dim1"],
                        g["top"],
                        g["bottom"],
                        g["left"],
                        g["right"],
                    )
                )
                padded_codes = np.zeros(chunk.shape, dtype=np.uint16)
                cuda_lbp(
                    chunk,
                    padded_codes,
                    job["npoints"],
                    job["radius"],
                    g["row_px"] - g["top"],
                    g["col_px"] - g["left"],
                )
                # drop the padding: it was only needed as the LBP neighbourhood of the border pixels.
                # The patch mask is applied to the histograms (and raw features) later, the codes are unmasked.
                return np.ascontiguousarray(
                    padded_codes[g["top"] : g["top"] + g["dim0"], g["left"] : g["left"] + g["dim1"]]
                )

            codes = _run_job_with_cache(job, caller, job_hist, patchsize, patch_mask_chunk, compute_codes)

            raw_name = job.get("raw_output_shm_name")
            if isinstance(raw_name, str) and raw_name:
                if codes is None:
                    log.warning(f"{caller}: job {jobname}: raw features are not available when using cached results")
                else:
                    if patch_mask_chunk is not None:
                        # same as the CPU patch-masked implementation: codes of excluded patches are 0
                        keep = np.zeros(codes.shape, dtype=bool)
                        nrows_px = patch_mask_chunk.shape[0] * patchsize
                        ncols_px = patch_mask_chunk.shape[1] * patchsize
                        keep[:nrows_px, :ncols_px] = np.repeat(
                            np.repeat(patch_mask_chunk != 0, patchsize, 0), patchsize, 1
                        )
                        codes = np.where(keep, codes, 0)
                    raw = _shm_array(stack, raw_name, (h, w, job["total_raw_nfeatures"]), _raw_features_dtype)
                    rows_px = slice(g["row_px"], g["row_px"] + g["dim0"])
                    cols_px = slice(g["col_px"], g["col_px"] + g["dim1"])
                    raw[rows_px, cols_px, job["raw_output_dimension"]] = codes
    except Exception:
        log.exception(f"{caller}: job {jobname}({pid}): exception! Aborting execution.")
        raise

    log.info(f"{caller}: finished job {jobname} in {time.perf_counter()-t0:.5g}s")
    return 0
