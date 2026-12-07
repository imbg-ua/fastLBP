import hashlib
import logging
import numbers
import os
import time
import warnings
from collections import namedtuple
from collections.abc import Iterable
from contextlib import contextmanager
from multiprocessing import Pool, shared_memory

import numpy as np
import pandas as pd
import psutil
from numpy.typing import ArrayLike, NDArray

from ._lbp import openmp_enabled
from .common import _features_dtype, _raw_features_dtype
from .sources import (
    in_process_source,
    init_worker_source,
    is_lazy_source,
    open_source,
    source_shape,
)
from .utils import (
    cleanup_shared_memory,
    int_verbosity_to_logger_level,
    patchify_image_mask,
)
from .workers import (
    __cuda_worker_fastlbp,
    __single_patch_fastlbp_worker,
    __worker_fastlbp,
)

log = logging.getLogger("fastlbp")

# Libraries should not configure the root logger (`logging.basicConfig`).
# Attach a handler to the fastlbp logger only, so that `verbosity` works out of the box.
if not log.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
    log.addHandler(_handler)
    log.propagate = False

DEFAULT_LEVEL = logging.WARNING

log.setLevel(DEFAULT_LEVEL)

FastlbpResult = namedtuple("FastlbpResult", "output_abspath, patch_mask")

# Default chunk size (in pixels) for lazy (e.g. Zarr) input when `chunksize` is None.
LAZY_CHUNK_PIXELS = 2048


#####
# MISC ROUTINES FOR INTERNAL USAGE


def __create_pipeline_hash(method_name, *pipeline_params):
    from . import __version__

    s = __version__ + ";" + method_name + ";" + (";".join([str(p) for p in pipeline_params]))
    return hashlib.sha1(s.encode("utf-8"), usedforsecurity=False).hexdigest()[:7]


def __sanitize_img_name(img_name):
    return img_name.replace(".", "_").replace("-", "_")


def __sanitize_outfile_name(outfile_name):
    if outfile_name.endswith(".npy"):
        return outfile_name
    return outfile_name + ".npy"


def is_cuda_available() -> bool:
    """
    Return True if fastlbp was built with CUDA support **and** a CUDA device is usable.

    See also `cuda_build_available()`.
    """
    try:
        from ._lbp_gpu import cuda_device_count

        return cuda_device_count() > 0
    except ImportError:
        return False


def cuda_build_available() -> bool:
    """Return True if the compiled CUDA extension is present (regardless of whether a GPU is present)."""
    try:
        from ._lbp_gpu import cuda_lbp  # noqa: F401

        return True
    except ImportError:
        return False


def __validate_inputs(
    img_data, radii_list, npoints_list, patchsize, img_mask=None, img_patch_mask=None, allow_lazy=False
):
    """
    Validate common pipeline arguments.

    Returns a (h, w, c) view of a numpy image, or (with `allow_lazy`) the opened lazy source
    (Zarr array or other sliceable array-like, 2d or 3d) unchanged.
    """
    lazy = allow_lazy and is_lazy_source(img_data)
    if lazy:
        img_data = open_source(img_data)
    elif not isinstance(img_data, np.ndarray):
        hint = " (Zarr arrays and other lazy inputs are supported by run_fastlbp)" if is_lazy_source(img_data) else ""
        raise TypeError(f"img_data must be a numpy array, got {type(img_data).__name__}{hint}")
    ndim = len(img_data.shape)
    if ndim not in (2, 3):
        raise ValueError(f"img_data must have shape (h, w) or (h, w, c), got {tuple(img_data.shape)}")
    if np.dtype(img_data.dtype) != np.uint8:
        raise TypeError(f"img_data must have dtype uint8, got {img_data.dtype}")
    if len(radii_list) == 0:
        raise ValueError("radii_list must not be empty")
    if len(radii_list) != len(npoints_list):
        raise ValueError(
            f"radii_list and npoints_list must have the same length, got {len(radii_list)} and {len(npoints_list)}"
        )
    if any(int(p) < 1 for p in npoints_list):
        raise ValueError("all npoints must be positive")
    if any(float(r) <= 0 for r in radii_list):
        raise ValueError("all radii must be positive")
    if int(patchsize) != patchsize or patchsize < 1:
        raise ValueError(f"patchsize must be a positive integer, got {patchsize}")

    if not lazy and img_data.ndim == 2:
        img_data = img_data[:, :, None]

    h, w = (int(n) for n in img_data.shape[:2])
    if h < patchsize or w < patchsize:
        raise ValueError(f"image of size {(h, w)} is smaller than a single patch of size {patchsize}")

    if img_mask is not None:
        if img_mask.shape != img_data.shape[:2]:
            raise ValueError(f"img_mask shape {img_mask.shape} does not match image shape {img_data.shape[:2]}")
        if img_mask.dtype != np.uint8:
            raise TypeError(f"img_mask must have dtype uint8, got {img_mask.dtype}")

    if img_patch_mask is not None:
        expected = (h // patchsize, w // patchsize)
        if img_patch_mask.shape != expected:
            raise ValueError(f"img_patch_mask shape {img_patch_mask.shape} does not match {expected}")

    return img_data


def __log_fastlbp_setup(caller: str, **setup_kwargs):
    log.info(f"{caller}: params:")
    if setup_kwargs.get("savefile"):
        log.info("fastLBP is running in disk mode")
    log.info(" ".join([f"{k}={v}" for k, v in setup_kwargs.items()]))


def __get_optimal_ncpus(ncpus: int = -1) -> int:
    if ncpus == 0 or ncpus < -1:
        raise ValueError(f"ncpus must be a positive integer or -1, got {ncpus}")
    max_ncpus = psutil.cpu_count(logical=False) or os.cpu_count() or 1

    if ncpus > max_ncpus:
        log.warning(
            f"ncpus ({ncpus}) greater than number of physical cpus ({max_ncpus})! Beware the performance issues."
        )

    if ncpus == -1:
        log.info(f"ncpus == -1 so using all available physical cpus. That is, {max_ncpus} processes")
        ncpus = max_ncpus

    return ncpus


def __get_optimal_ram(max_ram=None):
    if max_ram is not None:
        log.warning("max_ram parameter is currently ignored!")
    return max_ram


def __check_output_destination(savefile: str, caller: str, pipeline_hash: str, overwrite_output: bool):
    """
    Return (output_abspath, early_result). `early_result` is not None if the pipeline must not run.
    """
    outdir, outfile_name = os.path.dirname(savefile), __sanitize_outfile_name(os.path.basename(savefile))
    res_outdir = outdir if outdir else os.getcwd()
    output_abspath = os.path.abspath(os.path.join(res_outdir, outfile_name))

    if os.path.exists(output_abspath) and not overwrite_output:
        log.error(
            f"{caller}({pipeline_hash}): overwrite_output is False and output file {output_abspath} already exists. "
            "Aborting."
        )
        return output_abspath, FastlbpResult(output_abspath, None)

    try:
        os.makedirs(res_outdir, exist_ok=True)
    except OSError as e:
        log.error(f"{caller}({pipeline_hash}): error creating output dir {res_outdir}: {e}. Aborting.")
        return output_abspath, FastlbpResult(output_abspath, None)

    if not os.access(res_outdir, os.W_OK):
        log.error(f"{caller}({pipeline_hash}): output dir {res_outdir} is not writable. Aborting.")
        return output_abspath, FastlbpResult(output_abspath, None)

    return output_abspath, None


class __SharedArrays:
    """Creates numpy arrays in shared memory and unlinks all of them on exit (also on errors)."""

    def __init__(self):
        self.segments: list[shared_memory.SharedMemory] = []

    def create(self, shape, dtype, copy_from: np.ndarray | None = None):
        nbytes = max(int(np.prod(shape)) * np.dtype(dtype).itemsize, 1)
        shm = shared_memory.SharedMemory(create=True, size=nbytes)
        self.segments.append(shm)
        arr = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
        if copy_from is None:
            arr.fill(0)
        else:
            np.copyto(arr, copy_from, casting="no")
        return shm, arr

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        cleanup_shared_memory(log, self.segments)
        return False


@contextmanager
def __verbosity(verbosity: int):
    log.setLevel(int_verbosity_to_logger_level(verbosity))
    try:
        yield
    finally:
        log.setLevel(DEFAULT_LEVEL)


def __patch_mask_from_inputs(nprows, npcols, patchsize, mask_method, img_mask, img_patch_mask):
    """Convert the user-provided masks to a uint8 patch mask (or None)."""
    if img_mask is not None:
        log.info("using image mask: converting it to a patch mask")
        patch_mask = patchify_image_mask(img_mask, patchsize, edit_img_mask=False, method=mask_method)
    elif img_patch_mask is not None:
        log.info("using patch mask")
        patch_mask = np.asarray(img_patch_mask)
    else:
        return None
    assert patch_mask.shape == (nprows, npcols)
    return np.ascontiguousarray(patch_mask, dtype=np.uint8)


def __jobs_from_product(levels: dict, radii_list, npoints_list, nfeatures_per_channel: int) -> pd.DataFrame:
    """
    Create the jobs DataFrame indexed by the cartesian product of `levels` (an ordered dict name -> values).
    `levels` must start with 'channel' and 'radius'. Fills channel, radius, npoints and output_offset.
    """
    names = list(levels.keys())
    assert names[:2] == ["channel", "radius"]
    positions = pd.MultiIndex.from_product([range(len(v)) for v in levels.values()])
    level_values = {
        name: [values[i] for i in positions.get_level_values(k)] for k, (name, values) in enumerate(levels.items())
    }

    jobs = pd.DataFrame(index=pd.MultiIndex.from_arrays(list(level_values.values()), names=names))
    radius_pos = positions.get_level_values(1).to_numpy()
    radius_offsets = np.concatenate([[0], np.cumsum(np.asarray(npoints_list) + 2)[:-1]])

    jobs["channel"] = np.asarray(level_values["channel"])
    jobs["radius"] = np.asarray(radii_list)[radius_pos]
    jobs["radius_index"] = radius_pos
    jobs["npoints"] = np.asarray(npoints_list)[radius_pos]
    jobs["output_offset"] = jobs["channel"].to_numpy() * nfeatures_per_channel + radius_offsets[radius_pos]
    return jobs


def __fill_in_cache_paths(jobs, colname, label_colname, pipeline_name, cache_dir):
    if cache_dir is None:
        jobs[colname] = ""
    else:
        base = os.path.join(cache_dir, pipeline_name)
        jobs[colname] = [os.path.join(base, label) + ".npy" for label in jobs[label_colname]]


def __fill_in_image_shm(jobs, input_img_shm, input_img_np):
    jobs["img_shm_name"] = input_img_shm.name
    jobs["img_pixel_dtype"] = input_img_np.dtype  # note: always uint8
    jobs["img_shape_0"] = input_img_np.shape[0]  # nchannels
    jobs["img_shape_1"] = input_img_np.shape[1]  # h
    jobs["img_shape_2"] = input_img_np.shape[2]  # w


def __fill_in_lazy_image(jobs, nchannels, h, w):
    jobs["img_shm_name"] = ""  # empty: read from the lazy source
    jobs["img_pixel_dtype"] = np.dtype(np.uint8)
    jobs["img_shape_0"] = nchannels
    jobs["img_shape_1"] = h
    jobs["img_shape_2"] = w


def __finalize_jobs(jobs: pd.DataFrame, jobs_csv_savefile: str | None, caller: str, t: float) -> pd.DataFrame:
    # Sort jobs starting from the longest ones, i.e. from larger radii to smaller ones.
    # `level=1` values are radii
    jobs = jobs.sort_index(level=1, ascending=False, sort_remaining=False)

    if jobs_csv_savefile is not None:
        jobs_csv_savedir = os.path.dirname(jobs_csv_savefile)
        if jobs_csv_savedir:
            os.makedirs(jobs_csv_savedir, exist_ok=True)
        jobs.to_csv(jobs_csv_savefile)

    log.info(f"{caller}: creating a list of jobs took {time.perf_counter()-t:.5g}s")
    log.info(f"{caller}: jobs:\n{jobs.head()}")
    log.info(f"Jobs DataFrame shape: {jobs.shape}")
    assert jobs.isna().sum().sum() == 0
    return jobs


def __split_cpus(ncpus: int, njobs: int) -> tuple[int, int]:
    """
    Split `ncpus` into (number of worker processes, OpenMP threads per job).

    Processes parallelise over jobs; leftover CPUs are used as threads inside each job
    (only if the extension was built with OpenMP).
    """
    nprocs = max(1, min(ncpus, njobs))
    nthreads = max(1, ncpus // nprocs) if openmp_enabled() else 1
    return nprocs, nthreads


def __init_worker(level: int, source=None):
    log.setLevel(level)
    init_worker_source(source)


def __run_jobs(worker, jobs: pd.DataFrame, nprocs: int, in_process: bool = False, source=None):
    """Run `worker` over the jobs. `source` is the lazy image (or None), made available to every worker."""
    if in_process:
        # no need to spawn processes; also gives readable tracebacks
        with in_process_source(source):
            return [worker(row) for row in jobs.iterrows()]
    # NOTE: the parent process never runs multithreaded (OpenMP) kernels itself,
    # so forked workers do not inherit an initialised OpenMP runtime.
    with Pool(nprocs, initializer=__init_worker, initargs=(log.level, source)) as pool:
        return pool.map(func=worker, iterable=jobs.iterrows(), chunksize=1)


def __chunk_grid(h: int, w: int, nprows: int, npcols: int, patchsize: int, chunksize: int | None):
    """
    Return row/col chunk indices, their sizes in pixels and the effective chunksize (in patches).

    If `chunksize` is None or covers all patches, the whole image (including trailing pixels that do not form
    a full patch) is a single chunk.
    """
    if chunksize is not None and (int(chunksize) != chunksize or chunksize < 1):
        raise ValueError(f"chunksize must be a positive integer or None, got {chunksize}")
    if chunksize is None or chunksize >= max(nprows, npcols):
        return [0], [0], [h], [w], max(nprows, npcols)
    chunksize = int(chunksize)

    def axis(npatches):
        n_full = npatches // chunksize
        indices = list(range(n_full))
        dims = [patchsize * chunksize] * n_full
        remaining = (npatches % chunksize) * patchsize
        if remaining > 0:
            indices.append(n_full)
            dims.append(remaining)
        return indices, dims

    row_idx, row_dims = axis(nprows)
    col_idx, col_dims = axis(npcols)
    return row_idx, col_idx, row_dims, col_dims, chunksize


def __fill_in_chunk_columns(jobs, row_chunk_indices, col_chunk_indices, row_chunk_dims, col_chunk_dims):
    r = jobs.index.get_level_values("chunk_origin_0").to_numpy()
    c = jobs.index.get_level_values("chunk_origin_1").to_numpy()
    row_dims = dict(zip(row_chunk_indices, row_chunk_dims))
    col_dims = dict(zip(col_chunk_indices, col_chunk_dims))
    jobs["chunk_origin_0"] = r.astype("uint32")
    jobs["chunk_origin_1"] = c.astype("uint32")
    jobs["chunk_dim_0"] = np.array([row_dims[x] for x in r], dtype="uint32")
    jobs["chunk_dim_1"] = np.array([col_dims[x] for x in c], dtype="uint32")


def __chunk_label(prefix: str, row) -> str:
    return (
        f"{prefix}_chunk_origin{row['chunk_origin_0']}-{row['chunk_origin_1']}"
        f"_chunk_dim{row['chunk_dim_0']}-{row['chunk_dim_1']}_c{row.name[0]}_r{row.name[1]}_p{row['npoints']}"
    )


#####
# PUBLIC UTILS


def get_radii(n: int = 15) -> list[float]:
    """
    Get a standard sequence of radii.

    The formula is `round(1.499*1.327**(float(x)))`.
    It was coined by Ben in his initial lbp pipeline.
    """
    return get_radii_exp(n)


def get_radii_exp(n: int = 15, a: float = 1.499, b: float = 1.327) -> list[float]:
    """
    Get an exponential radii progression: `round(a * b**x)` for x in range(n).

    The default is `round(1.499*1.327**(float(x)))`, coined by Ben in his initial lbp pipeline.
    """
    return [round(a * b ** (float(x))) for x in range(0, n)]


def get_radii_linear(n: int = 15, a: float = 1, b: float = 1) -> list[float]:
    """Get a linear radii progression: `round(a + b*x)` for x in range(n)."""
    return [round(a + b * float(x)) for x in range(0, n)]


def get_radii_power(n: int = 15, a: float = 1, b: float = 1, c: float = 2) -> list[float]:
    """Get a power radii progression: `round(a + b * x**c)` for x in range(n)."""
    return [round(a + b * float(x) ** c) for x in range(0, n)]


def get_p_for_r(r: float | int | Iterable[float | int]) -> NDArray:
    """
    Get a standard value of npoints for a single radius or a list of npoints for a list of radii.

    The formula is `np.ceil(2*np.pi*r).astype('int')`.
    Always returns a 1d array (of length 1 for a scalar input).
    """
    if isinstance(r, (str, bytes)):
        raise TypeError(f"radius must be a number or an iterable of numbers, got {r!r}")
    if isinstance(r, numbers.Real) or (isinstance(r, np.ndarray) and r.ndim == 0):
        r = np.array([r])
    elif isinstance(r, Iterable):
        r = np.asarray(r)
    else:
        raise TypeError(f"radius must be a number or an iterable of numbers, got {type(r).__name__}")
    return np.ceil(2 * np.pi * r).astype("int")


#####
# PIPELINE METHODS


def run_fastlbp(
    img_data: ArrayLike,
    radii_list: ArrayLike,
    npoints_list: ArrayLike,
    patchsize: int,
    ncpus: int,
    img_mask=None,
    img_patch_mask=None,
    mask_method="any",
    max_ram=None,
    img_name="img",
    savefile: str = "",
    overwrite_output: bool = False,
    jobs_csv_savefile: str | None = None,
    histograms_cache_dir: str | None = None,
    lbp_codes_cache_dir: str | None = None,
    verbosity: int = 1,
    chunksize: int | None = None,
) -> FastlbpResult | np.ndarray:
    """
    Run multiradii multichannel FastLBP feature extraction.

    - Input is a single image of shape (h,w) or (h,w,c), an integer patchsize,
    a list of N radii and a list of N npoints.
    - Output is an np.array of shape (h//patchsize, w//patchsize, nfeatures);
    a concatenation of N lbp outputs, one for each single lbp run, where first two axes correspond
    to the patch index (i.e. number of row and column)

    An Nth lbp run consists of computing lbp codes (with parameters R_N and P_N) for each image pixel;
    and then computing a histogram of lbp codes for each (patchsize, patchsize) patch of the image.

    The work is split into (channel, radius, chunk) jobs, where a chunk is a square of
    (chunksize x chunksize) patches. By default the whole image is a single chunk.
    Jobs run in parallel processes, starting with the heaviest ones (largest radii); CPUs left over when there
    are fewer jobs than `ncpus` are used as threads inside each job (if fastlbp was built with OpenMP).

    ## Parameters:

    `img_data`: np.array of shape (h,w) or (h,w,nchannels) and dtype=np.uint8;
    or a lazy image of the same shape and dtype: a Zarr array, a path/URL of a Zarr array
    (e.g. "slide.zarr" or "s3://bucket/slide.zarr", needs `pip install 'fastlbp[zarr]'`),
    or any picklable array-like that supports numpy slicing.
    A lazy image is never loaded as a whole: each job reads only its chunk plus a halo of
    `ceil(radius) + 1` pixels (see `chunksize`). The result is identical to the in-memory one.

    `radii_list`: list or array of floats [R_i]

    `npoints_list`: list or array of ints [P_i]

    `patchsize`: int. A size of a square patch in pixels. This basically determines the resolution of lbp.
    The patch size should be larger than a typical size of texture elements, but small enough to capture
    transitions between different textures.

    `ncpus`: int. The number of CPUs to use. It is not recommended to set `ncpus` greater than the number of
    physical processors in your system. Use value `-1` to use all available physical CPUs (determined using `psutil`).

    `img_mask`: optional, np.array of size (h,w) and dtype=np.uint8. If `img_mask` is provided,
    the function will downscale it to a patch mask using specified `mask_method`
    and then compute for included patches only.

    `img_patch_mask`: optional, np.array of size (h//patchsize, w//patchsize). Used if `img_mask` is None.

    `mask_method`: optional, default is 'any'. Use 'any' to include a patch if at least one its pixel is nonzero in
    `img_mask`. Use 'all' to include a patch only if all its pixels are nonzero in `img_mask`.
    See `utils.patchify_image_mask()` for details.

    `max_ram`: ignored, not implemented.

    `img_name`: default "img". Human-friendly name to use in cache and to show in logs

    `savefile`: default "" (in-memory mode). If set, the features are saved to this .npy file
    and `FastlbpResult(output_abspath, patch_mask)` is returned.

    `overwrite_output`: default False. Abort fastlbp if False and `savefile` already exists.

    `jobs_csv_savefile`: optional path to dump the list of jobs as csv (for debugging).

    `histograms_cache_dir`: optional directory to cache per-job patch histograms. If the computation
    is interrupted, cache allows to continue from the latest successful job. Another use case is when you need
    more radii and want to compute only the new ones.
    Cache id is img_data.shape, img_name, patchsize, chunksize and mask settings (not the image contents!).

    `lbp_codes_cache_dir`: optional directory to cache per-pixel LBP codes. With a single chunk and no mask,
    the codes do not depend on `patchsize`, so they are reused when you change the patch size.

    `verbosity`: 1 (warnings only, default) .. 4 (debug).

    `chunksize`: int or None (default). Chunk size in patches. None means the whole image is a single chunk
    for numpy input, and chunks of about `LAZY_CHUNK_PIXELS` (2048) pixels for lazy input.
    Smaller chunks give more, smaller jobs: better load balancing and lower memory per job for large images.
    The result does not depend on `chunksize`.

    ## Returns:

    If `savefile` is empty: np.array of shape (h//patchsize, w//patchsize, nfeatures) and dtype=np.uint32.

    Otherwise `FastlbpResult(output_abspath, patch_mask)`:

    `output_abspath`: str, an absolute path to the .npy file containing the features.

    `patch_mask`: np.array of shape (h//patchsize, w//patchsize) and dtype=np.uint8 or None.
    Contains 1 for computed patches and 0 for excluded.
    """
    caller = "run_fastlbp"
    with __verbosity(verbosity):
        img_data = __validate_inputs(
            img_data, radii_list, npoints_list, patchsize, img_mask, img_patch_mask, allow_lazy=True
        )
        lazy = not isinstance(img_data, np.ndarray)
        t = time.perf_counter()
        log.info(f"{caller}: initial setup...")

        img_name = __sanitize_img_name(img_name)
        h, w, nchannels = source_shape(img_data)
        nprows, npcols = h // patchsize, w // patchsize
        if lazy and chunksize is None:
            chunksize = max(1, LAZY_CHUNK_PIXELS // patchsize)
            log.info(f"{caller}: lazy input, using chunksize={chunksize} patches")
        row_idx, col_idx, row_dims, col_dims, chunksize = __chunk_grid(h, w, nprows, npcols, patchsize, chunksize)
        single_chunk = len(row_idx) == 1 and len(col_idx) == 1

        mask_tag = "mask" if img_mask is not None else "no_mask"
        mask_method_tag = mask_method if img_mask is not None else ""
        using_mask = img_mask is not None or img_patch_mask is not None
        pipeline_hash = __create_pipeline_hash(
            "fastlbp-chunked", [str((h, w, nchannels)), patchsize, chunksize, mask_tag, mask_method_tag]
        )
        pipeline_name = f"{img_name}-fastlbp-chunked-{pipeline_hash}"
        # LBP codes of a single unmasked chunk (= the whole image) do not depend on the patch size,
        # so they are cached under a patch-size independent name and reused across patch sizes.
        # Otherwise the codes depend on the patch size (chunk geometry, patch mask) and are cached per pipeline.
        shareable_codes = single_chunk and not using_mask
        if shareable_codes:
            codes_hash = __create_pipeline_hash("fastlbp-lbp-codes", [str((h, w, nchannels))])
            codes_pipeline_name = f"{img_name}-fastlbp-lbp-codes-{codes_hash}"
        else:
            codes_pipeline_name = pipeline_name
        caller = f"{caller}({pipeline_hash})"

        __log_fastlbp_setup(
            caller,
            img_data_shape=img_data.shape,
            radii_list=radii_list,
            npoints_list=npoints_list,
            patchsize=patchsize,
            chunksize=chunksize,
            ncpus=ncpus,
            max_ram=max_ram,
            img_name=img_name,
            histograms_cache_dir=histograms_cache_dir,
            lbp_codes_cache_dir=lbp_codes_cache_dir,
            savefile=savefile,
        )

        ncpus = __get_optimal_ncpus(ncpus)
        __get_optimal_ram(max_ram)

        output_abspath = None
        if savefile:
            output_abspath, early = __check_output_destination(savefile, caller, pipeline_hash, overwrite_output)
            if early is not None:
                return early

        log.info(f"{caller}: initial setup took {time.perf_counter()-t:.5g}s. Creating a list of jobs...")
        t = time.perf_counter()

        nfeatures_per_channel = int(np.sum(np.asarray(npoints_list) + 2))
        total_nfeatures = nfeatures_per_channel * nchannels

        jobs = __jobs_from_product(
            {
                "channel": range(nchannels),
                "radius": list(radii_list),
                "chunk_origin_0": row_idx,
                "chunk_origin_1": col_idx,
            },
            radii_list,
            npoints_list,
            nfeatures_per_channel,
        )
        __fill_in_chunk_columns(jobs, row_idx, col_idx, row_dims, col_dims)
        jobs["img_name"] = img_name
        jobs["label"] = jobs.apply(lambda row: __chunk_label(img_name, row), axis="columns")
        if shareable_codes:
            jobs["pixel_cache_label"] = [
                f"{img_name}_lbp_codes_c{idx[0]}_r{idx[1]}_p{p}" for idx, p in zip(jobs.index, jobs["npoints"])
            ]
        else:
            jobs["pixel_cache_label"] = jobs.apply(
                lambda row: __chunk_label(img_name + "_lbp_codes", row), axis="columns"
            )
        jobs["patchsize"] = patchsize
        jobs["chunksize"] = chunksize
        jobs["total_nfeatures"] = total_nfeatures
        __fill_in_cache_paths(jobs, "tmp_fpath", "label", pipeline_name, histograms_cache_dir)
        __fill_in_cache_paths(jobs, "tmp_fpath_pixel", "pixel_cache_label", codes_pipeline_name, lbp_codes_cache_dir)

        nprocs, nthreads = __split_cpus(ncpus, len(jobs))
        jobs["num_threads"] = nthreads
        log.info(f"{caller}: {len(jobs)} jobs, {nprocs} processes x {nthreads} threads")

        patch_mask = __patch_mask_from_inputs(nprows, npcols, patchsize, mask_method, img_mask, img_patch_mask)

        with __SharedArrays() as shm:
            if lazy:
                # workers read their chunks (with halo) from the source itself
                __fill_in_lazy_image(jobs, nchannels, h, w)
            else:
                # Channels go first, then h and w, so that each channel is a contiguous 2d array.
                input_img_shm, input_img_np = shm.create(
                    (nchannels, h, w), np.uint8, copy_from=np.moveaxis(img_data, 2, 0)
                )
                __fill_in_image_shm(jobs, input_img_shm, input_img_np)
                del input_img_np
            patch_mask_shm = None
            if patch_mask is not None:
                patch_mask_shm, _ = shm.create(patch_mask.shape, np.uint8, copy_from=patch_mask)
            features_shm, features = shm.create((nprows, npcols, total_nfeatures), _features_dtype)

            jobs["patch_mask_shm_name"] = patch_mask_shm.name if patch_mask_shm is not None else ""
            jobs["output_shm_name"] = features_shm.name
            jobs = __finalize_jobs(jobs, jobs_csv_savefile, caller, t)

            log.info(f"{caller}: start computation")
            t0 = time.perf_counter()
            __run_jobs(
                __worker_fastlbp,
                jobs,
                nprocs,
                in_process=(nprocs == 1 and nthreads == 1),
                source=img_data if lazy else None,
            )
            log.info(f"{caller}: computation finished in {time.perf_counter() - t0:.5g}s. Start saving")

            if savefile:
                np.save(output_abspath, features)
                result = FastlbpResult(output_abspath, patch_mask)
            else:
                result = features.copy()
            del features

        log.info(f"{caller}: shared memory unlinked. Goodbye")
        return result


def run_chunked_fastlbp(
    img_data: ArrayLike,
    radii_list: ArrayLike,
    npoints_list: ArrayLike,
    patchsize: int,
    ncpus: int,
    chunksize: int | None = 20,
    img_mask=None,
    img_patch_mask=None,
    mask_method="any",
    max_ram=None,
    img_name="img_chunked",
    savefile: str = "",
    overwrite_output: bool = False,
    jobs_csv_savefile: str | None = None,
    histograms_cache_dir: str | None = None,
    lbp_codes_cache_dir: str | None = None,
    verbosity: int = 1,
) -> FastlbpResult | np.ndarray:
    """
    Deprecated: use `run_fastlbp(..., chunksize=...)`, which is the same pipeline.

    Kept for backward compatibility (with the old defaults `chunksize=20`, `img_name="img_chunked"`).
    """
    warnings.warn(
        "run_chunked_fastlbp() is deprecated, use run_fastlbp(..., chunksize=...) instead",
        DeprecationWarning,
        stacklevel=2,
    )
    return run_fastlbp(
        img_data,
        radii_list,
        npoints_list,
        patchsize,
        ncpus,
        img_mask=img_mask,
        img_patch_mask=img_patch_mask,
        mask_method=mask_method,
        max_ram=max_ram,
        img_name=img_name,
        savefile=savefile,
        overwrite_output=overwrite_output,
        jobs_csv_savefile=jobs_csv_savefile,
        histograms_cache_dir=histograms_cache_dir,
        lbp_codes_cache_dir=lbp_codes_cache_dir,
        verbosity=verbosity,
        chunksize=chunksize,
    )


def run_patch_fastlbp(
    img_data: ArrayLike,
    patch_coordinates_list: list[tuple[int, int]],
    radii_list: ArrayLike,
    npoints_list: ArrayLike,
    patchsize: int,
    ncpus: int = 1,
    img_name: str = "img_patch_lbp",
    jobs_csv_savefile: str | None = None,
    return_raw_features: bool = False,
    verbosity: int = 1,
):
    """
    Compute multiradii LBP features for individual patches given by their center coordinates.

    A patch centered at (r, c) spans rows `r - (patchsize-1)//2 ... r + patchsize//2` (same for columns),
    so the patch with top-left corner (r0, c0) has the center `(r0 + (patchsize-1)//2, c0 + (patchsize-1)//2)`.

    ## Returns
    `(features, raw_lbp_codes)` where `features` is a list of 1d arrays (one per patch, in input order)
    and `raw_lbp_codes` is None, or a list with the per-job LBP codes if `return_raw_features` is True.
    """
    caller = "run_patch_fastlbp"
    with __verbosity(verbosity):
        img_data = __validate_inputs(img_data, radii_list, npoints_list, patchsize)
        patch_coordinates_list = [(int(a), int(b)) for a, b in patch_coordinates_list]
        t = time.perf_counter()
        ncpus = __get_optimal_ncpus(ncpus)
        log.info(f"{caller}: creating a list of jobs...")

        h, w, nchannels = img_data.shape
        nfeatures_per_channel = int(np.sum(np.asarray(npoints_list) + 2))
        total_nfeatures = nfeatures_per_channel * nchannels

        jobs = __jobs_from_product(
            {"channel": range(nchannels), "radius": list(radii_list), "patch_center_coords": patch_coordinates_list},
            radii_list,
            npoints_list,
            nfeatures_per_channel,
        )
        centers = jobs.index.get_level_values("patch_center_coords")
        jobs["patch_center_coords"] = list(centers)
        jobs["img_name"] = img_name
        jobs["return_raw_features"] = return_raw_features
        jobs["label"] = [
            f"{img_name}_patch_center_coords{cc[0]}_{cc[1]}_c{c}_r{r}_p{p}"
            for (c, r, cc), p in zip(jobs.index, jobs["npoints"])
        ]
        jobs["patchsize"] = patchsize
        jobs["total_nfeatures"] = total_nfeatures

        with __SharedArrays() as shm:
            input_img_shm, input_img_np = shm.create((nchannels, h, w), np.uint8, copy_from=np.moveaxis(img_data, 2, 0))
            __fill_in_image_shm(jobs, input_img_shm, input_img_np)

            per_patch = {}
            for coords in dict.fromkeys(patch_coordinates_list):
                per_patch[coords] = shm.create((total_nfeatures,), _features_dtype)
            jobs["output_shm_name"] = [per_patch[cc][0].name for cc in centers]

            jobs = __finalize_jobs(jobs, jobs_csv_savefile, caller, t)

            log.info(f"{caller}: start computation")
            t0 = time.perf_counter()
            nprocs = max(1, min(ncpus, len(jobs)))
            raw_lbp_codes = __run_jobs(__single_patch_fastlbp_worker, jobs, nprocs, in_process=(nprocs == 1))
            log.info(f"{caller}: computation finished in {time.perf_counter() - t0:.5g}s.")

            result = [per_patch[cc][1].copy() for cc in patch_coordinates_list]
            per_patch.clear()
            del input_img_np

        return result, (raw_lbp_codes if return_raw_features else None)


def run_cuda_fastlbp(
    img_data: ArrayLike,
    radii_list: ArrayLike,
    npoints_list: ArrayLike,
    patchsize: int,
    chunksize: int | None = None,
    img_mask=None,
    img_patch_mask=None,
    mask_method="any",
    max_ram=None,
    img_name="img_chunked",
    savefile: str = "",
    overwrite_output: bool = False,
    jobs_csv_savefile: str | None = None,
    histograms_cache_dir: str | None = None,
    lbp_codes_cache_dir: str | None = None,
    return_raw_features: bool = False,
    verbosity: int = 1,
):
    """
    GPU (CUDA) version of `run_chunked_fastlbp`. Jobs are executed sequentially on the GPU.

    Requires fastlbp to be built with CUDA support; see `fastlbp.is_cuda_available()`.

    `chunksize`: default None, i.e. the whole image is a single chunk. Use it to limit GPU memory usage.

    `return_raw_features`: if True, also return per-pixel LBP codes of shape (h, w, nchannels*len(radii_list)).

    ## Returns
    `(features_or_FastlbpResult, raw_lbp_codes_or_None)`. See `run_fastlbp` for details.
    """
    if not cuda_build_available():
        raise ImportError(
            "fastlbp was built without CUDA support. Reinstall it with a CUDA toolkit available, e.g. "
            "`FASTLBP_CUDA=1 CUDA_HOME=/usr/local/cuda pip install --no-binary fastlbp --force-reinstall fastlbp`."
        )

    caller = "run_cuda_fastlbp"
    with __verbosity(verbosity):
        img_data = __validate_inputs(img_data, radii_list, npoints_list, patchsize, img_mask, img_patch_mask)
        t = time.perf_counter()
        log.info(f"{caller}: initial setup...")

        img_name = __sanitize_img_name(img_name)

        mask_tag = "mask" if img_mask is not None else "no_mask"
        mask_method_tag = mask_method if img_mask is not None else ""
        pipeline_hash = __create_pipeline_hash(
            "fastlbp-cuda", [str(img_data.shape), patchsize, chunksize, mask_tag, mask_method_tag]
        )
        pipeline_hash_lbp_codes = __create_pipeline_hash(
            "fastlbp-cuda", [str(img_data.shape), chunksize, mask_tag, mask_method_tag]
        )
        pipeline_name = f"{img_name}-fastlbp-cuda-{pipeline_hash}"
        pipeline_name_lbp_codes = f"{img_name}-fastlbp-cuda-{pipeline_hash_lbp_codes}"
        caller = f"{caller}({pipeline_hash})"

        __log_fastlbp_setup(
            caller,
            img_data_shape=img_data.shape,
            radii_list=radii_list,
            npoints_list=npoints_list,
            patchsize=patchsize,
            chunksize=chunksize,
            max_ram=max_ram,
            img_name=img_name,
            histograms_cache_dir=histograms_cache_dir,
            lbp_codes_cache_dir=lbp_codes_cache_dir,
            savefile=savefile,
        )
        __get_optimal_ram(max_ram)

        output_abspath = None
        if savefile:
            output_abspath, early = __check_output_destination(savefile, caller, pipeline_hash, overwrite_output)
            if early is not None:
                return early, None

        t = time.perf_counter()
        h, w, nchannels = img_data.shape
        nprows, npcols = h // patchsize, w // patchsize
        nfeatures_per_channel = int(np.sum(np.asarray(npoints_list) + 2))
        total_nfeatures = nfeatures_per_channel * nchannels
        total_raw_nfeatures = len(npoints_list) * nchannels

        row_idx, col_idx, row_dims, col_dims, chunksize = __chunk_grid(h, w, nprows, npcols, patchsize, chunksize)

        jobs = __jobs_from_product(
            {
                "channel": range(nchannels),
                "radius": list(radii_list),
                "chunk_origin_0": row_idx,
                "chunk_origin_1": col_idx,
            },
            radii_list,
            npoints_list,
            nfeatures_per_channel,
        )
        __fill_in_chunk_columns(jobs, row_idx, col_idx, row_dims, col_dims)
        # one raw feature layer per (channel, radius)
        jobs["raw_output_dimension"] = jobs["channel"] * len(radii_list) + jobs["radius_index"]
        jobs["img_name"] = img_name
        jobs["label"] = jobs.apply(lambda row: __chunk_label(img_name, row), axis="columns")
        jobs["pixel_cache_label"] = jobs.apply(lambda row: __chunk_label(img_name + "_lbp_codes", row), axis="columns")
        jobs["patchsize"] = patchsize
        jobs["chunksize"] = chunksize
        jobs["total_nfeatures"] = total_nfeatures
        jobs["total_raw_nfeatures"] = total_raw_nfeatures
        __fill_in_cache_paths(jobs, "tmp_fpath", "label", pipeline_name, histograms_cache_dir)
        __fill_in_cache_paths(
            jobs, "tmp_fpath_pixel", "pixel_cache_label", pipeline_name_lbp_codes, lbp_codes_cache_dir
        )

        patch_mask = __patch_mask_from_inputs(nprows, npcols, patchsize, mask_method, img_mask, img_patch_mask)

        with __SharedArrays() as shm:
            input_img_shm, input_img_np = shm.create((nchannels, h, w), np.uint8, copy_from=np.moveaxis(img_data, 2, 0))
            patch_mask_shm = None
            if patch_mask is not None:
                patch_mask_shm, _ = shm.create(patch_mask.shape, np.uint8, copy_from=patch_mask)
            features_shm, features = shm.create((nprows, npcols, total_nfeatures), _features_dtype)
            raw_shm, raw_features = None, None
            if return_raw_features:
                raw_shm, raw_features = shm.create((h, w, total_raw_nfeatures), _raw_features_dtype)

            __fill_in_image_shm(jobs, input_img_shm, input_img_np)
            jobs["patch_mask_shm_name"] = patch_mask_shm.name if patch_mask_shm is not None else ""
            jobs["output_shm_name"] = features_shm.name
            jobs["raw_output_shm_name"] = raw_shm.name if raw_shm is not None else ""
            jobs = __finalize_jobs(jobs, jobs_csv_savefile, caller, t)

            log.info(f"{caller}: start computation")
            t0 = time.perf_counter()
            __run_jobs(__cuda_worker_fastlbp, jobs, nprocs=1, in_process=True)
            log.info(f"{caller}: computation finished in {time.perf_counter() - t0:.5g}s. Start saving")

            raw_result = raw_features.copy() if raw_features is not None else None
            if savefile:
                np.save(output_abspath, features)
                result = FastlbpResult(output_abspath, patch_mask)
            else:
                result = features.copy()
            del features, raw_features, input_img_np

        log.info(f"{caller}: shared memory unlinked. Goodbye")
        return result, raw_result
