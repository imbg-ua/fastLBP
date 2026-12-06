cimport numpy as cnp
from libc.stdint cimport uint8_t, uint16_t

import numpy as np

cnp.import_array()


cdef extern from "cuda/main.h":
    int fastlbp_cuda_uniform_lbp(const uint8_t* img, uint16_t* out, int width, int height,
                                 const double* rp, const double* cp, int npoints,
                                 long row_origin, long col_origin) nogil
    int fastlbp_cuda_device_count() nogil
    const char* fastlbp_cuda_error_string(int code) nogil


def cuda_device_count():
    """Return the number of CUDA devices visible to the runtime (0 if no driver/GPU)."""
    return fastlbp_cuda_device_count()


def cuda_lbp(cnp.uint8_t[:, ::1] image, cnp.uint16_t[:, ::1] out, int P, double R,
             long row_origin=0, long col_origin=0):
    """Compute uniform LBP codes of `image` into `out` on the GPU.

    Produces the same codes as `fastlbp.lbp.uniform_lbp_uint8`.
    `row_origin`/`col_origin` are absolute coordinates of image[0, 0] in the full image
    (used to reproduce the CPU chunked computation exactly).

    Raises RuntimeError if a CUDA error occurs.
    """
    if image.shape[0] != out.shape[0] or image.shape[1] != out.shape[1]:
        raise ValueError("image and out must have the same shape")
    if P <= 0:
        raise ValueError("P must be positive")
    if image.shape[0] == 0 or image.shape[1] == 0:
        return

    # sampling offsets, computed exactly as in the CPU implementation
    angles = 2 * np.pi * np.arange(P, dtype=np.float64) / P
    cdef double[::1] rp = np.ascontiguousarray(np.round(-R * np.sin(angles), 5))
    cdef double[::1] cp = np.ascontiguousarray(np.round(R * np.cos(angles), 5))

    cdef int width = image.shape[1]
    cdef int height = image.shape[0]
    cdef int status
    with nogil:
        status = fastlbp_cuda_uniform_lbp(&image[0, 0], &out[0, 0], width, height,
                                          &rp[0], &cp[0], P, row_origin, col_origin)
    if status != 0:
        raise RuntimeError(f"fastlbp CUDA error {status}: {fastlbp_cuda_error_string(status).decode()}")
