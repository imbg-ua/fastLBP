#cython: cdivision=True
#cython: boundscheck=False
#cython: nonecheck=False
#cython: wraparound=False
import numpy as np

cimport numpy as cnp

# from .._shared.interpolation cimport bilinear_interpolation, round
# from .._shared.transform cimport integrate

cdef extern from "numpy/npy_math.h":
    cnp.float64_t NAN "NPY_NAN"

# from .._shared.fused_numerics cimport np_anyint as any_int

cnp.import_array()

#
# From skimage\_shared\fused_numerics.pxd
#

ctypedef fused np_ints:
    cnp.int8_t
    cnp.int16_t
    cnp.int32_t
    cnp.int64_t

ctypedef fused np_uints:
    cnp.uint8_t
    cnp.uint16_t
    cnp.uint32_t
    cnp.uint64_t

ctypedef fused np_anyint:
    np_uints
    np_ints

ctypedef fused np_floats:
    cnp.float32_t
    cnp.float64_t

ctypedef fused np_complexes:
    cnp.complex64_t
    cnp.complex128_t

ctypedef fused np_real_numeric:
    np_anyint
    np_floats

ctypedef fused np_numeric:
    np_real_numeric
    np_complexes



#
# From skimage\_shared\interpolation.pxd
#

from cython.parallel cimport prange, threadid
from libc.math cimport ceil, fabs, floor

# Redefine np_real_numeric to force cross type compilation
# this allows the output type to be different than the input dtype
# https://cython.readthedocs.io/en/latest/src/userguide/fusedtypes.html#fused-types-and-arrays
ctypedef fused np_real_numeric_out:
    np_real_numeric

cdef inline Py_ssize_t coord_map(Py_ssize_t dim, long coord, char mode) noexcept nogil:
    """Wrap a coordinate, according to a given mode.

    Parameters
    ----------
    dim : int
        Maximum coordinate.
    coord : int
        Coord provided by user.  May be < 0 or > dim.
    mode : {'W', 'S', 'R', 'E'}
        Whether to wrap, symmetric reflect, reflect or use the nearest
        coordinate if `coord` falls outside [0, dim).
    """
    cdef Py_ssize_t cmax = dim - 1
    if mode == b'S': # symmetric
        if coord < 0:
            coord = -coord - 1
        if coord > cmax:
            if <Py_ssize_t>(coord / dim) % 2 != 0:
                return <Py_ssize_t>(cmax - (coord % dim))
            else:
                return <Py_ssize_t>(coord % dim)
    elif mode == b'W': # wrap
        if coord < 0:
            return <Py_ssize_t>(cmax - ((-coord - 1) % dim))
        elif coord > cmax:
            return <Py_ssize_t>(coord % dim)
    elif mode == b'E': # edge
        if coord < 0:
            return 0
        elif coord > cmax:
            return cmax
    elif mode == b'R': # reflect (mirror)
        if dim == 1:
            return 0
        elif coord < 0:
            # How many times times does the coordinate wrap?
            if <Py_ssize_t>(-coord / cmax) % 2 != 0:
                return cmax - <Py_ssize_t>(-coord % cmax)
            else:
                return <Py_ssize_t>(-coord % cmax)
        elif coord > cmax:
            if <Py_ssize_t>(coord / cmax) % 2 != 0:
                return <Py_ssize_t>(cmax - (coord % cmax))
            else:
                return <Py_ssize_t>(coord % cmax)
    return coord


cdef inline np_real_numeric get_pixel2d(np_real_numeric* image,
                                        Py_ssize_t rows, Py_ssize_t cols,
                                        long r, long c, char mode,
                                        np_real_numeric cval) noexcept nogil:
    """Get a pixel from the image, taking wrapping mode into consideration.

    Parameters
    ----------
    image : numeric array
        Input image.
    rows, cols : int
        Shape of image.
    r, c : int
        Position at which to get the pixel.
    mode : {'C', 'W', 'S', 'E', 'R'}
        Wrapping mode. Constant, Wrap, Symmetric, Edge or Reflect.
    cval : numeric
        Constant value to use for constant mode.

    Returns
    -------
    value : numeric
        Pixel value at given position.

    """
    if mode == b'C':
        if (r < 0) or (r >= rows) or (c < 0) or (c >= cols):
            return cval
        else:
            return image[r * cols + c]
    else:
        return <np_real_numeric>(image[coord_map(rows, r, mode) * cols +
                                       coord_map(cols, c, mode)])


# Note: argument `sat` is an INTEGRAL IMAGE

cdef np_real_numeric integrate(np_real_numeric[:, ::1] sat,
                               Py_ssize_t r0, Py_ssize_t c0,
                               Py_ssize_t r1, Py_ssize_t c1) noexcept nogil:
    """
    Using a summed area table / integral image, calculate the sum
    over a given window.

    This function is the same as the `integrate` function in
    `skimage.transform.integrate`, but this Cython version significantly
    speeds up the code.

    Parameters
    ----------
    sat : ndarray of np_real_numeric
        Summed area table / integral image.
    r0, c0 : int
        Top-left corner of block to be summed.
    r1, c1 : int
        Bottom-right corner of block to be summed.

    Returns
    -------
    S : np_real_numeric
        Sum over the given window.
    """
    cdef np_real_numeric S = 0

    S += sat[r1, c1]

    if (r0 - 1 >= 0) and (c0 - 1 >= 0):
        S += sat[r0 - 1, c0 - 1]

    if (r0 - 1 >= 0):
        S -= sat[r0 - 1, c1]

    if (c0 - 1 >= 0):
        S -= sat[r1, c0 - 1]

    return S


#
# From skimage\_shared\interpolation.pxd
#

cdef inline Py_ssize_t round(np_floats r) noexcept nogil:
    return <Py_ssize_t>(
        (r + <np_floats>0.5) if (r > <np_floats>0.0) else (r - <np_floats>0.5)
    )

cdef inline void bilinear_interpolation(
        np_real_numeric* image, Py_ssize_t rows, Py_ssize_t cols,
        np_floats r, np_floats c, char mode, np_real_numeric cval,
        np_real_numeric_out* out) noexcept nogil:
    """Bilinear interpolation at a given position in the image.

    Parameters
    ----------
    image : numeric array
        Input image.
    rows, cols : int
        Shape of image.
    r, c : np_float
        Position at which to interpolate.
    mode : {'C', 'W', 'S', 'E', 'R'}
        Wrapping mode. Constant, Wrap, Symmetric, Edge or Reflect.
    cval : numeric
        Constant value to use for constant mode.

    Returns
    -------
    value : numeric
        Interpolated value.

    """
    cdef np_floats dr, dc
    cdef long minr, minc, maxr, maxc

    minr = <long>floor(r)
    minc = <long>floor(c)
    maxr = <long>ceil(r)
    maxc = <long>ceil(c)
    dr = r - minr
    dc = c - minc

    cdef cnp.float64_t top
    cdef cnp.float64_t bottom

    cdef np_real_numeric top_left = get_pixel2d(image, rows, cols, minr, minc, mode, cval)
    cdef np_real_numeric top_right = get_pixel2d(image, rows, cols, minr, maxc, mode, cval)
    cdef np_real_numeric bottom_left = get_pixel2d(image, rows, cols, maxr, minc, mode, cval)
    cdef np_real_numeric bottom_right = get_pixel2d(image, rows, cols, maxr, maxc, mode, cval)

    top = (1 - dc) * top_left + dc * top_right
    bottom = (1 - dc) * bottom_left + dc * bottom_right
    out[0] = <np_real_numeric_out> ((1 - dr) * top + dr * bottom)


cdef inline int _bit_rotate_right(int value, int length) nogil:
    """Cyclic bit shift to the right.

    Parameters
    ----------
    value : int
        integer value to shift
    length : int
        number of bits of integer

    """
    return (value >> 1) | ((value & 1) << (length - 1))


def _local_binary_pattern(cnp.float64_t[:, ::1] image,
                          int P, cnp.float64_t R, char method=b'D'):
    """Gray scale and rotation invariant LBP (Local Binary Patterns).

    LBP is an invariant descriptor that can be used for texture classification.

    Parameters
    ----------
    image : (N, M) cnp.float64_t array
        Graylevel image.
    P : int
        Number of circularly symmetric neighbor set points (quantization of
        the angular space).
    R : float
        Radius of circle (spatial resolution of the operator).
    method : {'D', 'R', 'U', 'N', 'V'}
        Method to determine the pattern.

        * 'D': 'default'
        * 'R': 'ror'
        * 'U': 'uniform'
        * 'N': 'nri_uniform'
        * 'V': 'var'

    Returns
    -------
    output : (N, M) array
        LBP image.
    """

    # texture weights
    cdef int[::1] weights = 2 ** np.arange(P, dtype=np.int32)
    # local position of texture elements
    rr = - R * np.sin(2 * np.pi * np.arange(P, dtype=np.float64) / P)
    cc = R * np.cos(2 * np.pi * np.arange(P, dtype=np.float64) / P)
    cdef cnp.float64_t[::1] rp = np.round(rr, 5)
    cdef cnp.float64_t[::1] cp = np.round(cc, 5)

    # pre-allocate arrays for computation
    cdef cnp.float64_t[::1] texture = np.zeros(P, dtype=np.float64)
    cdef signed char[::1] signed_texture = np.zeros(P, dtype=np.int8)
    cdef int[::1] rotation_chain = np.zeros(P, dtype=np.int32)

    output_shape = (image.shape[0], image.shape[1])
    cdef cnp.float64_t[:, ::1] output = np.zeros(output_shape, dtype=np.float64)

    cdef Py_ssize_t rows = image.shape[0]
    cdef Py_ssize_t cols = image.shape[1]

    cdef cnp.float64_t lbp
    cdef Py_ssize_t r, c, changes, i
    cdef Py_ssize_t rot_index, n_ones
    cdef cnp.int8_t first_zero, first_one

    # To compute the variance features
    cdef cnp.float64_t sum_, var_, texture_i

    with nogil:
        for r in range(image.shape[0]):
            for c in range(image.shape[1]):
                for i in range(P):
                    bilinear_interpolation[cnp.float64_t, cnp.float64_t, cnp.float64_t](
                            &image[0, 0], rows, cols, r + rp[i], c + cp[i],
                            b'C', 0, &texture[i])
                # signed / thresholded texture
                for i in range(P):
                    if texture[i] - image[r, c] >= 0:
                        signed_texture[i] = 1
                    else:
                        signed_texture[i] = 0

                lbp = 0

                # if method == b'var':
                if method == b'V':
                    # Compute the variance without passing from numpy.
                    # Following the LBP paper, we're taking a biased estimate
                    # of the variance (ddof=0)
                    sum_ = 0.0
                    var_ = 0.0
                    for i in range(P):
                        texture_i = texture[i]
                        sum_ += texture_i
                        var_ += texture_i * texture_i
                    var_ = (var_ - (sum_ * sum_) / P) / P
                    if var_ != 0:
                        lbp = var_
                    else:
                        lbp = NAN
                # if method == b'uniform':
                elif method == b'U' or method == b'N':
                    # determine number of 0 - 1 changes
                    changes = 0
                    for i in range(P - 1):
                        changes += (signed_texture[i]
                                    - signed_texture[i + 1]) != 0
                    if method == b'N':
                        # Uniform local binary patterns are defined as patterns
                        # with at most 2 value changes (from 0 to 1 or from 1 to
                        # 0). Uniform patterns can be characterized by their
                        # number `n_ones` of 1.  The possible values for
                        # `n_ones` range from 0 to P.
                        #
                        # Here is an example for P = 4:
                        # n_ones=0: 0000
                        # n_ones=1: 0001, 1000, 0100, 0010
                        # n_ones=2: 0011, 1001, 1100, 0110
                        # n_ones=3: 0111, 1011, 1101, 1110
                        # n_ones=4: 1111
                        #
                        # For a pattern of size P there are 2 constant patterns
                        # corresponding to n_ones=0 and n_ones=P. For each other
                        # value of `n_ones` , i.e n_ones=[1..P-1], there are P
                        # possible patterns which are related to each other
                        # through circular permutations. The total number of
                        # uniform patterns is thus (2 + P * (P - 1)).

                        # Given any pattern (uniform or not) we must be able to
                        # associate a unique code:
                        #
                        # 1. Constant patterns patterns (with n_ones=0 and
                        # n_ones=P) and non uniform patterns are given fixed
                        # code values.
                        #
                        # 2. Other uniform patterns are indexed considering the
                        # value of n_ones, and an index called 'rot_index'
                        # representing the number of circular right shifts
                        # required to obtain the pattern starting from a
                        # reference position (corresponding to all zeros stacked
                        # on the right). This number of rotations (or circular
                        # right shifts) 'rot_index' is efficiently computed by
                        # considering the positions of the first 1 and the first
                        # 0 found in the pattern.

                        if changes <= 2:
                            # We have a uniform pattern
                            n_ones = 0  # determines the number of ones
                            first_one = -1  # position was the first one
                            first_zero = -1  # position of the first zero
                            for i in range(P):
                                if signed_texture[i]:
                                    n_ones += 1
                                    if first_one == -1:
                                        first_one = i
                                else:
                                    if first_zero == -1:
                                        first_zero = i
                            if n_ones == 0:
                                lbp = 0
                            elif n_ones == P:
                                lbp = P * (P - 1) + 1
                            else:
                                if first_one == 0:
                                    rot_index = n_ones - first_zero
                                else:
                                    rot_index = P - first_one
                                lbp = 1 + (n_ones - 1) * P + rot_index
                        else:  # changes > 2
                            lbp = P * (P - 1) + 2
                    else:  # method != 'N'
                        if changes <= 2:
                            for i in range(P):
                                lbp += signed_texture[i]
                        else:
                            lbp = P + 1
                else:
                    # method == b'default'
                    for i in range(P):
                        lbp += signed_texture[i] * weights[i]

                    # method == b'ror'
                    if method == b'R':
                        # shift LBP P times to the right and get minimum value
                        rotation_chain[0] = <int>lbp
                        for i in range(1, P):
                            rotation_chain[i] = \
                                _bit_rotate_right(rotation_chain[i - 1], P)
                        lbp = rotation_chain[0]
                        for i in range(1, P):
                            lbp = min(lbp, rotation_chain[i])

                output[r, c] = lbp

    return np.asarray(output)



#
# Uniform LBP for uint8 images.
#
# All public `_uniform_lbp_uint8*` variants share `_uniform_code` (a single pixel) and
# `_uniform_lbp_region` (a rectangular region, optionally masked, parallelised over 64x64 tiles with OpenMP).
#
# The arithmetic is identical to skimage.feature.local_binary_pattern(method="uniform"):
# bilinear interpolation in double precision, constant (zero) boundary mode, sampling offsets rounded
# to 5 decimals, and the number of 0/1 transitions does NOT include the wrap-around transition.
#

cdef extern from *:
    """
    #ifdef _OPENMP
    #define FASTLBP_HAS_OPENMP 1
    #else
    #define FASTLBP_HAS_OPENMP 0
    #endif
    """
    int FASTLBP_HAS_OPENMP


def openmp_enabled():
    """Return True if the extension was compiled with OpenMP (i.e. `num_threads > 1` is effective)."""
    return FASTLBP_HAS_OPENMP == 1


cdef inline double _pixel(const cnp.uint8_t* img, Py_ssize_t rows, Py_ssize_t cols,
                          long r, long c) noexcept nogil:
    if r < 0 or r >= rows or c < 0 or c >= cols:
        return 0.0
    return <double>img[r * cols + c]


# Pixels are processed in TILE x TILE tiles. For each tile, the sampling coordinates and interpolation
# weights of every (row, sample) and (column, sample) pair are tabulated once: they depend only on the row
# (resp. the column), so the inner loop does no floor() calls. Each table entry is computed with exactly the
# same expressions as a direct per-pixel computation, so the codes are unchanged (bit-identical).
cdef enum:
    TILE = 64


cdef inline void _axis_table(Py_ssize_t pos, Py_ssize_t shift, bint shifted, const double* offsets, int P,
                             Py_ssize_t* lo, Py_ssize_t* hi, double* weight) noexcept nogil:
    """Sampling coordinates and weights along one axis for local position `pos` (absolute: pos + shift)."""
    cdef double s, a
    cdef Py_ssize_t m
    cdef int i
    for i in range(P):
        s = pos + offsets[i]
        m = <Py_ssize_t>floor(s)
        lo[i] = m
        # == ceil(); avoids a libm call
        hi[i] = m + (s > m)
        if shifted:
            # weights from absolute coordinates: a sub-image gives bit-identical results to the full image
            a = (pos + shift) + offsets[i]
            weight[i] = a - <Py_ssize_t>floor(a)
        else:
            weight[i] = s - m


cdef inline cnp.uint16_t _uniform_code(const cnp.uint8_t* img, Py_ssize_t rows, Py_ssize_t cols,
                                       Py_ssize_t r, Py_ssize_t c, bint interior,
                                       const Py_ssize_t* rlo, const Py_ssize_t* rhi, const double* rw,
                                       const Py_ssize_t* clo, const Py_ssize_t* chi, const double* cw,
                                       int P) noexcept nogil:
    """
    Uniform LBP code of pixel (r, c), given the tabulated sampling coordinates/weights of its row and column.
    `interior` means that all sampled pixels are inside the image (no bounds checks needed).
    """
    cdef double center = <double>img[r * cols + c]
    cdef double dr, dc, top, bottom, value
    cdef double tl, tr, bl, br
    cdef Py_ssize_t minr, minc, maxr, maxc
    cdef int i, bit, prev_bit = -1, changes = 0, n_ones = 0

    for i in range(P):
        minr = rlo[i]
        maxr = rhi[i]
        minc = clo[i]
        maxc = chi[i]
        dr = rw[i]
        dc = cw[i]

        if interior:
            tl = img[minr * cols + minc]
            tr = img[minr * cols + maxc]
            bl = img[maxr * cols + minc]
            br = img[maxr * cols + maxc]
        else:
            tl = _pixel(img, rows, cols, minr, minc)
            tr = _pixel(img, rows, cols, minr, maxc)
            bl = _pixel(img, rows, cols, maxr, minc)
            br = _pixel(img, rows, cols, maxr, maxc)

        top = (1 - dc) * tl + dc * tr
        bottom = (1 - dc) * bl + dc * br
        value = (1 - dr) * top + dr * bottom

        bit = value - center >= 0
        changes += bit != prev_bit
        prev_bit = bit
        n_ones += bit

    # the first sample was compared with the initial prev_bit = -1, which is not a transition
    changes -= 1
    if changes <= 2:
        return <cnp.uint16_t>n_ones
    return <cnp.uint16_t>(P + 1)


cdef void _uniform_lbp_region(const cnp.uint8_t* img, Py_ssize_t rows, Py_ssize_t cols,
                              cnp.uint16_t* out,
                              Py_ssize_t top, Py_ssize_t bottom, Py_ssize_t left, Py_ssize_t right,
                              Py_ssize_t abs_r0, Py_ssize_t abs_c0,
                              const cnp.uint8_t* mask,
                              const cnp.uint8_t* patch_mask, Py_ssize_t patchsize,
                              const double* rp, const double* cp, int P, int num_threads,
                              Py_ssize_t* idx_scratch, double* weight_scratch) noexcept nogil:
    """
    Compute codes of img[top:rows-bottom, left:cols-right] into `out` (C-contiguous, shape of that region).

    - (abs_r0, abs_c0): absolute coordinates of the region origin img[top, left].
    - mask: optional pixel mask with the shape of the region; pixels with mask == 0 are skipped (code 0).
    - patch_mask: optional (out_rows // patchsize, out_cols // patchsize) mask; only pixels of full patches
      with a non-zero mask value are computed (others get code 0).
    - Pixels outside the region (the padding) are read as LBP neighbours but not computed.
    - idx_scratch: num_threads * 4 * TILE * P entries; weight_scratch: num_threads * 2 * TILE * P entries.
    """
    cdef Py_ssize_t out_rows = rows - top - bottom
    cdef Py_ssize_t out_cols = cols - left - right
    cdef Py_ssize_t prows = 0, pcols = 0
    cdef Py_ssize_t lr, lc, r, c, tr0, tc0, tr1, tc1, t, ntr, ntc, k
    cdef Py_ssize_t shift_r = abs_r0 - top, shift_c = abs_c0 - left
    cdef bint shifted = shift_r != 0 or shift_c != 0
    cdef Py_ssize_t i, margin = 0
    cdef Py_ssize_t tp = TILE * P
    cdef bint row_interior
    cdef Py_ssize_t* rlo
    cdef Py_ssize_t* rhi
    cdef Py_ssize_t* clo
    cdef Py_ssize_t* chi
    cdef double* rw
    cdef double* cw
    cdef int tid

    # pixels at least `margin` away from the image border sample only in-bounds pixels
    for i in range(P):
        margin = max(margin, <Py_ssize_t>ceil(fabs(rp[i])), <Py_ssize_t>ceil(fabs(cp[i])))
    margin += 1

    if patch_mask != NULL:
        prows = out_rows // patchsize
        pcols = out_cols // patchsize

    ntr = (out_rows + TILE - 1) // TILE
    ntc = (out_cols + TILE - 1) // TILE
    for t in prange(ntr * ntc, num_threads=num_threads, schedule="dynamic", chunksize=1):
        tid = threadid()
        rlo = idx_scratch + tid * 4 * tp
        rhi = rlo + tp
        clo = rhi + tp
        chi = clo + tp
        rw = weight_scratch + tid * 2 * tp
        cw = rw + tp

        tr0 = (t // ntc) * TILE
        tc0 = (t % ntc) * TILE
        tr1 = min(tr0 + TILE, out_rows)
        tc1 = min(tc0 + TILE, out_cols)

        for k in range(tr1 - tr0):
            _axis_table(tr0 + k + top, shift_r, shifted, rp, P, rlo + k * P, rhi + k * P, rw + k * P)
        for k in range(tc1 - tc0):
            _axis_table(tc0 + k + left, shift_c, shifted, cp, P, clo + k * P, chi + k * P, cw + k * P)

        for lr in range(tr0, tr1):
            if patch_mask != NULL and lr >= prows * patchsize:
                continue
            r = lr + top
            row_interior = r >= margin and r < rows - margin
            for lc in range(tc0, tc1):
                if mask != NULL and mask[lr * out_cols + lc] == 0:
                    continue
                if patch_mask != NULL:
                    if lc >= pcols * patchsize or patch_mask[(lr // patchsize) * pcols + lc // patchsize] == 0:
                        continue
                c = lc + left
                out[lr * out_cols + lc] = _uniform_code(
                    img, rows, cols, r, c,
                    row_interior and c >= margin and c < cols - margin,
                    rlo + (lr - tr0) * P, rhi + (lr - tr0) * P, rw + (lr - tr0) * P,
                    clo + (lc - tc0) * P, chi + (lc - tc0) * P, cw + (lc - tc0) * P,
                    P)


cdef tuple _sampling_offsets(int P, double R):
    """Row/column offsets of the P sampling points (same as skimage)."""
    angles = 2 * np.pi * np.arange(P, dtype=np.float64) / P
    rp = np.ascontiguousarray(np.round(-R * np.sin(angles), 5))
    cp = np.ascontiguousarray(np.round(R * np.cos(angles), 5))
    return rp, cp


cdef object _run(const cnp.uint8_t[:, ::1] image, int P, double R,
                 Py_ssize_t top, Py_ssize_t bottom, Py_ssize_t left, Py_ssize_t right,
                 Py_ssize_t abs_r0, Py_ssize_t abs_c0,
                 const cnp.uint8_t[:, ::1] mask, const cnp.uint8_t[:, ::1] patch_mask, Py_ssize_t patchsize,
                 int num_threads):
    if P < 1:
        raise ValueError("P must be positive")
    if num_threads < 1:
        raise ValueError("num_threads must be positive")
    cdef Py_ssize_t rows = image.shape[0], cols = image.shape[1]
    if top < 0 or bottom < 0 or left < 0 or right < 0 or top + bottom > rows or left + right > cols:
        raise ValueError("invalid paddings")
    out_np = np.zeros((rows - top - bottom, cols - left - right), dtype=np.uint16)
    cdef cnp.uint16_t[:, ::1] out = out_np
    if out.shape[0] == 0 or out.shape[1] == 0:
        return out_np

    cdef const cnp.uint8_t* mask_ptr = NULL
    cdef const cnp.uint8_t* patch_mask_ptr = NULL
    if mask is not None:
        if mask.shape[0] != out.shape[0] or mask.shape[1] != out.shape[1]:
            raise ValueError("mask must have the shape of the computed region")
        mask_ptr = &mask[0, 0]
    if patch_mask is not None:
        if patchsize < 1:
            raise ValueError("patchsize must be positive")
        if patch_mask.shape[0] != out.shape[0] // patchsize or patch_mask.shape[1] != out.shape[1] // patchsize:
            raise ValueError("patch_mask must have shape (region_rows // patchsize, region_cols // patchsize)")
        if patch_mask.shape[0] == 0 or patch_mask.shape[1] == 0:
            return out_np
        patch_mask_ptr = &patch_mask[0, 0]

    rp_np, cp_np = _sampling_offsets(P, R)
    cdef const double[::1] rp = rp_np
    cdef const double[::1] cp = cp_np

    # per-thread tables of _uniform_lbp_region (without OpenMP, prange runs on one thread with threadid() == 0)
    cdef int nthreads = num_threads if FASTLBP_HAS_OPENMP else 1
    idx_np = np.empty(nthreads * 4 * TILE * P, dtype=np.intp)
    weight_np = np.empty(nthreads * 2 * TILE * P, dtype=np.float64)
    cdef Py_ssize_t[::1] idx_scratch = idx_np
    cdef double[::1] weight_scratch = weight_np

    with nogil:
        _uniform_lbp_region(&image[0, 0], rows, cols, &out[0, 0], top, bottom, left, right, abs_r0, abs_c0,
                            mask_ptr, patch_mask_ptr, patchsize, &rp[0], &cp[0], P, nthreads,
                            &idx_scratch[0], &weight_scratch[0])
    return out_np


def _uniform_lbp_uint8(const cnp.uint8_t[:, ::1] image, int P, double R, int num_threads=1):
    return _run(image, P, R, 0, 0, 0, 0, 0, 0, None, None, 0, num_threads)


def _uniform_lbp_uint8_masked(const cnp.uint8_t[:, ::1] image, const cnp.uint8_t[:, ::1] mask, int P, double R,
                              int num_threads=1):
    return _run(image, P, R, 0, 0, 0, 0, 0, 0, mask, None, 0, num_threads)


def _uniform_lbp_uint8_patch_masked(const cnp.uint8_t[:, ::1] image, const cnp.uint8_t[:, ::1] patch_mask,
                                    int patchsize, int P, double R, int num_threads=1):
    return _run(image, P, R, 0, 0, 0, 0, 0, 0, None, patch_mask, patchsize, num_threads)


def _uniform_lbp_uint8_padded_absolute(const cnp.uint8_t[:, ::1] image, int P, double R,
                                       Py_ssize_t abs_r, Py_ssize_t abs_c,
                                       Py_ssize_t top, Py_ssize_t bottom, Py_ssize_t left, Py_ssize_t right,
                                       int num_threads=1):
    """Codes of image[top:-bottom, left:-right]; (abs_r, abs_c) are the absolute coordinates of image[top, left]."""
    return _run(image, P, R, top, bottom, left, right, abs_r, abs_c, None, None, 0, num_threads)


def _uniform_lbp_uint8_padded_absolute_masked(const cnp.uint8_t[:, ::1] image, const cnp.uint8_t[:, ::1] mask,
                                              int P, double R, Py_ssize_t abs_r, Py_ssize_t abs_c,
                                              Py_ssize_t top, Py_ssize_t bottom, Py_ssize_t left, Py_ssize_t right,
                                              int num_threads=1):
    return _run(image, P, R, top, bottom, left, right, abs_r, abs_c, mask, None, 0, num_threads)


def _uniform_lbp_uint8_padded_absolute_patch_masked(const cnp.uint8_t[:, ::1] image,
                                                    const cnp.uint8_t[:, ::1] patch_mask,
                                                    int patchsize, int P, double R,
                                                    Py_ssize_t abs_r, Py_ssize_t abs_c,
                                                    Py_ssize_t top, Py_ssize_t bottom,
                                                    Py_ssize_t left, Py_ssize_t right,
                                                    int num_threads=1):
    return _run(image, P, R, top, bottom, left, right, abs_r, abs_c, None, patch_mask, patchsize, num_threads)
