// CUDA implementation of the uniform LBP operator used by fastlbp.
//
// The kernel reproduces the CPU implementation in src/_lbp.pyx (and therefore
// skimage.feature.local_binary_pattern(method="uniform")) bit-for-bit:
//   * sampling offsets are computed on the host by the caller (with numpy,
//     exactly like the CPU code) and passed in;
//   * interpolation is done in double precision (build with -fmad=false so
//     that no fused multiply-adds change the rounding);
//   * the number of 0/1 transitions does NOT include the wrap-around
//     transition between the last and the first sample (same as skimage);
//   * fractional interpolation weights are derived from *absolute* image
//     coordinates (row_origin/col_origin), like the CPU "padded_absolute"
//     variants, so that processing a chunk gives the same result as
//     processing the whole image.
//
// Errors are reported through return codes, never by terminating the process.

#include <cstdint>
#include <cmath>
#include <cuda_runtime_api.h>

#include "main.h"

#define TILE_WIDTH 16  // 16x16 = 256 threads per block

#define RETURN_IF_ERROR(expr)                 \
    do {                                      \
        cudaError_t _err = (expr);            \
        if (_err != cudaSuccess) {            \
            status = (int)_err;               \
            goto cleanup;                     \
        }                                     \
    } while (0)

__device__ __forceinline__ double get_pixel(const uint8_t* img, long rows, long cols, long r, long c) {
    // constant mode with cval = 0
    if (r < 0 || r >= rows || c < 0 || c >= cols) return 0.0;
    return (double)img[r * cols + c];
}

__global__ void uniform_lbp_kernel(const uint8_t* __restrict__ img, uint16_t* __restrict__ out, int width,
                                   int height, const double* __restrict__ rp, const double* __restrict__ cp,
                                   int npoints, long row_origin, long col_origin) {
    const long c = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long r = (long)blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= width || r >= height) return;

    const double center = (double)img[r * width + c];

    int prev_bit = 0;
    unsigned int changes = 0;
    unsigned int n_ones = 0;

    for (int i = 0; i < npoints; ++i) {
        const double sr = (double)r + rp[i];
        const double sc = (double)c + cp[i];
        const double abs_r = (double)(r + row_origin) + rp[i];
        const double abs_c = (double)(c + col_origin) + cp[i];

        const long minr = (long)floor(sr);
        const long minc = (long)floor(sc);
        const long maxr = (long)ceil(sr);
        const long maxc = (long)ceil(sc);

        const double dr = abs_r - floor(abs_r);
        const double dc = abs_c - floor(abs_c);

        const double tl = get_pixel(img, height, width, minr, minc);
        const double tr = get_pixel(img, height, width, minr, maxc);
        const double bl = get_pixel(img, height, width, maxr, minc);
        const double br = get_pixel(img, height, width, maxr, maxc);

        const double top = (1 - dc) * tl + dc * tr;
        const double bottom = (1 - dc) * bl + dc * br;
        const double value = (1 - dr) * top + dr * bottom;

        const int bit = (value - center >= 0) ? 1 : 0;
        if (i > 0 && bit != prev_bit) ++changes;
        prev_bit = bit;
        n_ones += (unsigned int)bit;
    }

    out[r * width + c] = (uint16_t)((changes <= 2) ? n_ones : (unsigned int)(npoints + 1));
}

extern "C" int fastlbp_cuda_uniform_lbp(const uint8_t* img, uint16_t* out, int width, int height,
                                        const double* rp, const double* cp, int npoints, long row_origin,
                                        long col_origin) {
    int status = 0;
    uint8_t* d_img = nullptr;
    uint16_t* d_out = nullptr;
    double* d_offsets = nullptr;

    const size_t npix = (size_t)width * (size_t)height;
    const size_t off_bytes = (size_t)npoints * sizeof(double);

    if (npix == 0) return 0;

    RETURN_IF_ERROR(cudaMalloc((void**)&d_img, npix * sizeof(uint8_t)));
    RETURN_IF_ERROR(cudaMalloc((void**)&d_out, npix * sizeof(uint16_t)));
    RETURN_IF_ERROR(cudaMalloc((void**)&d_offsets, 2 * off_bytes));

    RETURN_IF_ERROR(cudaMemcpy(d_img, img, npix * sizeof(uint8_t), cudaMemcpyHostToDevice));
    RETURN_IF_ERROR(cudaMemcpy(d_offsets, rp, off_bytes, cudaMemcpyHostToDevice));
    RETURN_IF_ERROR(cudaMemcpy(d_offsets + npoints, cp, off_bytes, cudaMemcpyHostToDevice));

    {
        dim3 block(TILE_WIDTH, TILE_WIDTH);
        dim3 grid((width + TILE_WIDTH - 1) / TILE_WIDTH, (height + TILE_WIDTH - 1) / TILE_WIDTH);
        uniform_lbp_kernel<<<grid, block>>>(d_img, d_out, width, height, d_offsets, d_offsets + npoints, npoints,
                                            row_origin, col_origin);
    }
    RETURN_IF_ERROR(cudaGetLastError());
    RETURN_IF_ERROR(cudaDeviceSynchronize());
    RETURN_IF_ERROR(cudaMemcpy(out, d_out, npix * sizeof(uint16_t), cudaMemcpyDeviceToHost));

cleanup:
    if (d_img) cudaFree(d_img);
    if (d_out) cudaFree(d_out);
    if (d_offsets) cudaFree(d_offsets);
    return status;
}

extern "C" int fastlbp_cuda_device_count(void) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
        cudaGetLastError();  // reset the sticky error state
        return 0;
    }
    return count;
}

extern "C" const char* fastlbp_cuda_error_string(int code) { return cudaGetErrorString((cudaError_t)code); }
