#ifndef FASTLBP_CUDA_MAIN_H
#define FASTLBP_CUDA_MAIN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Compute uniform LBP codes of a single-channel uint8 image on the GPU.
// `rp`/`cp` are `npoints` row/column sampling offsets (computed by the caller).
// `row_origin`/`col_origin` are the absolute coordinates of img[0, 0] in the full image.
// Returns 0 on success or a cudaError_t code.
int fastlbp_cuda_uniform_lbp(const uint8_t* img, uint16_t* out, int width, int height, const double* rp,
                             const double* cp, int npoints, long row_origin, long col_origin);

// Number of usable CUDA devices (0 if there is no driver/device).
int fastlbp_cuda_device_count(void);

const char* fastlbp_cuda_error_string(int code);

#ifdef __cplusplus
}
#endif

#endif  // FASTLBP_CUDA_MAIN_H
