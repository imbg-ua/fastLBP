#!/usr/bin/env bash
# Installs the minimal CUDA toolkit (nvcc + static runtime) inside a manylinux_2_28 (AlmaLinux 8) container.
# Used by cibuildwheel (`before-all`). CUDA 12.x still supports Maxwell..Hopper (sm_50..sm_90).
set -euo pipefail

CUDA_VERSION="${CUDA_VERSION:-12.9}"  # >= 12.8 is needed for GCC 14 of manylinux_2_28
pkg_version="${CUDA_VERSION//./-}"
arch="$(uname -m)"
[ "$arch" = "aarch64" ] && repo_arch="sbsa" || repo_arch="$arch"

dnf install -y dnf-plugins-core
dnf config-manager --add-repo "https://developer.download.nvidia.com/compute/cuda/repos/rhel8/${repo_arch}/cuda-rhel8.repo"
dnf install -y "cuda-nvcc-${pkg_version}" "cuda-cudart-devel-${pkg_version}"
ln -sfn "/usr/local/cuda-${CUDA_VERSION}" /usr/local/cuda
/usr/local/cuda/bin/nvcc --version
