from . import _lbp, lbp, utils
from .fastlbp import (
    FastlbpResult,
    cuda_build_available,
    get_p_for_r,
    get_radii,
    is_cuda_available,
    run_chunked_fastlbp,
    run_cuda_fastlbp,
    run_fastlbp,
    run_patch_fastlbp,
)
from .utils import (
    create_sample_image,
    get_all_features_details,
    get_feature_details,
    load_sample_image,
    patchify_image_mask,
)

# I will use the following versioning scheme https://stackoverflow.com/a/76129798
# - main branch gets 1.2.3
# - dev branch gets 1.2.3.dev1
# - feature branch gets 1.2.3.dev0+feature.improve.logs
__version__ = "0.3.4"


def show_config() -> dict:
    """
    Print and return information about the fastlbp build, e.g. whether GPU (CUDA) support is available.

    Example: `python -c "import fastlbp; fastlbp.show_config()"`
    """
    import numpy as np

    info = {
        "fastlbp": __version__,
        "numpy": np.__version__,
        "openmp": lbp.openmp_enabled(),
        "cuda_extension_built": cuda_build_available(),
        "cuda_devices": 0,
    }
    if info["cuda_extension_built"]:
        from ._lbp_gpu import cuda_device_count

        info["cuda_devices"] = cuda_device_count()

    for k, v in info.items():
        print(f"{k:>22}: {v}")
    if not info["cuda_extension_built"]:
        print("GPU support is not built. Reinstall with e.g. `FASTLBP_CUDA=1 pip install --no-binary fastlbp fastlbp`.")
    elif info["cuda_devices"] == 0:
        print("GPU support is built, but no usable CUDA device/driver was found.")
    return info


__all__ = [
    "run_fastlbp",
    "run_chunked_fastlbp",
    "run_patch_fastlbp",
    "run_cuda_fastlbp",
    "is_cuda_available",
    "cuda_build_available",
    "show_config",
    "FastlbpResult",
    "get_radii",
    "get_p_for_r",
    "load_sample_image",
    "create_sample_image",
    "get_all_features_details",
    "get_feature_details",
    "patchify_image_mask",
    "lbp",
    "_lbp",
    "utils",
]
