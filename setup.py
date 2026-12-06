"""Build script for fastlbp.

The CPU extension (``fastlbp._lbp``) is always built.

The optional GPU extension (``fastlbp._lbp_gpu``) is controlled by the
``FASTLBP_CUDA`` environment variable:

* ``auto`` (default) -- build it if a CUDA toolkit is found; otherwise, or if
  the CUDA build fails, fall back to a CPU-only build with a clear message.
* ``1`` / ``on`` / ``true`` / ``force`` -- CUDA is required; the build fails if
  the toolkit is missing or the CUDA compilation fails.
* ``0`` / ``off`` / ``false`` -- never build the CUDA extension.

The legacy ``FORCE_CUDA=1`` is still honoured and is equivalent to ``FASTLBP_CUDA=1``.

Other knobs:

* ``CUDA_HOME`` / ``CUDA_PATH`` -- location of the CUDA toolkit (otherwise
  ``nvcc`` on ``PATH``, ``$CONDA_PREFIX`` and ``/usr/local/cuda`` are tried).
* ``FASTLBP_CUDA_ARCH`` -- semicolon/comma separated list of GPU architectures,
  e.g. ``"75;86;89"``. Defaults to nvcc's own default.
"""

import os
import shutil
import subprocess
import sys

import numpy as np
from Cython.Build import cythonize
from Cython.Distutils import build_ext
from setuptools import Extension, setup

GPU_EXT_NAME = "fastlbp._lbp_gpu"
CUDA_SOURCE = os.path.join("src", "fastlbp", "cuda", "cuda", "main.cu")

_TRUE = {"1", "on", "true", "yes", "force", "required"}
_FALSE = {"0", "off", "false", "no", "none", "disable", "disabled"}


def _log(msg: str) -> None:
    # stderr so the message is visible with `pip install -v` and in build logs
    print(f"[fastlbp build] {msg}", file=sys.stderr, flush=True)


def _cuda_mode() -> str:
    """Return one of 'auto', 'on', 'off'."""
    raw = os.environ.get("FASTLBP_CUDA")
    if raw is None and os.environ.get("FORCE_CUDA", "").strip().lower() in _TRUE:
        return "on"
    val = (raw or "auto").strip().lower()
    if val in _TRUE:
        return "on"
    if val in _FALSE:
        return "off"
    if val != "auto":
        _log(f"unrecognised FASTLBP_CUDA={raw!r}; using 'auto'")
    return "auto"


def _first_existing(*paths):
    for p in paths:
        if p and os.path.exists(p):
            return os.path.abspath(p)
    return None


def _candidate_cuda_homes():
    for env_var in ("CUDA_HOME", "CUDA_PATH", "CUDAHOME", "CUDA_ROOT"):
        if os.environ.get(env_var):
            yield os.environ[env_var]
    nvcc = shutil.which("nvcc")
    if nvcc:
        yield os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
    if os.environ.get("CONDA_PREFIX"):
        yield os.environ["CONDA_PREFIX"]
    yield "/usr/local/cuda"
    yield "/opt/cuda"


def locate_cuda():
    """Return a dict describing the CUDA toolkit, or None if it cannot be found."""
    for home in _candidate_cuda_homes():
        if not os.path.isdir(home):
            continue
        nvcc = _first_existing(os.path.join(home, "bin", "nvcc"))
        # conda's cuda-toolkit keeps headers/libs under targets/<arch>-linux
        target_dir = os.path.join(home, "targets", "x86_64-linux")
        include = next(
            (
                os.path.abspath(d)
                for d in (os.path.join(home, "include"), os.path.join(target_dir, "include"))
                if os.path.exists(os.path.join(d, "cuda_runtime_api.h"))
            ),
            None,
        )
        lib = _first_existing(
            os.path.join(home, "lib64"),
            os.path.join(home, "lib"),
            os.path.join(target_dir, "lib"),
        )
        if nvcc and include and lib:
            return {"home": os.path.abspath(home), "nvcc": nvcc, "include": include, "lib": lib}
    return None


class build_ext_with_optional_cuda(build_ext):
    """Builds the CPU extension always, and the CUDA extension when available/requested."""

    def build_extensions(self):
        mode = _cuda_mode()
        cuda = None

        if mode == "off":
            _log("FASTLBP_CUDA=off: building the CPU-only version.")
        else:
            cuda = locate_cuda()
            if cuda is None:
                msg = (
                    "CUDA toolkit not found (looked at CUDA_HOME/CUDA_PATH, nvcc on PATH, "
                    "$CONDA_PREFIX, /usr/local/cuda)."
                )
                if mode == "on":
                    raise RuntimeError(msg + " Set CUDA_HOME, or set FASTLBP_CUDA=auto to allow a CPU-only build.")
                _log(msg + " Building the CPU-only version. Set CUDA_HOME to enable GPU support.")
            else:
                _log(f"found CUDA toolkit at {cuda['home']} (nvcc: {cuda['nvcc']})")
                try:
                    self._prepare_cuda_extension(cuda)
                except (OSError, subprocess.CalledProcessError) as e:
                    if mode == "on":
                        raise
                    _log(f"CUDA compilation failed ({e}). Building the CPU-only version.")
                    cuda = None

        if cuda is None:
            self.extensions = [e for e in self.extensions if e.name != GPU_EXT_NAME]

        super().build_extensions()
        _log("GPU (CUDA) support: " + ("ENABLED" if cuda else "disabled"))

    def _nvcc_arch_flags(self):
        archs = os.environ.get("FASTLBP_CUDA_ARCH", "").replace(",", ";").split(";")
        flags = []
        for a in filter(None, (x.strip() for x in archs)):
            a = a.replace(".", "")
            flags += ["-gencode", f"arch=compute_{a},code=sm_{a}"]
        return flags

    def _prepare_cuda_extension(self, cuda):
        os.makedirs(self.build_temp, exist_ok=True)
        obj = os.path.join(self.build_temp, "fastlbp_cuda_main.o")
        cmd = [
            cuda["nvcc"],
            "-c",
            "-O3",
            "-std=c++14",
            # no fused multiply-add: keeps GPU results bit-identical to the CPU implementation
            "-fmad=false",
            "-Xcompiler",
            "-fPIC",
            *self._nvcc_arch_flags(),
            "-I",
            cuda["include"],
            CUDA_SOURCE,
            "-o",
            obj,
        ]
        _log("compiling CUDA kernel: " + " ".join(cmd))
        subprocess.check_call(cmd)

        for ext in self.extensions:
            if ext.name != GPU_EXT_NAME:
                continue
            ext.extra_objects = [*ext.extra_objects, obj]
            ext.include_dirs = [*ext.include_dirs, cuda["include"]]
            ext.library_dirs = [*ext.library_dirs, cuda["lib"]]
            ext.runtime_library_dirs = [*ext.runtime_library_dirs, cuda["lib"]]
            if "cudart" not in ext.libraries:
                ext.libraries.append("cudart")


extensions = cythonize(
    [
        Extension("fastlbp._lbp", ["src/_lbp.pyx"], include_dirs=[np.get_include()]),
        Extension(
            GPU_EXT_NAME,
            ["src/fastlbp/cuda/_lbp_gpu.pyx"],
            language="c++",
            include_dirs=[np.get_include()],
        ),
    ],
    language_level="3str",
)

setup(
    ext_modules=extensions,
    cmdclass={"build_ext": build_ext_with_optional_cuda},
)
