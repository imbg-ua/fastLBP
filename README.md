[![License: GPL v3](https://img.shields.io/badge/License-GPL%20v3-darkgreen)](https://github.com/imbg-ua/fastLBP/blob/main/LICENSE)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/fastlbp)
![PyPI - Status](https://img.shields.io/pypi/status/fastlbp)
![GitHub release](https://img.shields.io/github/v/release/imbg-ua/fastLBP)
[![PyPI](https://img.shields.io/pypi/v/fastlbp)](https://pypi.org/project/fastlbp)

# fastLBP

Highly parallel LBP implementation

> **Important pre-release warning**:
> If aborted mid-execution, this software sometimes create a lot of orphan processes that needs to be killed manually.
> Please, note down the name of your python script, search for `Python` in your task manager and look for the processes that correspond to your python script.

## Requirements

FastLBP is tested with Python 3.11 on Windows 10, Debian 11, and Ubuntu 22.04

Python requirements are:

- numpy >= 1.26.0
- Cython >= 3 (build-time only)
- scikit-image >= 0.22.0 and scipy
- pandas >= 2.1.1
- psutil
- optional: a CUDA toolkit (build-time) and an NVIDIA GPU (run-time) for `run_cuda_fastlbp`

## Installation

- Activate or create a Python 3.11 environment (e.g. using `conda create -y -n p11 python=3.11 && conda activate p11`)
- Verify you are using the right env
  - `python --version` and `pip --version`
- Install a stable version from PyPI
  `pip install fastlbp`
- Or build the latest version from sources
  ```
  git clone git@github.com:imbg-ua/fastLBP.git
  cd fastLBP
  # git checkout <branchname> # if you need a specific branch
  pip install . # this will install the fastlbp package in the current env
  ```
- You can use `import fastlbp` now

### GPU (CUDA) support

GPU support is optional and is decided **when fastlbp is built**. Check what you have with:

```bash
python -c "import fastlbp; fastlbp.show_config()"
```

```python
import fastlbp
fastlbp.is_cuda_available()     # True if the CUDA extension is built AND a GPU/driver is usable
fastlbp.cuda_build_available()  # True if the CUDA extension is built (even without a GPU)
features, _ = fastlbp.run_cuda_fastlbp(img, radii, npoints, patchsize=50)
```

When building from source (`pip install .`, or `pip install --no-binary fastlbp fastlbp`), the build is controlled by `FASTLBP_CUDA`:

| `FASTLBP_CUDA`           | behaviour                                                                                         |
| ------------------------ | ------------------------------------------------------------------------------------------------- |
| unset / `auto` (default) | build the GPU extension if a CUDA toolkit is found; otherwise (or if `nvcc` fails) build CPU-only |
| `1` / `on` / `force`     | CUDA is required: fail the installation if the toolkit is missing or the CUDA compilation fails   |
| `0` / `off`              | never build the GPU extension                                                                     |

The CUDA toolkit is looked up in `CUDA_HOME`/`CUDA_PATH`, then `nvcc` on `PATH`, `$CONDA_PREFIX`, and `/usr/local/cuda`.
Set `FASTLBP_CUDA_ARCH="75;86;89"` to compile for specific GPU architectures (default: nvcc's default).
The legacy `FORCE_CUDA=1` still works and means `FASTLBP_CUDA=1`.

```bash
# GPU build from source, fail loudly if CUDA cannot be used
FASTLBP_CUDA=1 CUDA_HOME=/usr/local/cuda pip install -v --no-binary fastlbp fastlbp

# CPU-only build from source
FASTLBP_CUDA=0 pip install .
```

Use `pip install -v` to see the `[fastlbp build]` messages that explain whether GPU support was enabled and why.
Note that `FASTLBP_CUDA`/`CUDA_HOME` have no effect if pip installs a prebuilt wheel from PyPI;
use `--no-binary fastlbp` to force a source build.

## Development

```bash
pip install -e ".[dev]"   # or ".[test]" for tests only
pre-commit install --install-hooks -t pre-commit -t pre-push

python -m pytest           # fast tests
python -m pytest -m slow   # long-running tests
pre-commit run --all-files # formatters (black, isort, prettier) and linters (ruff, cython-lint)
```

The CUDA pipeline logic is tested on every machine by substituting the CPU kernel for the GPU one;
tests of the real CUDA kernel run only when a GPU is available.

## Bug reporting

You can report a bug or suggest an improvement using [our github issues](https://github.com/imbg-ua/fastLBP/issues)

## Implemented modules

### run_fastlbp

Computes multiradial LBP of a single multichannel image in a parallel fashion.

Features:

- Powered by `fastlbp.lbp`, our implementation of `skimage.feature.local_binary_pattern`
- Concurrency is managed by Python's [`multiprocessing`](https://docs.python.org/3/library/multiprocessing.html) module
- Parallel computation via `multiprocessing.Pool` of size `ncpus`
- Efficient memory usage via `multiprocessing.shared_memory` to make sure processes do not create redundant copies of data
- If `save_intermediate_results=False` then computes everything in RAM, no filesystem usage

TODO:

- Use `max_ram` parameter to estimate optimal number of sub-processes and collect memory stats. Now `max_ram` **is ignored**.

## Planned modules

### run_chunked_skimage

Similar to [1. run_fastlbp](#1-run_fastlbp), but each subprocess should compute LBP for its image chunk, not the whole image.

### run_dask and run_chunked_dask

Similar to [1. run_fastlbp](#1-run_fastlbp), but use [Dask](https://docs.dask.org/en/stable/) and [`dask.array.map_overlap`](https://docs.dask.org/en/stable/generated/dask.array.map_overlap.html#dask.array.map_overlap) for parallelisation instead of `multiprocessing` and manual data wrangling
