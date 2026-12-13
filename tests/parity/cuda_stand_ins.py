"""CPU builds of the reference's two CUDA extensions, for use as test oracles.

`third_party/voxelization` and `third_party/fill_holes` are CUDA-only. Their kernels are
plain C++ apart from the CUDA qualifiers and the kernel launch statement, so this module
compiles the *upstream sources* for the CPU:

- a prelude defines `__device__`/`__global__` away, declares `blockIdx`/`blockDim`/`threadIdx`
  and `float3`, stubs the CUDA runtime headers and maps `torch::kCUDA` to the CPU;
- the one statement per file that is not C++ (`kernel<<<grid, block, 0, stream>>>(args);`) is
  rewritten into a loop that calls the kernel once per thread index.

Nothing else is changed, and the upstream files themselves are not touched: patched copies
are written to a build directory. `install()` registers the resulting `cudavoxelize` and
`fillhole_cpp` modules so that the reference's Python code imports them unmodified.
"""

import importlib
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BUILD = Path(__file__).resolve().parent / ".build"

PRELUDE = r"""
#include <torch/extension.h>
#include <torch/torch.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#define __device__
#define __global__
#define kCUDA kCPU
#define C10_CUDA_KERNEL_LAUNCH_CHECK()
#define C10_CUDA_CHECK(expr) (void)(expr)
using std::max;
using std::min;
struct CudaIndex { unsigned int x; };
static CudaIndex blockIdx{0}, blockDim{1}, threadIdx{0};
struct float3 { float x, y, z; };
namespace at { namespace cuda { inline int getCurrentCUDAStream() { return 0; } } }
inline int cudaStreamSynchronize(int) { return 0; }
"""

LAUNCH = re.compile(r"(\w+)<<<(.*?),(.*?),.*?>>>\((.*?)\);", re.DOTALL)


def _patch(source):
    source = re.sub(r'#include <(cuda_runtime\.h|ATen/cuda/CUDAContext\.h|c10/cuda/CUDAException\.h)>', "", source)
    source, count = LAUNCH.subn(
        r"for (unsigned int _thread = 0; _thread < (unsigned int)((\2) * (\3)); ++_thread) "
        r"{ blockIdx.x = _thread; \1(\4); }",
        source,
    )
    return source, count


def build():
    BUILD.mkdir(exist_ok=True)
    extensions = {
        "cudavoxelize": ("third_party/voxelization/src", ["voxel_kernel.cu", "voxel_cuda.cpp"]),
        "fillhole_cpp": ("third_party/fill_holes/src", ["fillhole_kernel.cu", "fillhole.cpp"]),
    }
    setup = ["from setuptools import setup", "from torch.utils.cpp_extension import BuildExtension, CppExtension", "ext = []"]
    for name, (folder, files) in extensions.items():
        sources = []
        for file in files:
            text, launches = _patch((REPO / folder / file).read_text(encoding="utf-8"))
            if file.endswith(".cu") and launches != 1:
                raise RuntimeError(f"expected one kernel launch in {file}, found {launches}")
            out = BUILD / f"{name}_{Path(file).stem}.cpp"
            out.write_text(PRELUDE + text, encoding="utf-8")
            sources.append(out.name)
        for header in (REPO / folder).glob("*.h"):
            (BUILD / header.name).write_text(header.read_text(encoding="utf-8"), encoding="utf-8")
        setup.append(f"ext.append(CppExtension({name!r}, {sources!r}, extra_compile_args=['-O2', '-std=c++20', '-ffp-contract=off', '-Wno-c++11-narrowing']))")
    setup.append("setup(name='cuda_stand_ins', ext_modules=ext, cmdclass={'build_ext': BuildExtension})")
    (BUILD / "setup.py").write_text("\n".join(setup), encoding="utf-8")
    subprocess.run([sys.executable, "setup.py", "-q", "build_ext", "--inplace"], cwd=BUILD, check=True)


def install():
    """Build if needed and make `cudavoxelize` and `fillhole_cpp` importable."""
    if not list(BUILD.glob("cudavoxelize*.so")) or not list(BUILD.glob("fillhole_cpp*.so")):
        build()
    if str(BUILD) not in sys.path:
        sys.path.insert(0, str(BUILD))
    import torch  # noqa: F401  (the extensions link against libtorch)

    return importlib.import_module("cudavoxelize"), importlib.import_module("fillhole_cpp")


if __name__ == "__main__":
    build()
    print(install())
