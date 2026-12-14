# `cuda.pathfinder`: Utilities for locating CUDA components

`cuda.pathfinder` finds the CUDA components installed on a machine, wherever
they came from: NVIDIA wheels, conda packages, or a system-wide CUDA Toolkit.
It is pure Python, has no dependencies, and works on Linux and Windows.

It locates dynamic libraries (and loads them), header directories, binary
utilities such as `nvcc`, static libraries and bitcode libraries.

```python
from cuda import pathfinder

cudart = pathfinder.load_nvidia_dynamic_lib("cudart")
print(cudart.abs_path, cudart.found_via)

include_dir = pathfinder.find_nvidia_header_directory("cudart")
nvcc = pathfinder.find_nvidia_binary_utility("nvcc")
```

See [the documentation](https://nvidia.github.io/cuda-python/cuda-pathfinder/latest/)
for the full API.

## Installing

```console
$ pip install cuda-pathfinder
```

See the [Installation page](https://nvidia.github.io/cuda-python/cuda-pathfinder/latest/install.html)
for conda and source installs.

## Developing

This subpackage follows the practices described in the repository's
[CONTRIBUTING.md](https://github.com/NVIDIA/cuda-python/blob/main/CONTRIBUTING.md).
[AGENTS.md](./AGENTS.md) describes the package layout and the editing rules.

## Testing

From this directory:

* `pixi run test` runs the tests in the default environment
* `python -m pytest tests/` runs them against an editable install
