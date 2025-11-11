This is a minimal working example of a failure of opcheck tests to properly handle pinned memory tensors.

System-specific information you may want to change to run this:
1. GPU architecture ("ARCH" in `setup.py`)
2. CUDA toolkit version (used to define the source for PyTorch in `pyproject.toml`; you should have `nvcc` installed, and this version should agree with `nvcc --version`)
3. The name of the shared library `.so` file produced by installation, which depends on your Python version, OS, etc. Copy this into the `torch.ops.load_library(...)` in `test.py` after installing.

Otherwise, install and run with `uv`:
```
uv sync
uv run test.py
```


