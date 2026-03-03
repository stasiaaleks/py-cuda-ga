# cuda-ga

GPU-accelerated Genetic Algorithm kernels using NVIDIA CUDA via Numba JIT compilation.

Provides reusable CUDA kernels and high-level wrappers for core GA operations: selection, crossover, mutation, population management, memory allocation, and grid configuration. The fitness function is user-defined — write a custom `@cuda.jit` kernel for your problem and plug it into the library's memory and execution infrastructure.

## Prerequisites

### Hardware

- NVIDIA GPU with Compute Capability 7.0+ (Volta or newer)
- Sufficient VRAM for population arrays (typically 1-4 GB)

### CUDA Toolkit

The CUDA toolkit must be installed and visible to the system. Required components:

- **NVIDIA GPU Driver** — must match or exceed the CUDA toolkit version. Verify with `nvidia-smi`.
- **CUDA Toolkit** (>= 12.0) — provides `nvcc`, runtime libraries (`libcudart`), and `libNVVM`. Install from [developer.nvidia.com/cuda-toolkit](https://developer.nvidia.com/cuda-toolkit) or via your package manager.
- **libNVVM** (`libnvvm.so` / `nvvm64.dll`) — ships with the CUDA toolkit; Numba requires it for kernel compilation. If Numba reports `libNVVM cannot be found`, ensure `CUDA_HOME` or `NUMBAPRO_NVVM` points to the toolkit installation.

Verify the installation:

```bash
nvidia-smi # driver + GPU info
nvcc --version # toolkit version
python -c "from numba import cuda; print(cuda is_available())"
```

### Python

- Python 3.12+
- Install library dependencies: `pip install -r requirements.txt`

Core dependencies: `numba >= 0.60`, `numpy >= 1.24`, `cuda-python >= 12.0`, `scipy >= 1.11`.

## Modules

#### `kernels/` — GA kernel operations

#### `device/` — GPU configuration and properties

#### `statistics/` — Experiment analysis

Paired GPU-vs-CPU comparison: n repeated runs, then statistical tests (Wilcoxon for fitness, paired t-test for time, bootstrap CI for speedup).

1. Define a run function: `(config, gpu_enabled, seed) -> RunResult`
2. Pick a metric: `MaximizationMetric` or `MinimizationMetric`
3. Call `run_full_analysis(config, run_func, metric)` — returns `StatisticalResults` with p-values, speedup factor, and 95% CI

#### `artifacts/` — Usage demos

Standalone scripts that reproduce the project's benchmark experiments using the library API:

- `artifacts/xor_perceptron/demo.py` — XOR perceptron GA (full GPU pipeline via high-level wrappers)
- `artifacts/xor_perceptron/analysis.py` — paired statistical analysis (30 runs, maximization)
- `artifacts/tsp/demo.py` — Traveling Salesman Problem GA (GPU fitness + mutation, CPU crossover for permutation validity)
- `artifacts/tsp/analysis.py` — paired statistical analysis (30 runs, minimization)

Run from the `core-lib/` directory:

```bash
python -m artifacts.xor_perceptron.demo
python -m artifacts.xor_perceptron.analysis
python -m artifacts.tsp.demo
python -m artifacts.tsp.analysis
```

## License

TODO: add license
