from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cupy as cp


logger = logging.getLogger(__name__)


# Default fallback for unknown compute capabilities
DEFAULT_MAX_THREADS_PER_SM = 2048

# Registry of max threads per SM by compute capability.
# Reference: https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capabilities
_COMPUTE_CAPABILITY_REGISTRY: dict[tuple[int, int], int] = {
    # (major, minor): max_threads_per_sm
    (7, 0): 2048,  # Volta (V100)
    (7, 5): 1024,  # Turing (RTX 20xx, GTX 16xx)
    (8, 0): 2048,  # Ampere (A100)
    (8, 6): 1536,  # Ampere (RTX 30xx, RTX A series)
    (8, 9): 1536,  # Ada Lovelace (RTX 40xx)
    (9, 0): 2048,  # Hopper (H100)
}


def register_compute_capability(
    major: int,
    minor: int,
    max_threads_per_sm: int,
) -> None:
    """
    Register max threads per SM for a compute capability.

    Use this to add support for GPUs not in the built-in registry.

    Parameters
    ----------
    major : int
        Compute capability major version.
    minor : int
        Compute capability minor version.
    max_threads_per_sm : int
        Maximum resident threads per SM.

    Examples
    --------
    >>> # Add support for a hypothetical SM 10.0
    >>> register_compute_capability(10, 0, 2048)
    """
    _COMPUTE_CAPABILITY_REGISTRY[(major, minor)] = max_threads_per_sm


def get_max_threads_per_sm(major: int, minor: int) -> int:
    """
    Get max threads per SM for a compute capability from the registry.

    Parameters
    ----------
    major : int
        Compute capability major version.
    minor : int
        Compute capability minor version.

    Returns
    -------
    int
        Maximum resident threads per SM. Returns DEFAULT_MAX_THREADS_PER_SM
        if the compute capability is not in the registry.

    Notes
    -----
    If your GPU's compute capability is not supported, you can either:

    1. Pass `max_threads_per_sm` to `get_gpu_properties()` (recommended):
       >>> props = get_gpu_properties(max_threads_per_sm=2048)

    2. Use `register_compute_capability()` for global registration:
       >>> register_compute_capability(10, 0, 2048)

    Find your GPU's specs at:
    https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capabilities
    """
    cc = (major, minor)
    if cc in _COMPUTE_CAPABILITY_REGISTRY:
        return _COMPUTE_CAPABILITY_REGISTRY[cc]

    logger.warning(
        f"Unknown compute capability {major}.{minor}. "
        f"Using default max_threads_per_sm={DEFAULT_MAX_THREADS_PER_SM}. "
        f"Pass max_threads_per_sm to get_gpu_properties() to override."
    )
    return DEFAULT_MAX_THREADS_PER_SM


@dataclass(slots=True)
class GPUProperties:
    """
    CUDA GPU device properties.

    Parameters
    ----------
    name : str
        Device name.
    major : int
        Compute capability major version.
    minor : int
        Compute capability minor version.
    multiprocessor_count : int
        Number of streaming multiprocessors (SMs).
    max_threads_per_block : int
        Maximum threads per block.
    warp_size : int
        Threads per warp (typically 32).
    total_global_mem : int
        Total global memory in bytes.
    shared_mem_per_block : int
        Shared memory per block in bytes.
    regs_per_block : int
        Registers per block.
    max_threads_dim : tuple[int, int, int]
        Maximum block dimensions (x, y, z).
    max_grid_size : tuple[int, int, int]
        Maximum grid dimensions (x, y, z).
    clock_rate : int
        GPU clock rate in kHz.
    memory_clock_rate : int
        Memory clock rate in kHz.
    memory_bus_width : int
        Memory bus width in bits.
    l2_cache_size : int
        L2 cache size in bytes.
    concurrent_kernels : bool
        Whether concurrent kernel execution is supported.
    ecc_enabled : bool
        Whether ECC memory is enabled.
    integrated : bool
        Whether GPU is integrated (shares memory with CPU).
    can_map_host_memory : bool
        Whether host memory mapping is supported.
    max_threads_per_sm_override : int | None
        Override for max threads per SM. If provided, uses this value
        instead of looking up from the compute capability registry.

    Examples
    --------
    >>> props = get_gpu_properties()
    >>> print(f"GPU: {props.name}, SM count: {props.multiprocessor_count}")

    >>> # For unsupported compute capabilities, pass override:
    >>> props = get_gpu_properties(max_threads_per_sm=2048)
    """

    name: str
    major: int
    minor: int
    multiprocessor_count: int
    max_threads_per_block: int
    warp_size: int
    total_global_mem: int
    shared_mem_per_block: int
    regs_per_block: int
    max_threads_dim: tuple[int, int, int]
    max_grid_size: tuple[int, int, int]
    clock_rate: int
    memory_clock_rate: int
    memory_bus_width: int
    l2_cache_size: int
    concurrent_kernels: bool
    ecc_enabled: bool
    integrated: bool
    can_map_host_memory: bool
    max_threads_per_sm_override: int | None = field(default=None, repr=False)

    @property
    def compute_capability(self) -> tuple[int, int]:
        # Compute capability as (major, minor) tuple.
        return (self.major, self.minor)

    @property
    def max_threads_per_sm(self) -> int:
        # Maximum resident threads per SM for this compute capability.
        if self.max_threads_per_sm_override is not None:
            return self.max_threads_per_sm_override
        return get_max_threads_per_sm(self.major, self.minor)

    @property
    def total_gpu_threads(self) -> int:
        # Maximum total concurrent threads across all SMs.
        return self.multiprocessor_count * self.max_threads_per_sm

    @property
    def total_global_mem_gb(self) -> float:
        # Total global memory in GB.
        return self.total_global_mem / (1024**3)

    @property
    def shared_mem_per_block_kb(self) -> float:
        # Shared memory per block in KB.
        return self.shared_mem_per_block / 1024

    @property
    def l2_cache_size_kb(self) -> float:
        # L2 cache size in KB.
        return self.l2_cache_size / 1024

    @property
    def clock_rate_mhz(self) -> float:
        # GPU clock rate in MHz.
        return self.clock_rate / 1000

    @property
    def memory_clock_rate_mhz(self) -> float:
        # Memory clock rate in MHz.
        return self.memory_clock_rate / 1000


def get_gpu_properties(
    device_id: int | None = None,
    max_threads_per_sm: int | None = None,
) -> GPUProperties:
    """
    Get properties of a CUDA GPU device.

    Parameters
    ----------
    device_id : int | None, default None
        Device ID to query. Uses current device if None.
    max_threads_per_sm : int | None, default None
        Override max threads per SM. Use this if your GPU's compute
        capability is not in the built-in registry.

    Returns
    -------
    GPUProperties
        Device properties dataclass.

    Examples
    --------
    >>> props = get_gpu_properties()
    >>> print(f"GPU: {props.name}")
    >>> print(f"Compute: {props.major}.{props.minor}")
    >>> print(f"Memory: {props.total_global_mem_gb:.1f} GB")

    >>> # For unsupported GPUs, provide max_threads_per_sm:
    >>> props = get_gpu_properties(max_threads_per_sm=2048)
    """
    if device_id is None:
        device_id = cp.cuda.Device().id
    raw = cp.cuda.runtime.getDeviceProperties(device_id)

    return GPUProperties(
        name=raw["name"].decode("utf-8"),
        major=raw["major"],
        minor=raw["minor"],
        multiprocessor_count=raw["multiProcessorCount"],
        max_threads_per_block=raw["maxThreadsPerBlock"],
        warp_size=raw["warpSize"],
        total_global_mem=raw["totalGlobalMem"],
        shared_mem_per_block=raw["sharedMemPerBlock"],
        regs_per_block=raw["regsPerBlock"],
        max_threads_dim=tuple(raw["maxThreadsDim"]),
        max_grid_size=tuple(raw["maxGridSize"]),
        clock_rate=raw["clockRate"],
        memory_clock_rate=raw["memoryClockRate"],
        memory_bus_width=raw["memoryBusWidth"],
        l2_cache_size=raw["l2CacheSize"],
        concurrent_kernels=bool(raw["concurrentKernels"]),
        ecc_enabled=bool(raw["ECCEnabled"]),
        integrated=bool(raw["integrated"]),
        can_map_host_memory=bool(raw["canMapHostMemory"]),
        max_threads_per_sm_override=max_threads_per_sm,
    )


def print_gpu_info(props: GPUProperties | None = None) -> None:
    """
    Print detailed GPU device information.

    Parameters
    ----------
    props : GPUProperties | None, default None
        GPU properties to print. Queries current device if None.
    """
    if props is None:
        props = get_gpu_properties()

    info_items = [
        ("Device Name", props.name),
        ("Compute Capability", f"{props.major}.{props.minor}"),
        ("Total Global Memory", f"{props.total_global_mem_gb:.2f} GB"),
        ("Shared Memory Per Block", f"{props.shared_mem_per_block_kb:.2f} KB"),
        ("Registers Per Block", props.regs_per_block),
        ("Warp Size", props.warp_size),
        ("Max Threads Per Block", props.max_threads_per_block),
        ("Max Threads Per SM", props.max_threads_per_sm),
        ("Total GPU Threads", f"{props.total_gpu_threads:,}"),
        (
            "Max Block Dimensions",
            f"({props.max_threads_dim[0]}, {props.max_threads_dim[1]}, {props.max_threads_dim[2]})",
        ),
        (
            "Max Grid Dimensions",
            f"({props.max_grid_size[0]}, {props.max_grid_size[1]}, {props.max_grid_size[2]})",
        ),
        ("Clock Rate", f"{props.clock_rate_mhz:.2f} MHz"),
        ("Memory Clock Rate", f"{props.memory_clock_rate_mhz:.2f} MHz"),
        ("Memory Bus Width", f"{props.memory_bus_width} bits"),
        ("L2 Cache Size", f"{props.l2_cache_size_kb:.2f} KB"),
        ("Multiprocessor Count", props.multiprocessor_count),
        ("Concurrent Kernels", "Yes" if props.concurrent_kernels else "No"),
        ("ECC Enabled", "Yes" if props.ecc_enabled else "No"),
        ("Integrated", "Yes" if props.integrated else "No"),
        ("Can Map Host Memory", "Yes" if props.can_map_host_memory else "No"),
    ]

    logger.info("GPU DEVICE PROPERTIES")
    logger.info("=" * 60)
    for name, value in info_items:
        logger.info(f"{name:.<40} {value}")
    logger.info("=" * 60)
