from __future__ import annotations

import logging
from dataclasses import dataclass

from device.properties import GPUProperties, get_gpu_properties
from device.occupancy import calculate_occupancy, log_occupancy


logger = logging.getLogger(__name__)


@dataclass(slots=True)
class KernelConfig:
    """
    Recommended kernel launch configuration.

    Parameters
    ----------
    threads_per_block : int
        Threads per block.
    blocks_per_grid : int
        Blocks per grid.
    total_threads : int
        Total threads launched.
    occupancy : float
        Estimated GPU occupancy percentage.
    """

    threads_per_block: int
    blocks_per_grid: int
    total_threads: int
    occupancy: float

    def as_tuple(self) -> tuple[int, int]:
        # Return (blocks_per_grid, threads_per_block) for kernel launch.
        return (self.blocks_per_grid, self.threads_per_block)


def calculate_threads_per_block(
    problem_size: int,
    warp_size: int,
    max_threads_per_block: int,
) -> int:
    """
    Calculate optimal threads per block for a given problem size.

    Parameters
    ----------
    problem_size : int
        Number of elements to process (e.g., population size).
    warp_size : int
        GPU warp size (typically 32).
    max_threads_per_block : int
        Maximum threads per block for the device.

    Returns
    -------
    int
        Recommended threads per block (multiple of warp_size).
    """
    MIN_SIZE = 256
    MAX_SIZE = 10000

    if problem_size < MIN_SIZE:
        # Round up to nearest warp
        return ((problem_size + warp_size - 1) // warp_size) * warp_size
    elif problem_size >= MAX_SIZE:
        # Large problems: use 512 or max
        return min(512, max_threads_per_block)
    else:
        # Medium problems: use 256
        return 256


def calculate_blocks_per_grid(
    problem_size: int,
    threads_per_block: int,
    max_blocks: int | None = None,
) -> int:
    """
    Calculate blocks per grid for a given problem size.

    Parameters
    ----------
    problem_size : int
        Number of elements to process.
    threads_per_block : int
        Threads per block.
    max_blocks : int | None, default None
        Maximum blocks to use. None means no limit.

    Returns
    -------
    int
        Blocks per grid.
    """
    blocks = (problem_size + threads_per_block - 1) // threads_per_block
    if max_blocks is not None:
        blocks = min(blocks, max_blocks)
    return blocks


def calculate_optimal_config(
    problem_size: int,
    props: GPUProperties | None = None,
    verbose: bool = False,
) -> KernelConfig:
    """
    Calculate optimal kernel launch configuration.

    Parameters
    ----------
    problem_size : int
        Number of elements to process (e.g., population size).
    props : GPUProperties | None, default None
        GPU properties. Queries current device if None.
    verbose : bool, default False
        Whether to log configuration details.

    Returns
    -------
    KernelConfig
        Recommended kernel configuration.

    Examples
    --------
    >>> config = calculate_optimal_config(10000)
    >>> kernel[config.blocks_per_grid, config.threads_per_block](...)
    >>> # Or using tuple unpacking:
    >>> blocks, threads = config.as_tuple()
    """
    if props is None:
        props = get_gpu_properties()

    threads_per_block = calculate_threads_per_block(
        problem_size,
        props.warp_size,
        props.max_threads_per_block,
    )

    blocks_per_grid = calculate_blocks_per_grid(
        problem_size,
        threads_per_block,
        max_blocks=props.max_threads_per_sm,  # Limit to reasonable value
    )

    total_threads = blocks_per_grid * threads_per_block
    occupancy = calculate_occupancy(total_threads, props.total_gpu_threads)

    config = KernelConfig(
        threads_per_block=threads_per_block,
        blocks_per_grid=blocks_per_grid,
        total_threads=total_threads,
        occupancy=occupancy,
    )

    if verbose:
        logger.info("KERNEL CONFIGURATION")
        logger.info("=" * 60)
        logger.info(f"GPU: {props.name}")
        logger.info(f"Compute Capability: {props.major}.{props.minor}")
        logger.info(f"Problem size: {problem_size:,}")
        logger.info(f"Threads per block: {threads_per_block}")
        logger.info(f"Blocks per grid: {blocks_per_grid}")
        logger.info(f"Total threads: {total_threads:,}")
        logger.info(f"GPU capacity: {props.total_gpu_threads:,}")
        logger.info(f"Occupancy: {occupancy:.1f}%")
        logger.info(f"Active warps per block: {threads_per_block // props.warp_size}")
        log_occupancy(occupancy)
        logger.info("=" * 60)

    return config


def calculate_optimal_population_size(
    props: GPUProperties | None = None,
    target_occupancy: float = 75.0,
    alignment: int = 256,
) -> int:
    """
    Calculate optimal population size for target GPU occupancy.

    Parameters
    ----------
    props : GPUProperties | None, default None
        GPU properties. Queries current device if None.
    target_occupancy : float, default 75.0
        Target occupancy percentage [0, 100].
    alignment : int, default 256
        Align result to this multiple for optimal memory access.

    Returns
    -------
    int
        Recommended population size.

    Examples
    --------
    >>> pop_size = calculate_optimal_population_size(target_occupancy=80.0)
    >>> print(f"Recommended population: {pop_size:,}")
    """
    if props is None:
        props = get_gpu_properties()

    # Calculate threads needed for target occupancy
    target_threads = int(props.total_gpu_threads * (target_occupancy / 100))

    # Align to specified boundary
    aligned = ((target_threads + alignment - 1) // alignment) * alignment

    return aligned