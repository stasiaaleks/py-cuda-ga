from __future__ import annotations

import logging
from enum import Enum

from device.properties import GPUProperties, get_gpu_properties


logger = logging.getLogger(__name__)


class OccupancyLevel(Enum):
    # GPU occupancy quality levels

    VERY_LOW = "very_low"      # < 25%
    LOW = "low"                # 25-50%
    MODERATE = "moderate"      # 50-80%
    GOOD = "good"              # 80-100%
    OVERLOADED = "overloaded"  # > 100%

    @property
    def description(self) -> str:
        # Human-readable description of this occupancy level.
        return _OCCUPANCY_DESCRIPTIONS[self]

    @property
    def is_warning(self) -> bool:
        # Whether this level should trigger a warning.
        return self in (OccupancyLevel.VERY_LOW, OccupancyLevel.LOW, OccupancyLevel.OVERLOADED)


_OCCUPANCY_DESCRIPTIONS: dict[OccupancyLevel, str] = {
    OccupancyLevel.VERY_LOW: "GPU severely underutilized",
    OccupancyLevel.LOW: "GPU may be underutilized",
    OccupancyLevel.MODERATE: "acceptable performance",
    OccupancyLevel.GOOD: "efficient GPU utilization",
    OccupancyLevel.OVERLOADED: "threads exceed GPU capacity",
}


def calculate_occupancy(
    allocated_threads: int,
    total_gpu_threads: int,
) -> float:
    """
    Calculate GPU occupancy as a percentage.

    Parameters
    ----------
    allocated_threads : int
        Total threads allocated (blocks * threads_per_block).
    total_gpu_threads : int
        Maximum concurrent threads the GPU can run.

    Returns
    -------
    float
        Occupancy percentage [0, 100+].
        Values > 100 indicate threads exceed GPU capacity.

    Examples
    --------
    >>> occupancy = calculate_occupancy(8192, 24576)
    >>> print(f"Occupancy: {occupancy:.1f}%")
    """
    if total_gpu_threads == 0:
        return 0.0
    return (allocated_threads / total_gpu_threads) * 100


def estimate_occupancy_level(occupancy: float) -> OccupancyLevel:
    """
    Estimate quality level of GPU occupancy.

    Parameters
    ----------
    occupancy : float
        Occupancy percentage.

    Returns
    -------
    OccupancyLevel
        Quality rating enum value.

    Examples
    --------
    >>> level = estimate_occupancy_level(75.0)
    >>> print(level.value)  # "moderate"
    >>> print(level.description)  # "acceptable performance"
    """
    if occupancy < 25:
        return OccupancyLevel.VERY_LOW
    elif occupancy < 50:
        return OccupancyLevel.LOW
    elif occupancy < 80:
        return OccupancyLevel.MODERATE
    elif occupancy <= 100:
        return OccupancyLevel.GOOD
    else:
        return OccupancyLevel.OVERLOADED


def log_occupancy(occupancy: float) -> OccupancyLevel:
    """
    Log appropriate warning/info based on occupancy level.

    Parameters
    ----------
    occupancy : float
        Occupancy percentage.

    Returns
    -------
    OccupancyLevel
        The estimated occupancy level.
    """
    level = estimate_occupancy_level(occupancy)
    message = f"{level.value.replace('_', ' ').title()} GPU occupancy ({occupancy:.1f}%) - {level.description}"

    if level.is_warning:
        logger.warning(message)
    else:
        logger.info(message)

    return level


def analyze_config_occupancy(
    pop_size: int,
    threads_per_block: int,
    blocks_per_grid: int,
    props: GPUProperties | None = None,
) -> float:
    """
    Analyze occupancy of a kernel launch configuration.

    Parameters
    ----------
    pop_size : int
        Population size (problem size).
    threads_per_block : int
        Threads per block.
    blocks_per_grid : int
        Blocks per grid.
    props : GPUProperties | None, default None
        GPU properties. Queries current device if None.

    Returns
    -------
    float
        Occupancy percentage.

    Examples
    --------
    >>> occupancy = analyze_config_occupancy(
    ...     pop_size=10000,
    ...     threads_per_block=256,
    ...     blocks_per_grid=40,
    ... )
    """
    if props is None:
        props = get_gpu_properties()

    allocated_threads = blocks_per_grid * threads_per_block
    occupancy = calculate_occupancy(allocated_threads, props.total_gpu_threads)

    logger.info(f"GPU: {props.name}")
    logger.info(f"Population: {pop_size:,}")
    logger.info(f"Threads per block: {threads_per_block}")
    logger.info(f"Blocks per grid: {blocks_per_grid}")
    logger.info(f"Total threads: {allocated_threads:,}")
    logger.info(f"GPU capacity: {props.total_gpu_threads:,}")
    logger.info(f"Occupancy: {occupancy:.1f}%")

    return occupancy