from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from numba import cuda

if TYPE_CHECKING:
    from numpy.typing import DTypeLike, NDArray


type DeviceArray = cuda.devicearray.DeviceNDArray
type PinnedArray = NDArray[Any]
type Shape = tuple[int, ...] | int


def pinned_array(shape: Shape, dtype: DTypeLike = np.float64) -> PinnedArray:
    """
    Allocate a pinned (page-locked) host array for fast GPU transfers.

    Pinned memory enables DMA transfers between host and device,
    significantly improving transfer bandwidth (typically 2-3x faster).

    Parameters
    ----------
    shape : tuple[int, ...] | int
        Array shape. Use int for 1D, tuple for ND.
    dtype : DTypeLike, default np.float64
        NumPy dtype for the array.

    Returns
    -------
    PinnedArray
        Pinned NumPy array on host.

    Examples
    --------
    >>> h_population = pinned_array((1000, 10), dtype=np.float32)
    >>> h_fitnesses = pinned_array(1000, dtype=np.float64)
    """
    return cuda.pinned_array(shape, dtype=dtype)


def device_array(shape: Shape, dtype: DTypeLike = np.float64) -> DeviceArray:
    """
    Allocate a device (GPU) array.

    Parameters
    ----------
    shape : tuple[int, ...] | int
        Array shape. Use int for 1D, tuple for ND.
    dtype : DTypeLike, default np.float64
        NumPy dtype for the array.

    Returns
    -------
    DeviceArray
        Device array on GPU.

    Examples
    --------
    >>> d_population = device_array((1000, 10), dtype=np.float32)
    >>> d_fitnesses = device_array(1000, dtype=np.float64)
    """
    return cuda.device_array(shape, dtype=dtype)


@dataclass
class PinnedDevicePair:
    """
    A paired pinned host array and device array for efficient transfers.

    Manages a matched pair of arrays for bidirectional data transfer.
    Provides methods for copying data between host and device.

    Parameters
    ----------
    name : str
        Identifier for this buffer pair.
    shape : tuple[int, ...] | int
        Array shape.
    dtype : DTypeLike
        NumPy dtype.

    Attributes
    ----------
    host : PinnedArray
        Pinned host array.
    device : DeviceArray
        Device array.

    Examples
    --------
    >>> population_buf = PinnedDevicePair.create(
    ...     "population", shape=(1000, 10), dtype=np.float32
    ... )
    >>> population_buf.host[:] = initial_population
    >>> population_buf.to_device()
    >>> # ... kernel operations ...
    >>> population_buf.to_host()
    >>> result = population_buf.host.copy()
    """

    name: str
    shape: Shape
    dtype: DTypeLike
    host: PinnedArray = field(repr=False)
    device: DeviceArray = field(repr=False)

    @classmethod
    def create(
        cls,
        name: str,
        shape: Shape,
        dtype: DTypeLike = np.float64,
    ) -> PinnedDevicePair:
        """
        Create a new pinned-device array pair.

        Parameters
        ----------
        name : str
            Identifier for this buffer pair.
        shape : tuple[int, ...] | int
            Array shape.
        dtype : DTypeLike, default np.float64
            NumPy dtype.

        Returns
        -------
        PinnedDevicePair
            Initialized buffer pair.
        """
        return cls(
            name=name,
            shape=shape,
            dtype=dtype,
            host=pinned_array(shape, dtype),
            device=device_array(shape, dtype),
        )

    # Copy data from pinned host array to device.
    def to_device(self) -> None:
        self.device.copy_to_device(self.host)

    # Copy data from device array to pinned host.
    def to_host(self) -> None:
        self.device.copy_to_host(self.host)

    @property
    def flat_size(self) -> int:
        # Total number of elements (product of all dimensions).
        if isinstance(self.shape, int):
            return self.shape
        return int(np.prod(self.shape))


@dataclass
class GAMemoryManager:
    """
    Manages all GPU memory allocations for a genetic algorithm.

    Handles allocation and lifecycle of:
    - Population arrays (genes)
    - Fitness arrays
    - Elite/offspring buffers
    - Index arrays for selection

    Parameters
    ----------
    population_size : int
        Number of individuals.
    gene_length : int
        Length of each individual's genome.
    elite_size : int | None, default None
        Number of elite individuals to preserve. Defaults to population_size // 2.
    dtype : DTypeLike, default np.float64
        Data type for population.
    fitness_dtype : DTypeLike, default np.float64
        Data type for fitness values.

    Attributes
    ----------
    population : PinnedDevicePair | None
        Population buffer (created by allocate()).
    fitness : PinnedDevicePair | None
        Fitness buffer.
    elite : PinnedDevicePair | None
        Elite individuals buffer.
    offspring : PinnedDevicePair | None
        Offspring buffer.
    sorted_indices : PinnedDevicePair | None
        Selection indices buffer.

    Examples
    --------
    >>> mem = GAMemoryManager(
    ...     population_size=1000,
    ...     gene_length=20,
    ...     elite_size=500,
    ... )
    >>> mem.allocate()
    >>> mem.population.to_device()
    >>> mem.fitness.to_host()
    """

    population_size: int
    gene_length: int
    elite_size: int | None = None
    dtype: DTypeLike = np.float64
    fitness_dtype: DTypeLike = np.float64

    # Allocated buffers (created by allocate())
    population: PinnedDevicePair | None = field(default=None, repr=False)
    fitness: PinnedDevicePair | None = field(default=None, repr=False)
    elite: PinnedDevicePair | None = field(default=None, repr=False)
    offspring: PinnedDevicePair | None = field(default=None, repr=False)
    sorted_indices: PinnedDevicePair | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.elite_size is None:
            self.elite_size = self.population_size // 2

    @property
    def num_offspring(self) -> int:
        # Number of offspring to generate (population_size - elite_size).
        assert self.elite_size is not None
        return self.population_size - self.elite_size

    def allocate(self) -> GAMemoryManager:
        """
        Allocate all GPU memory buffers.

        Returns
        -------
        GAMemoryManager
            Self for method chaining.
        """
        assert self.elite_size is not None
        pop_flat_size = self.population_size * self.gene_length
        elite_flat_size = self.elite_size * self.gene_length
        offspring_flat_size = self.num_offspring * self.gene_length

        self.population = PinnedDevicePair.create(
            "population", pop_flat_size, self.dtype
        )
        self.fitness = PinnedDevicePair.create(
            "fitness", self.population_size, self.fitness_dtype
        )
        self.elite = PinnedDevicePair.create("elite", elite_flat_size, self.dtype)
        self.offspring = PinnedDevicePair.create(
            "offspring", offspring_flat_size, self.dtype
        )
        self.sorted_indices = PinnedDevicePair.create(
            "sorted_indices", self.population_size, np.int32
        )

        return self

    def get_buffers_info(self) -> dict[str, dict[str, Any]]:
        """
        Get information about allocated buffers.

        Returns
        -------
        dict[str, dict[str, Any]]
            Dictionary with buffer names and their properties.
        """
        buffers: dict[str, dict[str, Any]] = {}
        for name in ["population", "fitness", "elite", "offspring", "sorted_indices"]:
            buf: PinnedDevicePair | None = getattr(self, name)
            if buf is not None:
                buffers[name] = {
                    "shape": buf.shape,
                    "dtype": str(buf.dtype),
                    "size_bytes": buf.flat_size * np.dtype(buf.dtype).itemsize,
                }
        return buffers

    @property
    def total_device_memory(self) -> int:
        # Total device memory allocated in bytes.
        total = 0
        for name in ["population", "fitness", "elite", "offspring", "sorted_indices"]:
            buf: PinnedDevicePair | None = getattr(self, name)
            if buf is not None:
                total += buf.flat_size * np.dtype(buf.dtype).itemsize
        return total
