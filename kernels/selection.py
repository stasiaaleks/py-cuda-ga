from __future__ import annotations

from dataclasses import dataclass, field

from numba import cuda

from kernels.grid import GridConfig


type DeviceArray = cuda.devicearray.DeviceNDArray


@cuda.jit
def selection_gather_kernel(
    population,
    sorted_indices,
    elite,
    elite_size,
    gene_length,
):
    """
    Gather elite individuals from population based on sorted fitness indices.

    Each thread copies one elite individual from the source population
    to the elite buffer using pre-computed sorted indices.

    Parameters
    ----------
    population : DeviceArray
        Flattened population array [pop_size * gene_length].
    sorted_indices : DeviceArray
        Indices sorted by fitness (best first) [pop_size].
    elite : DeviceArray
        Output buffer for elite individuals [elite_size * gene_length].
    elite_size : int
        Number of elite individuals to select.
    gene_length : int
        Length of each individual's genome.

    Notes
    -----
    Grid: 1D with at least elite_size threads.

    Examples
    --------
    >>> import numpy as np
    >>> sorted_indices = np.argsort(fitness)[::-1].astype(np.int32)
    >>> d_sorted = cuda.to_device(sorted_indices)
    >>> blocks, threads = compute_grid_config(elite_size)
    >>> selection_gather_kernel[blocks, threads](
    ...     d_population, d_sorted, d_elite, elite_size, gene_length
    ... )
    """
    idx = cuda.grid(1)
    if idx < elite_size:
        src_idx = sorted_indices[idx]
        for j in range(gene_length):
            elite[idx * gene_length + j] = population[src_idx * gene_length + j]


@dataclass
class SelectionKernels:
    """
    High-level interface for selection kernel operations.

    Manages grid configuration and provides convenient methods
    for running selection kernels.

    Parameters
    ----------
    elite_size : int
        Number of elite individuals to select.
    gene_length : int
        Length of each individual's genome.
    threads_per_block : int, default 256
        Threads per block for kernel launch.

    Examples
    --------
    >>> selector = SelectionKernels(elite_size=50, gene_length=10)
    >>> selector.gather_elite(d_population, d_sorted_indices, d_elite)
    """

    elite_size: int
    gene_length: int
    threads_per_block: int = 256
    _grid_config: GridConfig | None = field(default=None, repr=False)

    @property
    def grid_config(self) -> GridConfig:
        # Get or compute grid configuration.
        if self._grid_config is None:
            self._grid_config = GridConfig.for_size(
                self.elite_size, self.threads_per_block
            )
        return self._grid_config

    # Execute elite selection kernel.
    def gather_elite(
        self,
        d_population: DeviceArray,
        d_sorted_indices: DeviceArray,
        d_elite: DeviceArray,
    ) -> None:
        config = self.grid_config
        selection_gather_kernel[config.blocks, config.threads](
            d_population,
            d_sorted_indices,
            d_elite,
            self.elite_size,
            self.gene_length,
        )


__all__ = [
    "selection_gather_kernel",
    "SelectionKernels",
]