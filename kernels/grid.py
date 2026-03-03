from __future__ import annotations

from dataclasses import dataclass


type GridDim1D = tuple[int, int]  # (blocks, threads)
type GridDim2D = tuple[tuple[int, int], tuple[int, int]]  # (grid_dim, block_dim)
type BlockDim2D = tuple[int, int]  # (x, y)


@dataclass(slots=True)
class GridConfig:
    """
    CUDA grid configuration for kernel launches.

    Encapsulates threads_per_block and blocks_per_grid for 1D kernels.
    Provides convenient tuple unpacking for kernel launch syntax.

    Parameters
    ----------
    threads_per_block : int
        Number of threads per block (typically 128-512).
    blocks_per_grid : int
        Number of blocks in the grid.

    Attributes
    ----------
    total_threads : int
        Total threads that will be launched.
    threads : int
        Alias for threads_per_block.
    blocks : int
        Alias for blocks_per_grid.

    Examples
    --------
    >>> config = GridConfig.for_size(1000)
    >>> my_kernel[config.blocks, config.threads](...)
    >>> # Or using tuple unpacking:
    >>> blocks, threads = config.as_tuple()
    """

    threads_per_block: int
    blocks_per_grid: int

    @property
    def total_threads(self) -> int:
        # Total number of threads that will be launched.
        return self.threads_per_block * self.blocks_per_grid

    @property
    def threads(self) -> int:
        # Alias for threads_per_block (for kernel launch syntax).
        return self.threads_per_block

    @property
    def blocks(self) -> int:
        # Alias for blocks_per_grid (for kernel launch syntax).
        return self.blocks_per_grid

    # Return (blocks_per_grid, threads_per_block) tuple for kernel launch.
    def as_tuple(self) -> GridDim1D:
        return (self.blocks_per_grid, self.threads_per_block)

    @classmethod
    def for_size(
        cls,
        size: int,
        threads_per_block: int = 256,
        max_blocks: int | None = None,
    ) -> GridConfig:
        """
        Compute grid configuration for a given problem size.

        Parameters
        ----------
        size : int
            Number of elements to process (e.g., population size).
        threads_per_block : int, default 256
            Threads per block.
        max_blocks : int | None, default None
            Maximum blocks to use. None means unlimited.

        Returns
        -------
        GridConfig
            Configuration with computed blocks_per_grid.
        """
        blocks = (size + threads_per_block - 1) // threads_per_block
        if max_blocks is not None:
            blocks = min(blocks, max_blocks)
        return cls(threads_per_block=threads_per_block, blocks_per_grid=blocks)


def compute_grid_config(
    size: int,
    threads_per_block: int = 256,
    max_blocks: int | None = None,
) -> GridDim1D:
    """
    Compute CUDA grid configuration for a 1D kernel.

    Standard pattern for dividing work across GPU threads where
    each thread processes one element.

    Parameters
    ----------
    size : int
        Number of elements to process (e.g., population_size).
    threads_per_block : int, default 256
        Threads per block. 256 is good for most GPUs.
    max_blocks : int | None, default None
        Optional maximum number of blocks.

    Returns
    -------
    GridDim1D
        Tuple of (blocks_per_grid, threads_per_block) for kernel launch.

    Examples
    --------
    >>> blocks, threads = compute_grid_config(population_size)
    >>> fitness_kernel[blocks, threads](d_population, d_fitness, pop_size)
    """
    config = GridConfig.for_size(size, threads_per_block, max_blocks)
    return config.as_tuple()


def compute_2d_grid_config(
    rows: int,
    cols: int,
    block_dim: BlockDim2D = (16, 16),
) -> GridDim2D:
    """
    Compute CUDA grid configuration for a 2D kernel.

    Useful for matrix operations or 2D population layouts.

    Parameters
    ----------
    rows : int
        Number of rows.
    cols : int
        Number of columns.
    block_dim : BlockDim2D, default (16, 16)
        Block dimensions (16x16 = 256 threads).

    Returns
    -------
    GridDim2D
        Tuple of (grid_dim, block_dim) for kernel launch.

    Examples
    --------
    >>> grid, block = compute_2d_grid_config(pop_size, gene_length)
    >>> kernel_2d[grid, block](d_population, pop_size, gene_length)
    """
    bx, by = block_dim
    gx = (cols + bx - 1) // bx
    gy = (rows + by - 1) // by
    return ((gx, gy), block_dim)
