from __future__ import annotations

from dataclasses import dataclass, field

from numba import cuda
from numba.cuda.random import xoroshiro128p_uniform_float32

from kernels.grid import GridConfig


type DeviceArray = cuda.devicearray.DeviceNDArray
type RNGStates = cuda.devicearray.DeviceNDArray


@cuda.jit
def merge_population_kernel(
    elite,
    offspring,
    population,
    elite_size,
    num_offspring,
    gene_length,
):
    """
    Merge elite and offspring into a new population.

    Creates the next generation by combining:
    - Elite individuals (preserved from previous generation)
    - Offspring (created through crossover/mutation)

    Parameters
    ----------
    elite : DeviceArray
        Flattened elite array [elite_size * gene_length].
    offspring : DeviceArray
        Flattened offspring array [num_offspring * gene_length].
    population : DeviceArray
        Output population [pop_size * gene_length].
    elite_size : int
        Number of elite individuals.
    num_offspring : int
        Number of offspring.
    gene_length : int
        Length of each individual's genome.

    Notes
    -----
    Grid: 1D with at least (elite_size + num_offspring) threads.

    Examples
    --------
    >>> pop_size = elite_size + num_offspring
    >>> blocks, threads = compute_grid_config(pop_size)
    >>> merge_population_kernel[blocks, threads](
    ...     d_elite, d_offspring, d_population,
    ...     elite_size, num_offspring, gene_length
    ... )
    """
    idx = cuda.grid(1)
    total = elite_size + num_offspring

    if idx < total:
        if idx < elite_size:
            # Copy from elite
            for j in range(gene_length):
                population[idx * gene_length + j] = elite[idx * gene_length + j]
        else:
            # Copy from offspring
            o_idx = idx - elite_size
            for j in range(gene_length):
                population[idx * gene_length + j] = offspring[o_idx * gene_length + j]


@cuda.jit
def init_population_uniform_kernel(
    population,
    rng_states,
    pop_size,
    gene_length,
    low,
    high,
):
    """
    Initialize population with uniform random values.

    Each gene is initialized to a random value in [low, high).

    Parameters
    ----------
    population : DeviceArray
        Output population [pop_size * gene_length].
    rng_states : RNGStates
        Xoroshiro128p RNG states [pop_size].
    pop_size : int
        Population size.
    gene_length : int
        Length of each individual's genome.
    low : float
        Lower bound of uniform distribution.
    high : float
        Upper bound of uniform distribution.

    Notes
    -----
    Grid: 1D with at least pop_size threads.
    """
    idx = cuda.grid(1)
    if idx < pop_size:
        base = idx * gene_length
        range_val = high - low
        for j in range(gene_length):
            rand_val = xoroshiro128p_uniform_float32(rng_states, idx)
            population[base + j] = low + rand_val * range_val


@cuda.jit
def copy_population_kernel(
    src,
    dst,
    pop_size,
    gene_length,
):
    """
    Copy entire population from source to destination.

    Parameters
    ----------
    src : DeviceArray
        Source population [pop_size * gene_length].
    dst : DeviceArray
        Destination population [pop_size * gene_length].
    pop_size : int
        Population size.
    gene_length : int
        Length of each individual's genome.

    Notes
    -----
    Grid: 1D with at least pop_size threads.
    """
    idx = cuda.grid(1)
    if idx < pop_size:
        base = idx * gene_length
        for j in range(gene_length):
            dst[base + j] = src[base + j]


@cuda.jit
def replace_worst_kernel(
    population,
    fitnesses,
    new_individuals,
    new_fitnesses,
    pop_size,
    gene_length,
    num_replacements,
    maximize,
):
    """
    Replace worst individuals with new ones (steady-state GA).

    Parameters
    ----------
    population : DeviceArray
        Population array [pop_size * gene_length].
    fitnesses : DeviceArray
        Fitness array [pop_size].
    new_individuals : DeviceArray
        New individuals to insert [num_replacements * gene_length].
    new_fitnesses : DeviceArray
        Fitness of new individuals [num_replacements].
    pop_size : int
        Population size.
    gene_length : int
        Genome length.
    num_replacements : int
        Number of worst individuals to replace.
    maximize : bool
        True if maximizing fitness, False if minimizing.

    Notes
    -----
    Grid: 1D with at least num_replacements threads.
    This kernel assumes population is NOT sorted by fitness.
    For sorted populations, use direct indexing instead.
    """
    idx = cuda.grid(1)
    if idx < num_replacements:
        # Find the idx-th worst individual
        # This is a simple O(n) scan - for large populations, sorting is better
        worst_idx = 0
        for _ in range(idx + 1):
            worst_val = fitnesses[0]
            worst_idx = 0
            for i in range(1, pop_size):
                if maximize:
                    if fitnesses[i] < worst_val:
                        worst_val = fitnesses[i]
                        worst_idx = i
                else:
                    if fitnesses[i] > worst_val:
                        worst_val = fitnesses[i]
                        worst_idx = i
            # Mark as processed (using extreme value)
            if maximize:
                fitnesses[worst_idx] = 1e38
            else:
                fitnesses[worst_idx] = -1e38

        # Replace
        base_src = idx * gene_length
        base_dst = worst_idx * gene_length
        for j in range(gene_length):
            population[base_dst + j] = new_individuals[base_src + j]
        fitnesses[worst_idx] = new_fitnesses[idx]


@dataclass
class PopulationKernels:
    """
    High-level interface for population management kernel operations.

    Manages grid configuration and provides convenient methods
    for running population-related kernels.

    Parameters
    ----------
    pop_size : int
        Population size.
    gene_length : int
        Length of each individual's genome.
    elite_size : int | None, default None
        Number of elite individuals (for merge operations).
        Defaults to pop_size // 2.
    threads_per_block : int, default 256
        Threads per block for kernel launch.

    Examples
    --------
    >>> pop_ops = PopulationKernels(pop_size=100, gene_length=10, elite_size=50)
    >>> pop_ops.merge(d_elite, d_offspring, d_population)
    """

    pop_size: int
    gene_length: int
    elite_size: int | None = None
    threads_per_block: int = 256
    _grid_config: GridConfig | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.elite_size is None:
            self.elite_size = self.pop_size // 2

    @property
    def num_offspring(self) -> int:
        # Number of offspring (population_size - elite_size).
        assert self.elite_size is not None
        return self.pop_size - self.elite_size

    @property
    def grid_config(self) -> GridConfig:
        # Get or compute grid configuration.
        if self._grid_config is None:
            self._grid_config = GridConfig.for_size(
                self.pop_size, self.threads_per_block
            )
        return self._grid_config

    def merge(
        self,
        d_elite: DeviceArray,
        d_offspring: DeviceArray,
        d_population: DeviceArray,
    ) -> None:
        """
        Execute merge population kernel.

        Parameters
        ----------
        d_elite : DeviceArray
            Device array of elite individuals.
        d_offspring : DeviceArray
            Device array of offspring.
        d_population : DeviceArray
            Device array for output population.
        """
        config = self.grid_config
        merge_population_kernel[config.blocks, config.threads](
            d_elite,
            d_offspring,
            d_population,
            self.elite_size,
            self.num_offspring,
            self.gene_length,
        )

    def init_uniform(
        self,
        d_population: DeviceArray,
        rng_states: RNGStates,
        low: float = -1.0,
        high: float = 1.0,
    ) -> None:
        """
        Initialize population with uniform random values.

        Parameters
        ----------
        d_population : DeviceArray
            Device array for population.
        rng_states : RNGStates
            Xoroshiro128p RNG states.
        low : float, default -1.0
            Lower bound of uniform distribution.
        high : float, default 1.0
            Upper bound of uniform distribution.
        """
        config = self.grid_config
        init_population_uniform_kernel[config.blocks, config.threads](
            d_population,
            rng_states,
            self.pop_size,
            self.gene_length,
            low,
            high,
        )

    def copy(
        self,
        d_src: DeviceArray,
        d_dst: DeviceArray,
    ) -> None:
        """
        Copy population from source to destination.

        Parameters
        ----------
        d_src : DeviceArray
            Source device array.
        d_dst : DeviceArray
            Destination device array.
        """
        config = self.grid_config
        copy_population_kernel[config.blocks, config.threads](
            d_src,
            d_dst,
            self.pop_size,
            self.gene_length,
        )
