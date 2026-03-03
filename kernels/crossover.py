from __future__ import annotations

from dataclasses import dataclass, field

from numba import cuda
from numba.cuda.random import xoroshiro128p_uniform_float32

from kernels.grid import GridConfig


type DeviceArray = cuda.devicearray.DeviceNDArray
type RNGStates = cuda.devicearray.DeviceNDArray


@cuda.jit
def single_point_crossover_kernel(
    elite,
    offspring,
    rng_states,
    num_elite,
    num_offspring,
    gene_length,
):
    """
    Single-point crossover using GPU random number generation.

    Each thread creates one offspring by:
    1. Selecting two parents randomly from the elite pool
    2. Choosing a random crossover point
    3. Combining genes: parent1[:cp] + parent2[cp:]

    Parameters
    ----------
    elite : DeviceArray
        Flattened elite population [elite_size * gene_length].
    offspring : DeviceArray
        Output buffer for offspring [num_offspring * gene_length].
    rng_states : RNGStates
        Xoroshiro128p RNG states [num_offspring].
    num_elite : int
        Number of elite individuals (parent pool size).
    num_offspring : int
        Number of offspring to create.
    gene_length : int
        Length of each individual's genome.

    Notes
    -----
    Grid: 1D with at least num_offspring threads.

    Examples
    --------
    >>> from kernels import create_rng_states, compute_grid_config
    >>> rng_states = create_rng_states(num_offspring, seed=42)
    >>> blocks, threads = compute_grid_config(num_offspring)
    >>> single_point_crossover_kernel[blocks, threads](
    ...     d_elite, d_offspring, rng_states,
    ...     elite_size, num_offspring, gene_length
    ... )
    """
    idx = cuda.grid(1)
    if idx < num_offspring:
        # Select two parents randomly
        p1 = int(xoroshiro128p_uniform_float32(rng_states, idx) * num_elite)
        p2 = int(xoroshiro128p_uniform_float32(rng_states, idx) * num_elite)

        # Ensure different parents
        if p2 == p1:
            p2 = (p1 + 1) % num_elite

        # Random crossover point (at least 1 gene from each parent)
        cp = int(xoroshiro128p_uniform_float32(rng_states, idx) * (gene_length - 1)) + 1

        out_base = idx * gene_length

        # Copy genes from parent1 up to crossover point
        for i in range(cp):
            offspring[out_base + i] = elite[p1 * gene_length + i]

        # Copy genes from parent2 after crossover point
        for i in range(cp, gene_length):
            offspring[out_base + i] = elite[p2 * gene_length + i]


@cuda.jit
def two_point_crossover_kernel(
    elite,
    offspring,
    rng_states,
    num_elite,
    num_offspring,
    gene_length,
):
    """
    Two-point crossover using GPU random number generation.

    Each thread creates one offspring by:
    1. Selecting two parents randomly from the elite pool
    2. Choosing two random crossover points
    3. Combining genes: parent1[:cp1] + parent2[cp1:cp2] + parent1[cp2:]

    Parameters
    ----------
    elite : DeviceArray
        Flattened elite population [elite_size * gene_length].
    offspring : DeviceArray
        Output buffer for offspring [num_offspring * gene_length].
    rng_states : RNGStates
        Xoroshiro128p RNG states [num_offspring].
    num_elite : int
        Number of elite individuals (parent pool size).
    num_offspring : int
        Number of offspring to create.
    gene_length : int
        Length of each individual's genome.

    Notes
    -----
    Grid: 1D with at least num_offspring threads.
    """
    idx = cuda.grid(1)
    if idx < num_offspring:
        # Select two parents randomly
        p1 = int(xoroshiro128p_uniform_float32(rng_states, idx) * num_elite)
        p2 = int(xoroshiro128p_uniform_float32(rng_states, idx) * num_elite)

        # Ensure different parents
        if p2 == p1:
            p2 = (p1 + 1) % num_elite

        # Two random crossover points
        cp1 = int(xoroshiro128p_uniform_float32(rng_states, idx) * (gene_length - 1)) + 1
        cp2 = (
            int(xoroshiro128p_uniform_float32(rng_states, idx) * (gene_length - cp1))
            + cp1
        )

        # Ensure cp1 < cp2
        if cp1 > cp2:
            cp1, cp2 = cp2, cp1

        out_base = idx * gene_length

        # Copy genes: p1[:cp1] + p2[cp1:cp2] + p1[cp2:]
        for i in range(cp1):
            offspring[out_base + i] = elite[p1 * gene_length + i]
        for i in range(cp1, cp2):
            offspring[out_base + i] = elite[p2 * gene_length + i]
        for i in range(cp2, gene_length):
            offspring[out_base + i] = elite[p1 * gene_length + i]


@cuda.jit
def uniform_crossover_kernel(
    elite,
    offspring,
    rng_states,
    num_elite,
    num_offspring,
    gene_length,
    crossover_prob,
):
    """
    Uniform crossover using GPU random number generation.

    Each gene is independently chosen from either parent with
    probability crossover_prob.

    Parameters
    ----------
    elite : DeviceArray
        Flattened elite population [elite_size * gene_length].
    offspring : DeviceArray
        Output buffer for offspring [num_offspring * gene_length].
    rng_states : RNGStates
        Xoroshiro128p RNG states [num_offspring].
    num_elite : int
        Number of elite individuals (parent pool size).
    num_offspring : int
        Number of offspring to create.
    gene_length : int
        Length of each individual's genome.
    crossover_prob : float
        Probability of taking gene from parent2 (typically 0.5).

    Notes
    -----
    Grid: 1D with at least num_offspring threads.
    """
    idx = cuda.grid(1)
    if idx < num_offspring:
        # Select two parents randomly
        p1 = int(xoroshiro128p_uniform_float32(rng_states, idx) * num_elite)
        p2 = int(xoroshiro128p_uniform_float32(rng_states, idx) * num_elite)

        # Ensure different parents
        if p2 == p1:
            p2 = (p1 + 1) % num_elite

        out_base = idx * gene_length

        # For each gene, randomly choose parent
        for i in range(gene_length):
            if xoroshiro128p_uniform_float32(rng_states, idx) < crossover_prob:
                offspring[out_base + i] = elite[p2 * gene_length + i]
            else:
                offspring[out_base + i] = elite[p1 * gene_length + i]


@dataclass
class CrossoverKernels:
    """
    High-level interface for crossover kernel operations.

    Manages grid configuration and provides convenient methods
    for running crossover kernels.

    Parameters
    ----------
    num_elite : int
        Number of elite individuals (parent pool).
    num_offspring : int
        Number of offspring to generate.
    gene_length : int
        Length of each individual's genome.
    threads_per_block : int, default 256
        Threads per block for kernel launch.

    Examples
    --------
    >>> crossover = CrossoverKernels(
    ...     num_elite=50, num_offspring=50, gene_length=10
    ... )
    >>> crossover.single_point(d_elite, d_offspring, rng_states)
    """

    num_elite: int
    num_offspring: int
    gene_length: int
    threads_per_block: int = 256
    _grid_config: GridConfig | None = field(default=None, repr=False)

    @property
    def grid_config(self) -> GridConfig:
        # Get or compute grid configuration.
        if self._grid_config is None:
            self._grid_config = GridConfig.for_size(
                self.num_offspring, self.threads_per_block
            )
        return self._grid_config

    def single_point(
        self,
        d_elite: DeviceArray,
        d_offspring: DeviceArray,
        rng_states: RNGStates,
    ) -> None:
        """
        Execute single-point crossover kernel.

        Parameters
        ----------
        d_elite : DeviceArray
            Device array of elite population.
        d_offspring : DeviceArray
            Device array for offspring output.
        rng_states : RNGStates
            Xoroshiro128p RNG states.
        """
        config = self.grid_config
        single_point_crossover_kernel[config.blocks, config.threads](
            d_elite,
            d_offspring,
            rng_states,
            self.num_elite,
            self.num_offspring,
            self.gene_length,
        )

    def two_point(
        self,
        d_elite: DeviceArray,
        d_offspring: DeviceArray,
        rng_states: RNGStates,
    ) -> None:
        """
        Execute two-point crossover kernel.

        Parameters
        ----------
        d_elite : DeviceArray
            Device array of elite population.
        d_offspring : DeviceArray
            Device array for offspring output.
        rng_states : RNGStates
            Xoroshiro128p RNG states.
        """
        config = self.grid_config
        two_point_crossover_kernel[config.blocks, config.threads](
            d_elite,
            d_offspring,
            rng_states,
            self.num_elite,
            self.num_offspring,
            self.gene_length,
        )

    def uniform(
        self,
        d_elite: DeviceArray,
        d_offspring: DeviceArray,
        rng_states: RNGStates,
        crossover_prob: float = 0.5,
    ) -> None:
        """
        Execute uniform crossover kernel.

        Parameters
        ----------
        d_elite : DeviceArray
            Device array of elite population.
        d_offspring : DeviceArray
            Device array for offspring output.
        rng_states : RNGStates
            Xoroshiro128p RNG states.
        crossover_prob : float, default 0.5
            Probability of taking gene from parent2.
        """
        config = self.grid_config
        uniform_crossover_kernel[config.blocks, config.threads](
            d_elite,
            d_offspring,
            rng_states,
            self.num_elite,
            self.num_offspring,
            self.gene_length,
            crossover_prob,
        )
