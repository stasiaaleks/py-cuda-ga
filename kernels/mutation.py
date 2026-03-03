from __future__ import annotations

from dataclasses import dataclass, field

from numba import cuda
from numba.cuda.random import (
    xoroshiro128p_uniform_float32,
    xoroshiro128p_normal_float32,
)

from kernels.grid import GridConfig


type DeviceArray = cuda.devicearray.DeviceNDArray
type RNGStates = cuda.devicearray.DeviceNDArray


@cuda.jit
def gaussian_mutation_kernel(
    population,
    rng_states,
    pop_size,
    gene_length,
    mutation_rate,
):
    """
    Gaussian mutation for continuous optimization problems.

    For each individual, with probability mutation_rate:
    1. Select a random gene
    2. Add Gaussian noise (mean=0, std=1) to that gene

    Parameters
    ----------
    population : DeviceArray
        Flattened population array [pop_size * gene_length].
    rng_states : RNGStates
        Xoroshiro128p RNG states [pop_size].
    pop_size : int
        Number of individuals to potentially mutate.
    gene_length : int
        Length of each individual's genome.
    mutation_rate : float
        Probability of mutation per individual [0, 1].

    Notes
    -----
    Grid: 1D with at least pop_size threads.

    Examples
    --------
    >>> blocks, threads = compute_grid_config(pop_size)
    >>> gaussian_mutation_kernel[blocks, threads](
    ...     d_population, rng_states, pop_size, gene_length, 0.1
    ... )
    """
    idx = cuda.grid(1)
    if idx < pop_size:
        if xoroshiro128p_uniform_float32(rng_states, idx) < mutation_rate:
            # Select random gene to mutate
            mut_idx = int(xoroshiro128p_uniform_float32(rng_states, idx) * gene_length)
            # Add Gaussian noise
            mut_val = xoroshiro128p_normal_float32(rng_states, idx)
            population[idx * gene_length + mut_idx] += mut_val


@cuda.jit
def gaussian_mutation_all_genes_kernel(
    population,
    rng_states,
    pop_size,
    gene_length,
    mutation_rate,
    mutation_strength,
):
    """
    Gaussian mutation applied independently to each gene.

    Each gene has an independent probability of mutation,
    allowing multiple genes to mutate per individual.

    Parameters
    ----------
    population : DeviceArray
        Flattened population array [pop_size * gene_length].
    rng_states : RNGStates
        Xoroshiro128p RNG states [pop_size].
    pop_size : int
        Number of individuals.
    gene_length : int
        Length of each individual's genome.
    mutation_rate : float
        Probability of mutation per gene [0, 1].
    mutation_strength : float
        Standard deviation of Gaussian noise.

    Notes
    -----
    Grid: 1D with at least pop_size threads.
    """
    idx = cuda.grid(1)
    if idx < pop_size:
        base = idx * gene_length
        for i in range(gene_length):
            if xoroshiro128p_uniform_float32(rng_states, idx) < mutation_rate:
                noise = xoroshiro128p_normal_float32(rng_states, idx) * mutation_strength
                population[base + i] += noise


@cuda.jit
def swap_mutation_kernel(
    population,
    rng_states,
    pop_size,
    gene_length,
    mutation_rate,
):
    """
    Swap mutation for permutation-encoded problems.

    For each individual, with probability mutation_rate:
    1. Select two random positions
    2. Swap the values at those positions

    Parameters
    ----------
    population : DeviceArray
        Flattened population array [pop_size * gene_length].
    rng_states : RNGStates
        Xoroshiro128p RNG states [pop_size].
    pop_size : int
        Number of individuals.
    gene_length : int
        Length of each individual's genome (permutation length).
    mutation_rate : float
        Probability of mutation per individual [0, 1].

    Notes
    -----
    Grid: 1D with at least pop_size threads.

    Examples
    --------
    >>> blocks, threads = compute_grid_config(pop_size)
    >>> swap_mutation_kernel[blocks, threads](
    ...     d_population, rng_states, pop_size, gene_length, 0.1
    ... )
    """
    idx = cuda.grid(1)
    if idx < pop_size:
        if xoroshiro128p_uniform_float32(rng_states, idx) < mutation_rate:
            base = idx * gene_length

            # Select two random positions
            i1 = int(xoroshiro128p_uniform_float32(rng_states, idx) * gene_length)
            i2 = int(xoroshiro128p_uniform_float32(rng_states, idx) * gene_length)

            # Ensure different positions
            if i1 == i2:
                i2 = (i1 + 1) % gene_length

            # Swap
            tmp = population[base + i1]
            population[base + i1] = population[base + i2]
            population[base + i2] = tmp


@cuda.jit
def swap_mutation_inner_kernel(
    population,
    rng_states,
    pop_size,
    gene_length,
    mutation_rate,
):
    """
    Swap mutation excluding first and last positions.

    Useful for permutations with fixed endpoints (e.g., cyclic tours).

    For each individual, with probability mutation_rate:
    1. Select two random inner positions [1, gene_length-2]
    2. Swap the values at those positions

    Parameters
    ----------
    population : DeviceArray
        Flattened population array [pop_size * gene_length].
    rng_states : RNGStates
        Xoroshiro128p RNG states [pop_size].
    pop_size : int
        Number of individuals.
    gene_length : int
        Length of each individual's genome (must be >= 3).
    mutation_rate : float
        Probability of mutation per individual [0, 1].

    Notes
    -----
    Grid: 1D with at least pop_size threads.
    Positions 0 and gene_length-1 are never swapped.
    """
    idx = cuda.grid(1)
    if idx < pop_size:
        if xoroshiro128p_uniform_float32(rng_states, idx) < mutation_rate:
            base = idx * gene_length

            # Inner positions only (exclude first and last)
            inner_len = gene_length - 2

            # Select two random positions in [1, gene_length-2]
            i1 = int(xoroshiro128p_uniform_float32(rng_states, idx) * inner_len) + 1
            i2 = int(xoroshiro128p_uniform_float32(rng_states, idx) * inner_len) + 1

            # Ensure different positions
            if i1 == i2:
                i2 = ((i1 - 1 + 1) % inner_len) + 1
                if i2 == i1:
                    i2 = ((i1) % inner_len) + 1

            # Swap
            tmp = population[base + i1]
            population[base + i1] = population[base + i2]
            population[base + i2] = tmp


@cuda.jit
def inversion_mutation_kernel(
    population,
    rng_states,
    pop_size,
    gene_length,
    mutation_rate,
):
    """
    Inversion mutation for permutation-encoded problems.

    For each individual, with probability mutation_rate:
    1. Select two random positions
    2. Reverse the segment between those positions

    Parameters
    ----------
    population : DeviceArray
        Flattened population array [pop_size * gene_length].
    rng_states : RNGStates
        Xoroshiro128p RNG states [pop_size].
    pop_size : int
        Number of individuals.
    gene_length : int
        Length of each individual's genome.
    mutation_rate : float
        Probability of mutation per individual [0, 1].

    Notes
    -----
    Grid: 1D with at least pop_size threads.
    """
    idx = cuda.grid(1)
    if idx < pop_size:
        if xoroshiro128p_uniform_float32(rng_states, idx) < mutation_rate:
            base = idx * gene_length

            # Select two positions
            i1 = int(xoroshiro128p_uniform_float32(rng_states, idx) * gene_length)
            i2 = int(xoroshiro128p_uniform_float32(rng_states, idx) * gene_length)

            # Ensure i1 < i2
            if i1 > i2:
                i1, i2 = i2, i1

            # Reverse segment [i1, i2]
            while i1 < i2:
                tmp = population[base + i1]
                population[base + i1] = population[base + i2]
                population[base + i2] = tmp
                i1 += 1
                i2 -= 1


@cuda.jit
def inversion_mutation_inner_kernel(
    population,
    rng_states,
    pop_size,
    gene_length,
    mutation_rate,
):
    """
    Inversion mutation excluding first and last positions.

    Useful for permutations with fixed endpoints (e.g., cyclic tours).

    Parameters
    ----------
    population : DeviceArray
        Flattened population array [pop_size * gene_length].
    rng_states : RNGStates
        Xoroshiro128p RNG states [pop_size].
    pop_size : int
        Number of individuals.
    gene_length : int
        Length of each individual's genome (must be >= 3).
    mutation_rate : float
        Probability of mutation per individual [0, 1].

    Notes
    -----
    Grid: 1D with at least pop_size threads.
    Positions 0 and gene_length-1 are never modified.
    """
    idx = cuda.grid(1)
    if idx < pop_size:
        if xoroshiro128p_uniform_float32(rng_states, idx) < mutation_rate:
            base = idx * gene_length
            inner_len = gene_length - 2

            # Select two inner positions
            i1 = int(xoroshiro128p_uniform_float32(rng_states, idx) * inner_len) + 1
            i2 = int(xoroshiro128p_uniform_float32(rng_states, idx) * inner_len) + 1

            # Ensure i1 < i2
            if i1 > i2:
                i1, i2 = i2, i1

            # Reverse segment [i1, i2]
            while i1 < i2:
                tmp = population[base + i1]
                population[base + i1] = population[base + i2]
                population[base + i2] = tmp
                i1 += 1
                i2 -= 1


@cuda.jit
def bit_flip_mutation_kernel(
    population,
    rng_states,
    pop_size,
    gene_length,
    mutation_rate,
):
    """
    Bit-flip mutation for binary-encoded problems.

    For each gene, with probability mutation_rate:
    Flip the bit (0 -> 1, 1 -> 0).

    Parameters
    ----------
    population : DeviceArray
        Flattened population array [pop_size * gene_length].
    rng_states : RNGStates
        Xoroshiro128p RNG states [pop_size].
    pop_size : int
        Number of individuals.
    gene_length : int
        Length of each individual's genome.
    mutation_rate : float
        Probability of flip per bit [0, 1].

    Notes
    -----
    Grid: 1D with at least pop_size threads.
    """
    idx = cuda.grid(1)
    if idx < pop_size:
        base = idx * gene_length
        for i in range(gene_length):
            if xoroshiro128p_uniform_float32(rng_states, idx) < mutation_rate:
                # Flip: 0 -> 1, 1 -> 0
                population[base + i] = 1 - population[base + i]


@dataclass
class MutationKernels:
    """
    High-level interface for mutation kernel operations.

    Manages grid configuration and provides convenient methods
    for running different mutation kernels.

    Parameters
    ----------
    pop_size : int
        Population size (number of individuals to mutate).
    gene_length : int
        Length of each individual's genome.
    mutation_rate : float, default 0.1
        Default mutation rate [0, 1].
    threads_per_block : int, default 256
        Threads per block for kernel launch.

    Examples
    --------
    >>> mutation = MutationKernels(pop_size=100, gene_length=10, mutation_rate=0.1)
    >>> mutation.gaussian(d_population, rng_states)
    >>> mutation.swap(d_population, rng_states)
    """

    pop_size: int
    gene_length: int
    mutation_rate: float = 0.1
    threads_per_block: int = 256
    _grid_config: GridConfig | None = field(default=None, repr=False)

    @property
    def grid_config(self) -> GridConfig:
        # Get or compute grid configuration.
        if self._grid_config is None:
            self._grid_config = GridConfig.for_size(
                self.pop_size, self.threads_per_block
            )
        return self._grid_config

    def gaussian(
        self,
        d_population: DeviceArray,
        rng_states: RNGStates,
        mutation_rate: float | None = None,
    ) -> None:
        """
        Execute Gaussian mutation kernel (single gene per individual).

        Parameters
        ----------
        d_population : DeviceArray
            Device array of population to mutate.
        rng_states : RNGStates
            Xoroshiro128p RNG states.
        mutation_rate : float | None, default None
            Override default mutation rate if provided.
        """
        rate = mutation_rate if mutation_rate is not None else self.mutation_rate
        config = self.grid_config
        gaussian_mutation_kernel[config.blocks, config.threads](
            d_population,
            rng_states,
            self.pop_size,
            self.gene_length,
            rate,
        )

    def gaussian_all_genes(
        self,
        d_population: DeviceArray,
        rng_states: RNGStates,
        mutation_rate: float | None = None,
        mutation_strength: float = 1.0,
    ) -> None:
        """
        Execute Gaussian mutation kernel (all genes independently).

        Parameters
        ----------
        d_population : DeviceArray
            Device array of population to mutate.
        rng_states : RNGStates
            Xoroshiro128p RNG states.
        mutation_rate : float | None, default None
            Override default mutation rate if provided.
        mutation_strength : float, default 1.0
            Standard deviation of Gaussian noise.
        """
        rate = mutation_rate if mutation_rate is not None else self.mutation_rate
        config = self.grid_config
        gaussian_mutation_all_genes_kernel[config.blocks, config.threads](
            d_population,
            rng_states,
            self.pop_size,
            self.gene_length,
            rate,
            mutation_strength,
        )

    def swap(
        self,
        d_population: DeviceArray,
        rng_states: RNGStates,
        mutation_rate: float | None = None,
        fixed_endpoints: bool = False,
    ) -> None:
        """
        Execute swap mutation kernel (for permutation problems).

        Parameters
        ----------
        d_population : DeviceArray
            Device array of population to mutate.
        rng_states : RNGStates
            Xoroshiro128p RNG states.
        mutation_rate : float | None, default None
            Override default mutation rate if provided.
        fixed_endpoints : bool, default False
            If True, exclude first and last positions from swapping.
        """
        rate = mutation_rate if mutation_rate is not None else self.mutation_rate
        config = self.grid_config
        if fixed_endpoints:
            swap_mutation_inner_kernel[config.blocks, config.threads](
                d_population,
                rng_states,
                self.pop_size,
                self.gene_length,
                rate,
            )
        else:
            swap_mutation_kernel[config.blocks, config.threads](
                d_population,
                rng_states,
                self.pop_size,
                self.gene_length,
                rate,
            )

    def inversion(
        self,
        d_population: DeviceArray,
        rng_states: RNGStates,
        mutation_rate: float | None = None,
        fixed_endpoints: bool = False,
    ) -> None:
        """
        Execute inversion mutation kernel (for permutation problems).

        Parameters
        ----------
        d_population : DeviceArray
            Device array of population to mutate.
        rng_states : RNGStates
            Xoroshiro128p RNG states.
        mutation_rate : float | None, default None
            Override default mutation rate if provided.
        fixed_endpoints : bool, default False
            If True, exclude first and last positions from inversion.
        """
        rate = mutation_rate if mutation_rate is not None else self.mutation_rate
        config = self.grid_config
        if fixed_endpoints:
            inversion_mutation_inner_kernel[config.blocks, config.threads](
                d_population,
                rng_states,
                self.pop_size,
                self.gene_length,
                rate,
            )
        else:
            inversion_mutation_kernel[config.blocks, config.threads](
                d_population,
                rng_states,
                self.pop_size,
                self.gene_length,
                rate,
            )

    def bit_flip(
        self,
        d_population: DeviceArray,
        rng_states: RNGStates,
        mutation_rate: float | None = None,
    ) -> None:
        """
        Execute bit-flip mutation kernel (for binary problems).

        Parameters
        ----------
        d_population : DeviceArray
            Device array of population to mutate.
        rng_states : RNGStates
            Xoroshiro128p RNG states.
        mutation_rate : float | None, default None
            Override default mutation rate if provided.
        """
        rate = mutation_rate if mutation_rate is not None else self.mutation_rate
        config = self.grid_config
        bit_flip_mutation_kernel[config.blocks, config.threads](
            d_population,
            rng_states,
            self.pop_size,
            self.gene_length,
            rate,
        )
