from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from numba import cuda

from kernels.grid import GridConfig


type DeviceArray = cuda.devicearray.DeviceNDArray


class FitnessStrategy(ABC):
    """
    Abstract base for problem-specific fitness evaluation on GPU.

    Subclass this class to create a custom @cuda.jit fitness kernel using
    library's execution infrastructure.  The only method to implement is
    launch(), which receives a pre-computed GridConfig and the standard 
    population / fitnesses device arrays.

    Parameters passed to launch() are intentionally minimal — store any
    problem-specific device arrays or constants as instance attributes and
    reference them inside the method body.

    Examples
    --------
    >>> @cuda.jit
    ... def my_fitness_kernel(population, fitnesses, pop_size, gene_length):
    ...     idx = cuda.grid(1)
    ...     if idx < pop_size:
    ...         # compute fitness for individual *idx* ...
    ...         fitnesses[idx] = score
    ...
    >>> class MyFitness(FitnessStrategy):
    ...     def __init__(self, gene_length: int):
    ...         self.gene_length = gene_length
    ...
    ...     def launch(self, grid_config, d_population, d_fitnesses, pop_size):
    ...         my_fitness_kernel[grid_config.blocks, grid_config.threads](
    ...             d_population, d_fitnesses, pop_size, self.gene_length,
    ...         )
    """

    @abstractmethod
    def launch(
        self,
        grid_config: GridConfig,
        d_population: DeviceArray,
        d_fitnesses: DeviceArray,
        pop_size: int,
    ) -> None:
        """
        Launch the fitness CUDA kernel.

        Parameters
        ----------
        grid_config : GridConfig
            Pre-computed 1-D grid configuration sized for the population.
        d_population : DeviceArray
            Flattened population on device [pop_size * gene_length].
        d_fitnesses : DeviceArray
            Output buffer on device [pop_size].
        pop_size : int
            Number of individuals in the population.
        """
        ...


@dataclass
class FitnessEvaluator:
    """
    High-level interface for fitness evaluation.

    Wraps a user-provided FitnessStrategy with automatic grid
    configuration and a single evaluate() entry point, matching the
    pattern of SelectionKernels, CrossoverKernels, etc.

    Parameters
    ----------
    strategy : FitnessStrategy
        User-defined fitness evaluation strategy.
    population_size : int
        Number of individuals in the population.
    threads_per_block : int, default 256
        Threads per block for kernel launch.

    Examples
    --------
    >>> evaluator = FitnessEvaluator(
    ...     strategy=MyFitness(gene_length=10),
    ...     population_size=1000,
    ... )
    >>> evaluator.evaluate(d_population, d_fitnesses)
    """

    strategy: FitnessStrategy
    population_size: int
    threads_per_block: int = 256
    _grid_config: GridConfig | None = field(default=None, repr=False)

    @property
    def grid_config(self) -> GridConfig:
        # Get or compute grid configuration
        if self._grid_config is None:
            self._grid_config = GridConfig.for_size(
                self.population_size, self.threads_per_block
            )
        return self._grid_config

    def evaluate(
        self,
        d_population: DeviceArray,
        d_fitnesses: DeviceArray,
    ) -> None:
        """
        Evaluate fitness for the entire population.

        Delegates to the strategy's launch() method with the
        pre-computed grid configuration.

        Parameters
        ----------
        d_population : DeviceArray
            Flattened population on device.
        d_fitnesses : DeviceArray
            Output fitness buffer on device.
        """
        self.strategy.launch(
            self.grid_config,
            d_population,
            d_fitnesses,
            self.population_size,
        )


