from __future__ import annotations

from dataclasses import dataclass

from numba import cuda
from numba.cuda.random import (
    create_xoroshiro128p_states as _create_states,
)


type RNGStates = cuda.devicearray.DeviceNDArray


def create_rng_states(num_threads: int, seed: int = 42) -> RNGStates:
    """
    Create Xoroshiro128p RNG states for parallel GPU execution.

    Each thread gets an independent RNG state initialized from the seed.
    States can be reused across kernel launches within the same GA run.

    Parameters
    ----------
    num_threads : int
        Number of parallel RNG states to create (typically population size).
    seed : int, default 42
        Random seed for reproducibility.

    Returns
    -------
    RNGStates
        Device array of RNG states, one per thread.

    Examples
    --------
    >>> rng_states = create_rng_states(1000, seed=42)
    >>> # Use in kernel:
    >>> # val = xoroshiro128p_uniform_float32(rng_states, thread_idx)
    """
    return _create_states(num_threads, seed=seed)


@dataclass
class RNGManager:
    """
    Manages GPU RNG states for a genetic algorithm run.

    Handles creation and lifecycle of Xoroshiro128p states.
    Provides convenient access to RNG functions for use in kernels.

    Parameters
    ----------
    num_threads : int
        Number of parallel RNG states.
    seed : int, default 42
        Random seed used for initialization.

    Attributes
    ----------
    states : RNGStates | None
        Device array of RNG states (created lazily).

    Examples
    --------
    >>> rng = RNGManager(num_threads=1000, seed=42)
    >>> rng.initialize()
    >>> # Pass rng.states to CUDA kernels
    """

    num_threads: int
    seed: int = 42
    states: RNGStates | None = None

    # Initialize RNG states on the GPU.
    def initialize(self) -> RNGStates:
        self.states = create_rng_states(self.num_threads, self.seed)
        return self.states

    # Get RNG states, initializing if necessary.
    def get_states(self) -> RNGStates:
        if self.states is None:
            return self.initialize()
        return self.states

    def reset(self, new_seed: int | None = None) -> RNGStates:
        """
        Reset RNG states with a new seed.

        Parameters
        ----------
        new_seed : int | None, default None
            New seed value. Uses original seed if None.

        Returns
        -------
        RNGStates
            Device array of fresh RNG states.
        """
        if new_seed is not None:
            self.seed = new_seed
        return self.initialize()


