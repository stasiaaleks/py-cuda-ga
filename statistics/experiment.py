from __future__ import annotations

import logging
from dataclasses import dataclass, asdict, field
from typing import Any, Callable

from statistics.analysis import (
    analyze_results,
    calculate_performance_metrics,
    get_environment_info,
    save_results,
    StatisticalResults,
)
from statistics.metrics import FitnessMetric

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """Configuration for a paired GPU-vs-CPU GA experiment """

    population_size: int = 100
    max_generations: int = 200
    n_runs: int = 30
    alpha: float = 0.05
    warmup_runs: int = 1
    extra_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        base = asdict(self)
        extra = base.pop("extra_params", {})
        base.update(extra)
        return base


@dataclass
class RunResult:
    """Result of a single GA run (GPU or CPU) """

    seed: int
    gpu_enabled: bool
    generations_run: int
    final_fitness: float
    wall_time: float
    compute_time: float
    transfer_time: float
    fitness_compute_time: float = 0.0
    extra_data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        base = asdict(self)
        extra = base.pop("extra_data", {})
        base.update(extra)
        return base


def run_experiment(
    config: ExperimentConfig,
    run_single_func: Callable[[Any, bool, int], Any],
    fitness_metric: FitnessMetric,
    verbose: bool = True,
    config_desc: str = "experiment",
) -> tuple[list[Any], list[Any]]:
    """
    Execute n paired GPU-vs-CPU runs 

    Parameters
    ----------
    config : ExperimentConfig
        Experiment parameters.
    run_single_func : callable
        Signature: (config, gpu_enabled, seed) -> RunResult.
    fitness_metric : FitnessMetric
        How to extract and interpret fitness values.
    verbose : bool
        Log per-run progress.
    config_desc : str
        Human-readable description for logging.

    Returns
    -------
    tuple[list, list]
        (gpu_results, cpu_results) lists of RunResult.
    """
    gpu_results: list[Any] = []
    cpu_results: list[Any] = []

    # JIT warm-up: run discarded GPU+CPU pairs to eliminate
    # first-run compilation overhead from the measured results.
    if config.warmup_runs > 0:
        if verbose:
            logger.info(f"Running {config.warmup_runs} warm-up run(s) (discarded)...")
        for w in range(config.warmup_runs):
            warmup_seed = 1_000_000 + w
            run_single_func(config, gpu_enabled=True, seed=warmup_seed)
            run_single_func(config, gpu_enabled=False, seed=warmup_seed)
        if verbose:
            logger.info("Warm-up complete.")

    if verbose:
        logger.info(f"Running {config.n_runs} paired {config_desc}...")
        logger.info("-" * 50)

    for i in range(config.n_runs):
        seed = i

        gpu_result = run_single_func(config, gpu_enabled=True, seed=seed)
        gpu_results.append(gpu_result)

        cpu_result = run_single_func(config, gpu_enabled=False, seed=seed)
        cpu_results.append(cpu_result)

        if verbose:
            gpu_fitness = fitness_metric.extract_value(gpu_result)
            cpu_fitness = fitness_metric.extract_value(cpu_result)
            logger.info(
                f"  Run {i+1:3d}/{config.n_runs}: "
                f"GPU fitness={gpu_fitness:8.2f}, {gpu_result.wall_time*1000:7.2f}ms | "
                f"CPU fitness={cpu_fitness:8.2f}, {cpu_result.wall_time*1000:7.2f}ms"
            )

    return gpu_results, cpu_results


def run_full_analysis(
    config: ExperimentConfig,
    run_single_func: Callable[[Any, bool, int], Any],
    fitness_metric: FitnessMetric,
    problem_name: str = "experiment",
    config_desc: str = "experiment",
    verbose: bool = True,
    save: bool = True,
    output_dir: str | None = None,
) -> tuple[StatisticalResults, list[Any], list[Any]]:
    """
    Run a full paired experiment with statistical analysis.

    Executes n paired GPU-vs-CPU runs, then performs Wilcoxon +
    paired t-test + bootstrap CI analysis.

    Parameters
    ----------
    config : ExperimentConfig
        Experiment parameters.
    run_single_func : callable
        Signature: (config, gpu_enabled, seed) -> RunResult.
    fitness_metric : FitnessMetric
        How to extract and interpret fitness values.
    problem_name : str
        Label used in saved filenames.
    config_desc : str
        Human-readable description for logging.
    verbose : bool
        Log progress and results.
    save : bool
        Write results JSON to output_dir.
    output_dir : str | None
        Directory for saved results (required when save=True).

    Returns
    -------
    tuple[StatisticalResults, list, list]
        (stats_results, gpu_results, cpu_results).
    """
    gpu_results, cpu_results = run_experiment(
        config, run_single_func, fitness_metric, verbose, config_desc
    )

    gpu_fitness: list[float] = []
    cpu_fitness: list[float] = []
    gpu_times: list[float] = []
    cpu_times: list[float] = []

    for gpu_r, cpu_r in zip(gpu_results, cpu_results):
        gpu_fitness.append(float(fitness_metric.extract_value(gpu_r)))
        cpu_fitness.append(float(fitness_metric.extract_value(cpu_r)))
        gpu_times.append(gpu_r.wall_time)
        cpu_times.append(cpu_r.wall_time)

    stats_results = analyze_results(
        gpu_fitness, cpu_fitness, gpu_times, cpu_times, alpha=config.alpha
    )

    perf_metrics = calculate_performance_metrics(
        gpu_results, cpu_results,
        config.population_size, config.max_generations,
    )
    environment_info = get_environment_info()

    if verbose:
        logger.info(stats_results.summary(
            fitness_name=fitness_metric.get_name(),
            fitness_goal=fitness_metric.get_goal_description(),
        ))
        logger.info("")
        logger.info("PERFORMANCE METRICS")
        logger.info(f"Total fitness evals per run: {perf_metrics.total_fitness_evals:,}")
        logger.info(f"GPU compute avg: {perf_metrics.gpu_compute_avg*1000:.2f} ms ({perf_metrics.gpu_fitness_per_sec:,.0f} evals/sec)")
        logger.info(f"CPU compute avg: {perf_metrics.cpu_compute_avg*1000:.2f} ms ({perf_metrics.cpu_fitness_per_sec:,.0f} evals/sec)")
        logger.info(f"GPU transfer overhead: {perf_metrics.gpu_transfer_avg*1000:.2f} ms ({perf_metrics.gpu_overhead_percent:.1f}% of wall time)")

    if save:
        if output_dir is None:
            raise ValueError("output_dir must be provided when save=True")
        gpu_dicts = [r.to_dict() for r in gpu_results]
        cpu_dicts = [r.to_dict() for r in cpu_results]
        filepath = save_results(
            config.to_dict(), gpu_dicts, cpu_dicts, stats_results,
            output_dir=output_dir, problem_name=problem_name,
            performance_metrics=perf_metrics,
            environment_info=environment_info,
        )
        if verbose:
            logger.info(f"Results saved to: {filepath}")

    return stats_results, gpu_results, cpu_results