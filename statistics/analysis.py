from __future__ import annotations

import json
import logging
import os
import platform
import sys
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any

import numpy as np
import psutil
from scipy import stats
from scipy.stats import norm

logger = logging.getLogger(__name__)

BOOTSTRAP_SEED = 42


@dataclass
class StatisticalResults:
    # Paired GPU-vs-CPU statistical comparison results 

    n_runs: int

    # fitness (problem-specific metric)
    gpu_mean_fitness: float
    cpu_mean_fitness: float
    gpu_std_fitness: float
    cpu_std_fitness: float
    p_value_fitness: float  # wilcoxon signed-rank
    fitness_difference: float  # gpu - cpu

    # wall-clock time
    gpu_mean_time: float
    cpu_mean_time: float
    gpu_std_time: float
    cpu_std_time: float
    p_value_time: float  # paired t-test
    speedup_factor: float
    speedup_ci_lower: float
    speedup_ci_upper: float

    # significance flags
    time_significant: bool
    fitness_significant: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self, fitness_name: str = "fitness", fitness_goal: str = "higher") -> str:
        diff_desc = "(GPU - CPU)"

        lines = [
            "=" * 70,
            "STATISTICAL ANALYSIS RESULTS",
            "=" * 70,
            f"Number of runs: {self.n_runs}",
            "",
            fitness_name.upper(),
            "-" * 40,
            f"  GPU: {self.gpu_mean_fitness:.2f} +/- {self.gpu_std_fitness:.2f}",
            f"  CPU: {self.cpu_mean_fitness:.2f} +/- {self.cpu_std_fitness:.2f}",
            f"  Difference {diff_desc}: {self.fitness_difference:.2f}",
            f"  Wilcoxon p-value: {self.p_value_fitness:.4f}",
            f"  Significant (a=0.05): {'YES' if self.fitness_significant else 'NO'}",
            "",
            "WALL-CLOCK TIME",
            "-" * 40,
            f"  GPU: {self.gpu_mean_time*1000:.2f} +/- {self.gpu_std_time*1000:.2f} ms",
            f"  CPU: {self.cpu_mean_time*1000:.2f} +/- {self.cpu_std_time*1000:.2f} ms",
            f"  Speedup: {self.speedup_factor:.2f}x",
            f"  Speedup 95% CI: [{self.speedup_ci_lower:.2f}x, {self.speedup_ci_upper:.2f}x]",
            f"  Paired t-test p-value: {self.p_value_time:.4f}",
            f"  Significant (a=0.05): {'YES' if self.time_significant else 'NO'}",
            "=" * 70,
        ]
        return "\n".join(lines)


@dataclass
class PerformanceMetrics:
    total_fitness_evals: int
    gpu_compute_avg: float
    cpu_compute_avg: float
    gpu_transfer_avg: float
    gpu_fitness_per_sec: float
    cpu_fitness_per_sec: float
    gpu_overhead_ratio: float
    gpu_overhead_percent: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calculate_performance_metrics(
    gpu_results: list[Any],
    cpu_results: list[Any],
    population_size: int,
    max_generations: int,
) -> PerformanceMetrics:
    total_fitness_evals = population_size * max_generations

    gpu_compute_avg = sum(r.compute_time for r in gpu_results) / len(gpu_results)
    cpu_compute_avg = sum(r.compute_time for r in cpu_results) / len(cpu_results)
    gpu_transfer_avg = sum(r.transfer_time for r in gpu_results) / len(gpu_results)

    gpu_fitness_per_sec = total_fitness_evals / gpu_compute_avg if gpu_compute_avg > 0 else 0
    cpu_fitness_per_sec = total_fitness_evals / cpu_compute_avg if cpu_compute_avg > 0 else 0

    gpu_overhead_ratio = gpu_transfer_avg / gpu_compute_avg if gpu_compute_avg > 0 else 0

    gpu_wall_avg = sum(r.wall_time for r in gpu_results) / len(gpu_results)
    gpu_overhead_percent = (gpu_transfer_avg / gpu_wall_avg * 100) if gpu_wall_avg > 0 else 0

    return PerformanceMetrics(
        total_fitness_evals=total_fitness_evals,
        gpu_compute_avg=gpu_compute_avg,
        cpu_compute_avg=cpu_compute_avg,
        gpu_transfer_avg=gpu_transfer_avg,
        gpu_fitness_per_sec=gpu_fitness_per_sec,
        cpu_fitness_per_sec=cpu_fitness_per_sec,
        gpu_overhead_ratio=gpu_overhead_ratio,
        gpu_overhead_percent=gpu_overhead_percent,
    )


def get_environment_info() -> dict[str, Any]:
    mem = psutil.virtual_memory()
    env: dict[str, Any] = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "memory_total": mem.total,
        "memory_available": mem.available,
        "memory_used_percent": mem.percent,
    }

    try:
        from device import get_gpu_properties
        props = get_gpu_properties()
        env["gpu_name"] = props.name
        env["gpu_memory_total"] = props.total_global_mem_gb
        env["gpu_compute_capability"] = f"{props.major}.{props.minor}"
    except Exception:
        env["gpu_name"] = None
        env["gpu_memory_total"] = None
        env["gpu_compute_capability"] = None

    return env


def _bootstrap_speedup_ci(
    gpu_times: np.ndarray,
    cpu_times: np.ndarray,
    confidence: float = 0.95,
    n_bootstrap: int = 10000,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    n = len(gpu_times)
    rng = np.random.RandomState(seed)

    speedup_samples = np.zeros(n_bootstrap)
    for i in range(n_bootstrap):
        indices = rng.choice(n, size=n, replace=True)
        gpu_sample = gpu_times[indices]
        cpu_sample = cpu_times[indices]

        mean_gpu_sample = np.mean(gpu_sample)
        if mean_gpu_sample > 0:
            speedup_samples[i] = np.mean(cpu_sample) / mean_gpu_sample
        else:
            speedup_samples[i] = 1.0

    alpha = 1 - confidence
    ci_lower = float(np.percentile(speedup_samples, 100 * alpha / 2))
    ci_upper = float(np.percentile(speedup_samples, 100 * (1 - alpha / 2)))

    return ci_lower, ci_upper


def analyze_results(
    gpu_fitness_values: list[float],
    cpu_fitness_values: list[float],
    gpu_times: list[float],
    cpu_times: list[float],
    alpha: float = 0.05,
) -> StatisticalResults:
    """
    Perform statistical analysis on paired GPU vs CPU results.

    - Wilcoxon signed-rank test for fitness comparison (paired, non-parametric)
    - Paired t-test for wall-clock time comparison
    - Bootstrap CI for speedup ratio
    """
    n = len(gpu_fitness_values)

    gpu_fitness = np.array(gpu_fitness_values)
    cpu_fitness = np.array(cpu_fitness_values)
    gpu_time_array = np.array(gpu_times)
    cpu_time_array = np.array(cpu_times)

    # Wilcoxon signed-rank test for fitness
    fitness_diff = gpu_fitness - cpu_fitness
    p_wilcoxon: float
    if np.all(fitness_diff == 0):
        p_wilcoxon = 1.0
    else:
        try:
            wilcox_result = stats.wilcoxon(gpu_fitness, cpu_fitness, zero_method='wilcox')
            p_wilcoxon = float(wilcox_result.pvalue)   
        except ValueError:
            p_wilcoxon = 1.0

    # Paired t-test for wall-clock time
    ttest_result = stats.ttest_rel(gpu_time_array, cpu_time_array)
    p_ttest: float = float(ttest_result.pvalue)

    # Speedup with bootstrap CI
    mean_gpu = float(np.mean(gpu_time_array))
    mean_cpu = float(np.mean(cpu_time_array))
    speedup_factor = mean_cpu / mean_gpu if mean_gpu > 0 else 1.0

    if len(gpu_time_array) > 1:
        speedup_ci_lower, speedup_ci_upper = _bootstrap_speedup_ci(
            gpu_time_array, cpu_time_array, confidence=0.95, n_bootstrap=10000
        )
    else:
        speedup_ci_lower, speedup_ci_upper = speedup_factor, speedup_factor

    return StatisticalResults(
        n_runs=n,
        gpu_mean_fitness=float(np.mean(gpu_fitness)),
        cpu_mean_fitness=float(np.mean(cpu_fitness)),
        gpu_std_fitness=float(np.std(gpu_fitness, ddof=1)) if n > 1 else 0.0,
        cpu_std_fitness=float(np.std(cpu_fitness, ddof=1)) if n > 1 else 0.0,
        p_value_fitness=float(p_wilcoxon),
        fitness_difference=float(np.mean(fitness_diff)),
        gpu_mean_time=float(np.mean(gpu_time_array)),
        cpu_mean_time=float(np.mean(cpu_time_array)),
        gpu_std_time=float(np.std(gpu_time_array, ddof=1)) if n > 1 else 0.0,
        cpu_std_time=float(np.std(cpu_time_array, ddof=1)) if n > 1 else 0.0,
        p_value_time=float(p_ttest),
        speedup_factor=speedup_factor,
        speedup_ci_lower=speedup_ci_lower,
        speedup_ci_upper=speedup_ci_upper,
        time_significant=p_ttest < alpha,
        fitness_significant=p_wilcoxon < alpha,
    )


def power_analysis(
    effect_size: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int:
    """Compute required sample size for a two-sample t-test"""
    z_alpha = norm.ppf(1 - alpha / 2)
    z_beta = norm.ppf(power)
    n = 2 * ((z_alpha + z_beta) / effect_size) ** 2
    return int(np.ceil(n))


def print_power_analysis_table() -> None:
    logger.info("POWER ANALYSIS REFERENCE TABLE")
    logger.info("(a=0.05, power=0.80, two-sample t-test)")
    logger.info("=" * 50)
    logger.info(f"{'Effect Size':<20} {'Required N':<12}")
    logger.info("-" * 50)
    logger.info(f"{'Small (0.2)':<20} {power_analysis(0.2):<12}")
    logger.info(f"{'Medium (0.5)':<20} {power_analysis(0.5):<12}")
    logger.info(f"{'Large (0.8)':<20} {power_analysis(0.8):<12}")
    logger.info("=" * 50)


def save_results(
    config: dict[str, Any],
    gpu_results: list[dict[str, Any]],
    cpu_results: list[dict[str, Any]],
    stats_results: StatisticalResults,
    output_dir: str,
    problem_name: str = "experiment",
    performance_metrics: PerformanceMetrics | None = None,
    environment_info: dict[str, Any] | None = None,
) -> str:
    """Save statistical analysis results to JSON file"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if os.path.exists(output_dir):
        run_dirs = [
            d for d in os.listdir(output_dir)
            if d.startswith("run_") and os.path.isdir(os.path.join(output_dir, d))
        ]
        if run_dirs:
            run_dirs.sort(
                key=lambda x: os.path.getmtime(os.path.join(output_dir, x)),
                reverse=True,
            )
            run_dir = os.path.join(output_dir, run_dirs[0])
        else:
            run_dir = os.path.join(output_dir, f"run_{timestamp}")
            os.makedirs(run_dir, exist_ok=True)
    else:
        os.makedirs(output_dir, exist_ok=True)
        run_dir = os.path.join(output_dir, f"run_{timestamp}")
        os.makedirs(run_dir, exist_ok=True)

    filename = os.path.join(
        run_dir,
        f"statistical_analysis_{problem_name}_{stats_results.n_runs}runs_{timestamp}.json",
    )

    data = {
        "timestamp": timestamp,
        "config": config,
        "statistical_results": stats_results.to_dict(),
        "gpu_results": gpu_results,
        "cpu_results": cpu_results,
        "power_analysis": {
            "small_effect": power_analysis(0.2),
            "medium_effect": power_analysis(0.5),
            "large_effect": power_analysis(0.8),
        },
    }

    if performance_metrics is not None:
        data["performance_metrics"] = performance_metrics.to_dict()
    if environment_info is not None:
        data["environment"] = environment_info

    with open(filename, "w") as f:
        json.dump(data, f, indent=2, default=lambda o: int(o) if isinstance(o, np.integer) else float(o) if isinstance(o, np.floating) else o)

    return filename
