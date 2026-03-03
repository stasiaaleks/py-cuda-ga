from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class FitnessMetric(ABC):
    """
    Abstract base for interpreting fitness values.

    Subclass to define whether the problem is a maximization or
    minimization task, and how to extract the fitness value from
    a run result object.
    """

    @abstractmethod
    def get_name(self) -> str:
        ...

    @abstractmethod
    def extract_value(self, result: Any) -> float:
        ...

    @abstractmethod
    def is_better(self, value1: float, value2: float) -> bool:
        ...

    @abstractmethod
    def get_goal_description(self) -> str:
        ...


class MaximizationMetric(FitnessMetric):
    """Fitness metric where higher values are better"""

    def __init__(self, name: str = "fitness", attribute: str = "final_fitness"):
        self._name = name
        self._attribute = attribute

    def get_name(self) -> str:
        return self._name

    def extract_value(self, result: Any) -> float:
        return float(getattr(result, self._attribute))

    def is_better(self, value1: float, value2: float) -> bool:
        return value1 > value2

    def get_goal_description(self) -> str:
        return "higher"


class MinimizationMetric(FitnessMetric):
    """Fitness metric where lower values are better """

    def __init__(self, name: str = "cost", attribute: str = "final_fitness"):
        self._name = name
        self._attribute = attribute

    def get_name(self) -> str:
        return self._name

    def extract_value(self, result: Any) -> float:
        return float(getattr(result, self._attribute))

    def is_better(self, value1: float, value2: float) -> bool:
        return value1 < value2

    def get_goal_description(self) -> str:
        return "lower"

