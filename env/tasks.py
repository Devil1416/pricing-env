from __future__ import annotations

from typing import Dict, List, Tuple

from pydantic import BaseModel, ConfigDict, Field


class TaskConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(..., description="Stable task identifier.")
    name: str
    difficulty: str
    objective: str
    episode_length: int = Field(..., ge=1)
    demand_pattern: List[int] = Field(..., min_length=1)
    price_points: Tuple[float, float, float]
    base_customers: Dict[int, int]
    price_penalties: Tuple[int, int, int]
    transition_penalty: float = Field(default=0.0, ge=0.0)
    mismatch_penalty: Dict[int, Dict[int, float]] = Field(default_factory=dict)
    elasticity_factor: float = Field(default=0.0, ge=0.0)
    randomize_demand: bool = False
    seed: int = Field(..., ge=0)


TASKS: Dict[str, TaskConfig] = {
    "easy": TaskConfig(
        task_id="adaptive-pricing-easy",
        name="Static Demand Profit Maximization",
        difficulty="easy",
        objective=(
            "Keep pricing aligned to a stable medium-demand market and avoid needless"
            " margin loss."
        ),
        episode_length=12,
        demand_pattern=[2] * 12,
        price_points=(8.0, 12.0, 16.0),
        base_customers={1: 10, 2: 18, 3: 26},
        price_penalties=(0, 4, 9),
        transition_penalty=0.5,
        mismatch_penalty={
            1: {0: 0.0, 1: 1.0, 2: 3.0},
            2: {0: 2.0, 1: 0.0, 2: 1.0},
            3: {0: 4.0, 1: 1.5, 2: 0.0},
        },
        elasticity_factor=0.0,
        randomize_demand=False,
        seed=11,
    ),
    "medium": TaskConfig(
        task_id="adaptive-pricing-medium",
        name="Adaptive Pricing Under Demand Shifts",
        difficulty="medium",
        objective=(
            "Respond to recurring demand changes by switching prices quickly without"
            " overreacting."
        ),
        episode_length=15,
        demand_pattern=[1, 2, 3, 2, 1, 3, 2, 2, 1, 3, 3, 1, 2, 3, 1],
        price_points=(7.0, 11.0, 15.0),
        base_customers={1: 11, 2: 20, 3: 29},
        price_penalties=(0, 4, 10),
        transition_penalty=1.0,
        mismatch_penalty={
            1: {0: 0.0, 1: 1.5, 2: 4.0},
            2: {0: 1.5, 1: 0.0, 2: 1.5},
            3: {0: 4.0, 1: 1.5, 2: 0.0},
        },
        elasticity_factor=0.0,
        randomize_demand=True,
        seed=23,
    ),
    "hard": TaskConfig(
        task_id="adaptive-pricing-hard",
        name="Elastic Demand Revenue Optimization",
        difficulty="hard",
        objective=(
            "Balance revenue and elasticity by matching prices to demand while limiting"
            " customer churn from overpricing."
        ),
        episode_length=18,
        demand_pattern=[3, 3, 2, 1, 2, 3, 1, 1, 2, 3, 2, 1, 3, 2, 1, 2, 3, 1],
        price_points=(6.0, 10.0, 14.0),
        base_customers={1: 12, 2: 22, 3: 32},
        price_penalties=(0, 5, 12),
        transition_penalty=1.5,
        mismatch_penalty={
            1: {0: 0.0, 1: 2.0, 2: 5.0},
            2: {0: 2.0, 1: 0.0, 2: 2.0},
            3: {0: 5.0, 1: 2.0, 2: 0.0},
        },
        elasticity_factor=1.35,
        randomize_demand=True,
        seed=37,
    ),
}


TASK_ORDER = ["easy", "medium", "hard"]


def get_task(task_name: str) -> TaskConfig:
    if task_name not in TASKS:
        raise KeyError(f"Unknown task '{task_name}'. Expected one of: {', '.join(TASK_ORDER)}")
    return TASKS[task_name]
