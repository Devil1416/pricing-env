from __future__ import annotations

from typing import Iterable

from .tasks import TaskConfig, get_task


def theoretical_step_bounds(task: TaskConfig) -> tuple[float, float]:
    min_step_reward = 0.0
    max_price = max(task.price_points)
    max_customers = max(task.base_customers.values())
    max_penalty = max(
        max(level_penalties.values()) for level_penalties in task.mismatch_penalty.values()
    )
    max_step_revenue = max_price * max_customers
    max_total_penalty = max_penalty + task.transition_penalty + task.elasticity_factor * 4.0
    max_step_reward = max(max_step_revenue - max_total_penalty, 1.0)
    return min_step_reward, max_step_reward


def normalize_total_reward(total_reward: float, task: TaskConfig) -> float:
    min_step_reward, max_step_reward = theoretical_step_bounds(task)
    min_total = min_step_reward * task.episode_length
    max_total = max_step_reward * task.episode_length
    if max_total <= min_total:
        return 0.0
    normalized = (total_reward - min_total) / (max_total - min_total)
    return round(min(max(normalized, 0.0), 1.0), 6)


def grade_episode(total_reward: float, task_name: str) -> float:
    return normalize_total_reward(total_reward, get_task(task_name))


def aggregate_scores(scores: Iterable[float]) -> float:
    values = [float(score) for score in scores]
    if not values:
        return 0.0
    return round(sum(values) / len(values), 6)
