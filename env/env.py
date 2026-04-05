from __future__ import annotations

import random
from typing import Any, Dict, Optional, Tuple

from .graders import grade_episode, theoretical_step_bounds
from .models import Action, Observation, Reward
from .tasks import TaskConfig, get_task


class AdaptivePricingEnvironment:
    def __init__(self, task_name: str) -> None:
        self.task_name = task_name
        self.task: TaskConfig = get_task(task_name)
        self._rng = random.Random(self.task.seed)
        self._demand_sequence = list(self.task.demand_pattern)
        self._time_step = 0
        self._last_price = self.task.price_points[1]
        self._last_action = 1
        self._total_reward = 0.0
        self._done = False

    def reset(self, seed: Optional[int] = None) -> Observation:
        self._rng = random.Random(self.task.seed if seed is None else seed)
        self._demand_sequence = list(self.task.demand_pattern)
        if self.task.randomize_demand:
            self._rng.shuffle(self._demand_sequence)
        self._time_step = 0
        self._last_price = self.task.price_points[1]
        self._last_action = 1
        self._total_reward = 0.0
        self._done = False
        return self.state()

    def state(self) -> Observation:
        index = min(self._time_step, self.task.episode_length - 1)
        demand_level = self._demand_sequence[index]
        return Observation(
            demand_level=demand_level,
            time_step=self._time_step,
            last_price=self._last_price,
            task_id=self.task.task_id,
        )

    def step(self, action: Action | Dict[str, Any]) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        if self._done:
            raise RuntimeError("Episode already completed. Call reset() before taking more actions.")

        parsed_action = action if isinstance(action, Action) else Action.model_validate(action)
        demand_level = self._demand_sequence[self._time_step]
        price = self.task.price_points[parsed_action.price_level]

        customers = self.task.base_customers[demand_level] - self.task.price_penalties[parsed_action.price_level]
        elasticity_penalty = 0
        if self.task.elasticity_factor > 0:
            elasticity_penalty = int(round((parsed_action.price_level ** 2) * self.task.elasticity_factor))
            customers -= elasticity_penalty

        customers = max(customers, 0)
        revenue = round(price * customers, 4)

        mismatch_penalty = self.task.mismatch_penalty[demand_level][parsed_action.price_level]
        transition_penalty = (
            self.task.transition_penalty if parsed_action.price_level != self._last_action else 0.0
        )
        total_penalty = round(mismatch_penalty + transition_penalty + elasticity_penalty, 4)

        min_step_reward, max_step_reward = theoretical_step_bounds(self.task)
        raw_step_reward = max(revenue - total_penalty, min_step_reward)
        normalized_reward = 0.0
        if max_step_reward > min_step_reward:
            normalized_reward = (raw_step_reward - min_step_reward) / (max_step_reward - min_step_reward)

        reward = Reward(
            reward=round(min(max(normalized_reward, 0.0), 1.0), 6),
            revenue=revenue,
            customers=customers,
            penalty=total_penalty,
            price=price,
        )

        self._total_reward += raw_step_reward
        self._last_price = price
        self._last_action = parsed_action.price_level
        self._time_step += 1
        self._done = self._time_step >= self.task.episode_length

        if not self._done:
            observation = self.state()
        else:
            observation = Observation(
                demand_level=self._demand_sequence[-1],
                time_step=self._time_step,
                last_price=self._last_price,
                task_id=self.task.task_id,
            )

        info = {
            "task_name": self.task.name,
            "objective": self.task.objective,
            "raw_step_reward": round(raw_step_reward, 6),
            "total_raw_reward": round(self._total_reward, 6),
            "episode_score": self.score(),
        }
        return observation, reward, self._done, info

    def score(self) -> float:
        return grade_episode(self._total_reward, self.task_name)
