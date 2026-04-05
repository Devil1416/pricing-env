from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

from openai import OpenAI

from env import Action, AdaptivePricingEnvironment
from env.graders import aggregate_scores
from env.tasks import TASK_ORDER, get_task


SYSTEM_PROMPT = (
    "You are a pricing optimization agent. Choose a price_level of 0, 1, or 2."
    " Return JSON only with the shape {\"price_level\": <int>}."
)


def build_client() -> Optional[OpenAI]:
    base_url = os.getenv("API_BASE_URL")
    api_key = os.getenv("HF_TOKEN")
    if not base_url or not api_key:
        return None
    return OpenAI(base_url=base_url, api_key=api_key, timeout=5.0)


def baseline_policy(observation: Dict[str, object]) -> Action:
    demand_level = int(observation["demand_level"])
    mapping = {1: 0, 2: 1, 3: 2}
    return Action(price_level=mapping.get(demand_level, 1))


def model_policy(
    client: Optional[OpenAI], model_name: str, observation: Dict[str, object], objective: str
) -> Action:
    if client is None:
        return baseline_policy(observation)
    try:
        response = client.responses.create(
            model=model_name,
            input=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"Task objective: {objective}\n"
                        f"Observation: {json.dumps(observation, sort_keys=True)}\n"
                        "Pick the best price level."
                    ),
                },
            ],
            temperature=0,
        )
        payload = response.output_text.strip()
        return Action.model_validate_json(payload)
    except Exception:
        return baseline_policy(observation)


def run_task(task_name: str, client: Optional[OpenAI], model_name: str) -> Dict[str, object]:
    env = AdaptivePricingEnvironment(task_name)
    task = get_task(task_name)
    observation = env.reset().model_dump()

    print(f"[START] task={task_name} objective={task.objective}")
    trace: List[Dict[str, object]] = []

    done = False
    final_info: Dict[str, object] = {}
    while not done:
        action = model_policy(client, model_name, observation, task.objective)
        next_observation, reward, done, info = env.step(action)
        final_info = info
        step_record = {
            "time_step": observation["time_step"],
            "observation": observation,
            "action": action.model_dump(),
            "reward": reward.model_dump(),
            "done": done,
        }
        trace.append(step_record)
        print(
            "[STEP] "
            + json.dumps(
                {
                    "task": task_name,
                    "time_step": observation["time_step"],
                    "action": action.model_dump(),
                    "reward": reward.reward,
                    "revenue": reward.revenue,
                    "customers": reward.customers,
                    "penalty": reward.penalty,
                },
                sort_keys=True,
            )
        )
        observation = next_observation.model_dump()

    final_score = env.score()
    result = {
        "task": task_name,
        "score": final_score,
        "steps": trace,
        "total_raw_reward": final_info.get("total_raw_reward", 0.0),
    }
    print(f"[END] task={task_name} score={final_score:.6f}")
    return result


def main() -> None:
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    client = build_client()
    results = [run_task(task_name, client, model_name) for task_name in TASK_ORDER]
    final_score = aggregate_scores(result["score"] for result in results)
    print(json.dumps({"final_score": final_score, "results": results}, indent=2))


if __name__ == "__main__":
    main()
