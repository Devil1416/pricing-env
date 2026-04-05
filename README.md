# Adaptive Pricing Environment

Adaptive Pricing Environment is a production-ready OpenEnv-compatible benchmark for dynamic pricing. It models how a business should adjust prices as demand changes over time, balancing short-term revenue against customer drop-off and price sensitivity. The environment is intentionally lightweight, deterministic, and easy to score, which makes it useful for hackathon demos, baseline agents, and reproducible evaluation pipelines.

## Why This Matters

Dynamic pricing is a real-world business problem faced by e-commerce teams, mobility platforms, airlines, hospitality operators, and subscription businesses. Pricing too low leaves money on the table, while pricing too high suppresses conversions and can damage long-term value. This environment captures that tradeoff in a clean discrete-action setting suitable for benchmarking adaptive agents.

## Environment Design

The environment exposes the standard OpenEnv-style APIs:

- `reset()`: starts a new episode with a deterministic task seed
- `step(action)`: applies a discrete pricing action and returns observation, reward, done, and metadata
- `state()`: returns the current observation without mutating the environment

### Observation

- `demand_level`: `1`, `2`, or `3`
- `time_step`: current episode step
- `last_price`: last absolute price charged
- `task_id`: stable task identifier

### Action

- `price_level`: `0` low, `1` medium, `2` high

### Reward

Each step computes:

- `revenue = price * customers`
- customer volume falls as price increases
- penalties are applied for poor pricing alignment and excessive switching
- the final step reward is normalized to `0.0-1.0`

Partial progress is preserved because agents still earn non-zero normalized reward for decent but suboptimal pricing decisions.

## Tasks

### 1. Easy: Static Demand Profit Maximization

Demand is stable throughout the episode. The agent should learn the most profitable fixed price for a medium-demand market without wasting reward on poor margins or unnecessary pricing changes.

### 2. Medium: Adaptive Pricing Under Demand Shifts

Demand varies over time using a deterministic shuffled sequence. The agent must adapt pricing as the market changes while avoiding excessive switching penalties.

### 3. Hard: Elastic Demand Revenue Optimization

Demand changes and overpricing causes stronger elasticity effects. The agent must balance larger ticket sizes against customer churn and more nuanced reward shaping.

## Repository Layout

```text
project/
├── env/
│   ├── __init__.py
│   ├── env.py
│   ├── graders.py
│   ├── models.py
│   └── tasks.py
├── inference.py
├── openenv.yaml
├── Dockerfile
├── requirements.txt
└── README.md
```

## Setup

### Local

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python inference.py
```

### Environment Variables

The baseline runner reads:

- `API_BASE_URL`
- `MODEL_NAME`
- `HF_TOKEN`

If the remote model call fails, the inference script falls back to a deterministic baseline policy so the environment remains runnable offline.

## Example Output

```text
[START] task=easy objective=Keep pricing aligned to a stable medium-demand market and avoid needless margin loss.
[STEP] {"action": {"price_level": 1}, "customers": 14, "penalty": 0.0, "revenue": 168.0, "reward": 0.741071, "task": "easy", "time_step": 0}
[END] task=easy score=0.741071
```

The final JSON payload includes per-task traces and an aggregate score across all three tasks.

## Docker

```bash
docker build -t adaptive-pricing-env .
docker run --rm -e MODEL_NAME=gpt-4o-mini adaptive-pricing-env
```

The container installs all dependencies, copies the full repository, and runs `python inference.py`.

## Hugging Face Space Compatibility

This repository is compatible with a lightweight Python Space because:

- dependencies are declared in `requirements.txt`
- the runtime is containerized with `Dockerfile`
- the environment metadata is declared in `openenv.yaml`
- inference has a single entrypoint with environment-based configuration

## Reproducible Scoring

Each task uses a fixed seed and deterministic demand sequence generation. Grading maps total raw reward into a stable `0-1` score using fixed theoretical reward bounds. This keeps benchmarking consistent across runs and model providers.

## Future Scope

- add inventory constraints and stockouts
- include competitor pricing signals in the observation
- extend actions from discrete tiers to continuous price bands
- support multi-product portfolio pricing
- benchmark multi-step planning and memory-augmented agents
