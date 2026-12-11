
# Bucket-Clearing Robot

This project evolves a neural network that drives a simulated robot to push buckets through gaps in the arena walls. By default, each episode starts with 3–7 randomly placed buckets and runs for up to 60 seconds.

## Installation

From the repository root on Linux, create a virtual environment with Python 3.12 and install the pinned dependencies from `requirements.txt`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

- **Watch the included controller:** `python run_arena.py` opens a Pygame window and runs one episode using `best_ann_model.npy`.
- **Train a controller:** `python evolution_loop.py` runs evolution and plots fitness. It overwrites `best_ann_model.npy` and `fitness_history.csv` in the repository root. Run the replay command again to watch the new controller.

Both commands read arena settings from `config.yaml`.

## Controller and evolution

- The memoryless ANN maps 12 normalized sensor inputs to two wheel speeds using scaled `tanh` outputs. Its 2 × 13 weight matrix has one row per wheel, with the bias in the last column. Genes are initialized uniformly in `[-1, 1]`.
- The default run evaluates 40 controllers over 70 generations. Each generation uses the same three seeded arena layouts for all controllers and ranks them by mean episode fitness.
- The top 10 controllers carry over unchanged. Each of the 30 offspring selects two distinct parents from those elites, with selection weights decreasing linearly from 10 to 1 by rank.
- Every offspring uses BLX-α crossover with α = 0.2. Each gene is sampled independently and uniformly from the interval between its parent values, extended by 20% of their difference at both ends.
- Each offspring gene has a 20% chance of receiving zero-mean Gaussian noise with standard deviation 0.13.

## Fitness

The fitness of an individual in a single evaluation episode is computed as follows:

```text
fitness = 5 * (n / N) + 0.3 * (s / T) + 0.3 * a + p - w / T - i / T - outside_penalty
```

| Variable | Meaning |
| --- | --- |
| `n` | Number of buckets pushed outside the arena |
| `N` | Total number of buckets initially spawned in the arena |
| `s` | Seconds the robot spends actively moving a bucket |
| `a` | Fraction of the initial gap to the nearest bucket that the robot closes at its closest approach, clipped to [0, 1] |
| `p` | Mean normalized progress of all initially spawned buckets toward their nearest exit gaps, in [0, 1] |
| `w` | Seconds the robot spends touching a wall |
| `i` | Seconds when both the robot's linear speed and the speed at its rim from turning are below 0.02 m/s |
| `o` | Seconds the robot spends outside the arena |
| `T` | Episode time limit (60 seconds by default) |

Dividing by `N` normalizes the bucket-clearing reward across arenas with different bucket counts. If no buckets are spawned, the bucket-clearing reward is zero.

### Bucket progress

The bucket-progress term rewards partial completion of the task. For each bucket, let `d_initial` and `d_final` denote its initial and final distances to the nearest exit-gap center, respectively.

```text
progress = 1
    if the bucket was cleared

progress = clip((d_initial - d_final) / d_initial, 0, 1)
    otherwise, if d_initial > 1e-6

progress = 0
    otherwise
```

The term `p` is the mean of these scores over all initially spawned buckets (zero if there are none).

The approach reward is computed once per episode based on the closest approach, preventing repeated approaches from accumulating additional reward.

### Penalties

The outside penalty is computed as follows:

```text
outside_penalty = 2 + 3 * (o / T) if the robot exits
outside_penalty = 0               otherwise
```

Wall contact and inactivity are penalized proportionally to their duration. A full episode spent idle incurs a 1-point penalty.

### Fitness bounds and aggregation

The theoretical upper bound of the episode fitness is `5 + 0.3 + 0.3 + 1 = 6.6`, assuming all reward terms reach their maximum and no penalties are incurred.

An individual is evaluated across multiple seeded arena scenarios. The episode fitness scores are aggregated using the mean by default; median and minimum aggregation are also supported.
