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

```text
fitness = 5 * (n / N) + 0.3 * (s / T) + 0.3 * a + p - w / T - i / T - outside_penalty
```

Here, `n / N` is the fraction of buckets cleared, `a` is the normalized closest approach to a bucket, and `p` is the mean normalized progress of all buckets toward their nearest exit, with full credit for cleared buckets. The terms `s`, `w`, and `i` are seconds spent moving a bucket, touching a wall, and idling, respectively. `T` is the episode time limit. If the robot exits, the penalty is `2 + 3 * (o / T)`, where `o` is time spent outside. Otherwise, the penalty is zero.
