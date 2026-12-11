# Bucket-Clearing-Robot-Evolutionary-Robotics
This project evolves an artificial neural network (ANN) that controls a simple mobile robot. The robot pushes a random number of randomly placed buckets out of an arena through the gaps in its outer wall.

## Controller and genotype

- Encode the controller as a 13 × 2 matrix of 26 real-valued genes. The 13 rows account for 12 inputs and one bias term, and the two columns correspond to the two ANN outputs.
- Use the genotype directly as the ANN weight matrix. Start with a memoryless controller to keep the design simple and revisit it if necessary.
- The exact ordering of the weight and bias genes is still open.

## Fitness function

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

The bucket-progress term rewards partial completion of the task. For each bucket, let `d_initial` and `d_final` denote its initial and final distances to the nearest exit-gap center, respectively. Its progress score is computed as follows:

```text
progress = 1                                            if the bucket was cleared
progress = clip((d_initial - d_final) / d_initial, 0, 1) otherwise, if d_initial > 1e-6
progress = 0                                            otherwise
```

The term `p` is the mean of these scores over all initially spawned buckets (zero if there are none). The approach reward is computed once per episode based on the closest approach, preventing repeated approaches from accumulating additional reward.

The outside penalty is zero if the robot stays inside the arena and `2 + 3 * (o / T)` if it exits. Wall contact and inactivity are penalized proportionally to their duration. A full episode spent idle incurs a 1-point penalty.

The theoretical upper bound of the episode fitness is `5 + 0.3 + 0.3 + 1 = 6.6`, assuming all reward terms reach their maximum and no penalties are incurred.

An individual can be evaluated across multiple seeded arena scenarios. The episode fitness scores are aggregated using the mean by default; median and minimum aggregation are also supported.

## Evolutionary operators

- **Parent selection** uses rank-based selection.
- **Survivor selection** uses the `(μ + λ)` scheme. Select the best `μ` individuals from the combined pool of `μ` parents and `λ` offspring.
- **Crossover** uses arithmetic crossover. Compare runs with and without crossover to assess its effect.
- **Mutation** adds zero-mean Gaussian noise with standard deviation `σ/20`, where `σ` is the standard deviation of the zero-mean weight initialization. The small step size preserves useful weights while allowing cumulative changes across generations.

## Provisional run settings

| Setting | Provisional value |
| --- | ---: |
| Population size | 50 |
| Number of generations | 50 |

The evaluation episode count and duration, rank-selection parameters, offspring count, crossover rate, mutation rate, and initialization standard deviation still need values.
