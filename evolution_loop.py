import time

import numpy as np
import yaml
import matplotlib.pyplot as plt
from ann import ANN
from fitness import evaluate_individual
from selection import selection
from mutation import mutate
from concurrent.futures import ProcessPoolExecutor
import os

def _eval_worker(args):
    individual, cfg, seeds = args
    return evaluate_individual(individual, cfg, seeds)

with open("config.yaml") as f:
    config = yaml.safe_load(f)

evolution_config = config["evolution"]
EVOLUTION_SEED = evolution_config["seed"]
population_size = evolution_config["population_size"]
Generations = evolution_config["generations"]
mu_ratio = evolution_config["mu_ratio"]
mu = max(2, round(population_size * mu_ratio))  # Number of elites kept unchanged
lambda_ = population_size - mu  # Number of children made by crossover each generation
episodes_per_eval = 3  # Arena layouts each robot is tested on per generation

# ANN initialization, parent selection, and mutation use NumPy's global RNG.
np.random.seed(EVOLUTION_SEED)
rng = np.random.default_rng(EVOLUTION_SEED)
population = [ANN() for _ in range(population_size)]

History = []
Best_ANN = None
best_fitness_ever = -np.inf

plt.ion()

start_time = time.perf_counter()
with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
    for generation in range(Generations):
        # Same seeds for every individual this generation, so the comparison is fair
        episode_seeds = rng.integers(0, 1_000_000, size=episodes_per_eval).tolist()

        tasks = [(ind, config, episode_seeds) for ind in population]
        results = list(pool.map(_eval_worker, tasks))

        fitness = np.array([r[0] for r in results], dtype=float)
        buckets_cleared = np.array(
            [np.mean([ep["buckets_out"] for ep in r[1]]) for r in results],
            dtype=float,
        )
        clear_rate = np.array(
            [
                np.mean([ep["buckets_out"] / ep["total_buckets"] for ep in r[1]])
                for r in results
            ],
            dtype=float,
        )
        # All individuals share the same episode_seeds, so total buckets per episode is identical
        avg_total_buckets = float(np.mean([ep["total_buckets"] for ep in results[0][1]]))
        # Store the best ANN seen so far
        best_idx = int(np.argmax(fitness))
        if fitness[best_idx] > best_fitness_ever:
            best_fitness_ever = fitness[best_idx]
            Best_ANN = ANN()
            Best_ANN.weights = population[best_idx].weights.copy()

        # New generation: mu elites followed by lambda_ crossover children
        new_generation = selection(fitness, population, mu, lambda_)

        # Mutate only the children so the elites survive unchanged
        for child in new_generation[mu:]:
            child.weights = mutate(child.weights, mutation_rate=0.2, std=0.13)

        print(
            f"Generation {generation}: avg fitness = {fitness.mean():.6g}, "
            f"best fitness = {fitness[best_idx]:.6g}, "
            f"buckets cleared per episode: population avg = {buckets_cleared.mean():.3f}, "
            f"top-scoring controller = {buckets_cleared[best_idx]:.3f}"
        )

        History.append([
            generation,
            fitness.mean(),
            fitness[best_idx],
            buckets_cleared.mean(),
            buckets_cleared[best_idx],
            avg_total_buckets,
            clear_rate.mean(),
            clear_rate[best_idx],
        ])

        population = new_generation

# Endloop
elapsed = time.perf_counter() - start_time
mins, secs = divmod(elapsed,60)
hours, mins = divmod(mins, 60)
print(f"Total evolution time : {int(hours):02d}h {int(mins):02d}m {secs:05.2f}s ({elapsed:.2f}s)")
# Plotting
h = np.array(History)
plt.clf()
plt.plot(h[:, 0], h[:, 1], label='Average Fitness')
plt.plot(h[:, 0], h[:, 2], label='Best Fitness')
plt.xlabel('Generation')
plt.ylabel('Fitness')
plt.title('Fitness over Generations')
plt.legend()
plt.pause(0.01)
# saving the history in a CSV file
np.savetxt(
    "fitness_history.csv",
    h,
    delimiter=",",
    header="gen,avg,best,avg_buckets,top_scoring_buckets,avg_total_buckets,avg_clear_rate,top_clear_rate",
    comments="",
)

# saving the best ANN model
np.save('best_ann_model.npy', Best_ANN.weights)

plt.ioff()
plt.show()
