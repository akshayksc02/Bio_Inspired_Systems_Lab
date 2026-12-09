import random
import math

# --- Global Parameters ---
NUM_NESTS = 10         # n
MAX_ITERATIONS = 100
PA = 0.25              # Discovery probability (pa)
ALPHA = 0.3            # Step size (alpha)
LOWER_BOUND = -100.0
UPPER_BOUND = 100.0
LAMBDA = 1.5           # Levy flight exponent

# 1. Define Objective Function: f(x, y) = x^2 + y^2
def fitness_function(pos):
    x, y = pos
    return x ** 2 + y ** 2

# Helper: Generate a Levy flight step (Mantegna's algorithm)
def levy_flight():
    sigma = (
        math.gamma(1 + LAMBDA)
        * math.sin(math.pi * LAMBDA / 2)
        / (math.gamma((1 + LAMBDA) / 2) * LAMBDA * (2 ** ((LAMBDA - 1) / 2)))
    ) ** (1 / LAMBDA)

    u = random.gauss(0, sigma)
    v = random.gauss(0, 1)
    step = u / (abs(v) ** (1 / LAMBDA))
    return step

# Helper: Keep solution within given bounds
def keep_within_bounds(pos):
    x = max(LOWER_BOUND, min(UPPER_BOUND, pos[0]))
    y = max(LOWER_BOUND, min(UPPER_BOUND, pos[1]))
    return [x, y]

# 2. Main Cuckoo Search Algorithm
def cuckoo_search():
    # Randomly initialize positions of all cuckoo nests
    nests = [
        [random.uniform(LOWER_BOUND, UPPER_BOUND), random.uniform(LOWER_BOUND, UPPER_BOUND)]
        for _ in range(NUM_NESTS)
    ]

    # Evaluate fitness
    fitness = [fitness_function(pos) for pos in nests]

    # Find the best nest (minimum fitness)
    best_idx = fitness.index(min(fitness))
    best_solution = list(nests[best_idx])
    best_fitness = fitness[best_idx]

    # Repeat until stopping condition is satisfied
    for iteration in range(1, MAX_ITERATIONS + 1):
        # For each cuckoo
        for i in range(NUM_NESTS):
            # a) Generate a new solution using Levy flight
            step_x = ALPHA * levy_flight() * (nests[i][0] - best_solution[0])
            step_y = ALPHA * levy_flight() * (nests[i][1] - best_solution[1])
            new_solution = [nests[i][0] + step_x, nests[i][1] + step_y]

            # b) Keep the new solution within given bounds
            new_solution = keep_within_bounds(new_solution)

            # c) Evaluate new fitness
            new_fitness = fitness_function(new_solution)

            # d) Randomly select a nest (j)
            j = random.randint(0, NUM_NESTS - 1)

            # e) Replace j if new solution is better
            if new_fitness < fitness[j]:
                nests[j] = new_solution
                fitness[j] = new_fitness

        # Abandon a fraction (pa) of nests by generating new solutions
        for i in range(NUM_NESTS):
            if random.random() < PA:
                nests[i] = [
                    random.uniform(LOWER_BOUND, UPPER_BOUND),
                    random.uniform(LOWER_BOUND, UPPER_BOUND)
                ]
                # Evaluate fitness of new nests
                fitness[i] = fitness_function(nests[i])

        # Find the current best nest
        current_best_idx = fitness.index(min(fitness))
        current_best_solution = nests[current_best_idx]
        current_best_fitness = fitness[current_best_idx]

        # Update global best if improved
        if current_best_fitness < best_fitness:
            best_solution = list(current_best_solution)
            best_fitness = current_best_fitness

        if iteration == 1 or iteration % 10 == 0:
            print(
                f"Iteration {iteration:3d}/{MAX_ITERATIONS} | "
                f"Best (x, y): ({best_solution[0]:.6f}, {best_solution[1]:.6f}) | "
                f"Fitness: {best_fitness:.6f}"
            )

    # Output
    print("\n--- Final Result ---")
    print(f"Best Solution (x, y): ({best_solution[0]:.6f}, {best_solution[1]:.6f})")
    print(f"Minimum Fitness: {best_fitness:.6f}")

if __name__ == "__main__":
    cuckoo_search()