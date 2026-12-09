import random

# --- Global Parameters ---
NUM_WOLVES = 8
MAX_ITERATIONS = 100
DIM = 3
LOWER_BOUND = -100.0
UPPER_BOUND = 100.0

# 1. Define Objective Function: Sphere function f(x) = sum(x_i^2)
def fitness_function(position):
    return sum(x ** 2 for x in position)

# 2. Main Grey Wolf Optimizer
def grey_wolf_optimizer():
    # Randomly initialize positions of all wolves
    wolves = [
        [random.uniform(LOWER_BOUND, UPPER_BOUND) for _ in range(DIM)]
        for _ in range(NUM_WOLVES)
    ]

    # Evaluate initial fitness
    fitness = [fitness_function(w) for w in wolves]

    # Identify Alpha, Beta, and Delta (top 3 best wolves)
    sorted_indices = sorted(range(NUM_WOLVES), key=lambda i: fitness[i])
    alpha_pos = list(wolves[sorted_indices[0]])
    alpha_score = fitness[sorted_indices[0]]
    beta_pos = list(wolves[sorted_indices[1]])
    delta_pos = list(wolves[sorted_indices[2]])

    # Repeat until max iterations reached
    for iteration in range(1, MAX_ITERATIONS + 1):
        # Parameter 'a' decreases linearly from 2 to 0
        a = 2.0 - iteration * (2.0 / MAX_ITERATIONS)

        for i in range(NUM_WOLVES):
            for d in range(DIM):
                # Distance and position update from Alpha
                r1, r2 = random.random(), random.random()
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = abs(C1 * alpha_pos[d] - wolves[i][d])
                X1 = alpha_pos[d] - A1 * D_alpha

                # Distance and position update from Beta
                r1, r2 = random.random(), random.random()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * beta_pos[d] - wolves[i][d])
                X2 = beta_pos[d] - A2 * D_beta

                # Distance and position update from Delta
                r1, r2 = random.random(), random.random()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * delta_pos[d] - wolves[i][d])
                X3 = delta_pos[d] - A3 * D_delta

                # Update wolf position and keep within bounds
                new_pos = (X1 + X2 + X3) / 3.0
                wolves[i][d] = max(LOWER_BOUND, min(UPPER_BOUND, new_pos))

        # Evaluate fitness of all wolves
        fitness = [fitness_function(w) for w in wolves]

        # Update Alpha, Beta, and Delta
        sorted_indices = sorted(range(NUM_WOLVES), key=lambda i: fitness[i])
        if fitness[sorted_indices[0]] < alpha_score:
            alpha_pos = list(wolves[sorted_indices[0]])
            alpha_score = fitness[sorted_indices[0]]
        beta_pos = list(wolves[sorted_indices[1]])
        delta_pos = list(wolves[sorted_indices[2]])

        if iteration == 1 or iteration % 10 == 0:
            formatted_pos = ", ".join(f"{x:.4f}" for x in alpha_pos)
            print(f"Iteration {iteration:3d}/{MAX_ITERATIONS} | Alpha: ({formatted_pos}) | Fitness: {alpha_score:.6f}")

    # Output
    formatted_pos = ", ".join(f"{x:.6f}" for x in alpha_pos)
    print("\n--- Final Result ---")
    print(f"Best Solution (Alpha Position): ({formatted_pos})")
    print(f"Minimum Fitness (Alpha Fitness): {alpha_score:.6f}")

if __name__ == "__main__":
    grey_wolf_optimizer()