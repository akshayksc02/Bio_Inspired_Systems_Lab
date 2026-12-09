import random

# --- Global Parameters ---
NUM_PARTICLES = 6      # N
MAX_ITERATIONS = 100   # T
LOWER_BOUND = -1000.0
UPPER_BOUND = 1000.0
W = 0.7                # Inertia weight
C1 = 0.3               # Cognitive coefficient
C2 = 0.3               # Social coefficient

# 1. Define Fitness Function: f(x) = x^2
def fitness_function(x):
    return x ** 2

# 2. Main Particle Swarm Optimization (Minimization)
def particle_swarm_optimization():
    # Initialize particles with random positions and velocities
    positions = [random.uniform(LOWER_BOUND, UPPER_BOUND) for _ in range(NUM_PARTICLES)]
    velocities = [random.uniform(-1.0, 1.0) for _ in range(NUM_PARTICLES)]

    # Initialize personal best (pbest) and its fitness
    pbest_positions = list(positions)
    pbest_fitness = [fitness_function(x) for x in positions]

    # Initialize global best (gbest) and its fitness
    best_index = pbest_fitness.index(min(pbest_fitness))
    gbest_position = pbest_positions[best_index]
    gbest_fitness = pbest_fitness[best_index]

    # Repeat until max iterations reached
    for iteration in range(1, MAX_ITERATIONS + 1):
        for i in range(NUM_PARTICLES):
            r1 = random.random()
            r2 = random.random()

            # Update velocity
            velocities[i] = (
                W * velocities[i]
                + C1 * r1 * (pbest_positions[i] - positions[i])
                + C2 * r2 * (gbest_position - positions[i])
            )

            # Update position and keep within search space boundaries
            positions[i] += velocities[i]
            positions[i] = max(LOWER_BOUND, min(UPPER_BOUND, positions[i]))

            # Calculate new fitness
            current_fitness = fitness_function(positions[i])

            # Update pbest (change '<' to '>' for maximization)
            if current_fitness < pbest_fitness[i]:
                pbest_positions[i] = positions[i]
                pbest_fitness[i] = current_fitness

                # Update gbest (change '<' to '>' for maximization)
                if current_fitness < gbest_fitness:
                    gbest_position = positions[i]
                    gbest_fitness = current_fitness

        if iteration == 1 or iteration % 10 == 0:
            print(f"Iteration {iteration:3d}/{MAX_ITERATIONS} | gbest: {gbest_position:.6f} | Fitness: {gbest_fitness:.6f}")

    # Display the best solution
    print("\n--- Final Result ---")
    print(f"Best Solution (gbest): {gbest_position:.6f}")
    print(f"Best Fitness f(gbest): {gbest_fitness:.6f}")

if __name__ == "__main__":
    particle_swarm_optimization()