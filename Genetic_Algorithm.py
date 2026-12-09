import random

# --- Global Parameters ---
POP_SIZE = 6
CROSSOVER_RATE = 0.7
MUTATION_RATE = 0.3
GENERATIONS = 100
LOWER_BOUND = 0
UPPER_BOUND = 1000

# 1. Define Fitness Function: f(x) = x^2
def fitness_function(x):
    return x ** 2

# 2. Selection (Tournament Selection)
def select_parent(population):
    tournament = random.sample(population, k=3)
    return max(tournament, key=fitness_function)

# 3. Crossover
def crossover(parent1, parent2):
    if random.random() < CROSSOVER_RATE:
        alpha = random.random()
        child1 = alpha * parent1 + (1 - alpha) * parent2
        child2 = (1 - alpha) * parent1 + alpha * parent2
        return child1, child2
    else:
        return parent1, parent2

# 4. Mutation
def mutate(child):
    if random.random() < MUTATION_RATE:
        child += random.uniform(-15.0, 15.0)
        child = max(LOWER_BOUND, min(UPPER_BOUND, child))
    return child

# 5. Main Genetic Algorithm
def genetic_algorithm():
    # Generate random initial population
    population = [random.uniform(LOWER_BOUND, UPPER_BOUND) for _ in range(POP_SIZE)]

    for gen in range(1, GENERATIONS + 1):
        new_population = []

        # Generate offsprings
        while len(new_population) < POP_SIZE:
            parent1 = select_parent(population)
            parent2 = select_parent(population)

            child1, child2 = crossover(parent1, parent2)

            child1 = mutate(child1)
            child2 = mutate(child2)

            new_population.extend([child1, child2])

        # Replace old population with new population
        population = new_population[:POP_SIZE]

        # Track progress
        if gen == 1 or gen % 10 == 0:
            best_in_gen = max(population, key=fitness_function)
            print(f"Generation {gen:3d}/{GENERATIONS} | Best x: {best_in_gen:.4f} | Best Fitness: {fitness_function(best_in_gen):.4f}")

    # Find and print the best solution
    best_solution = max(population, key=fitness_function)
    best_fitness = fitness_function(best_solution)

    print("\n--- Final Result ---")
    print(f"Best Solution (x): {best_solution:.4f}")
    print(f"Best Fitness f(x): {best_fitness:.4f}")

if __name__ == "__main__":
    genetic_algorithm()