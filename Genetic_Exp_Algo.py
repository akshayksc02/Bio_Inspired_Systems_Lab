import random

# --- Global Parameters ---
POP_SIZE = 10          # N
NUM_GENES = 16         # Number of genes (bits) per sequence
MUTATION_RATE = 0.03
CROSSOVER_RATE = 0.7
MAX_GENERATIONS = 100
LOWER_BOUND = 0.0
UPPER_BOUND = 100.0

# 1. Define Objective Function: f(x) = x^2 (Maximization)
def fitness_function(x):
    return x ** 2

# 2. Gene Expression: Translate binary genetic sequence (genotype) into a real number (phenotype)
def express_gene(sequence):
    decimal_value = int("".join(str(bit) for bit in sequence), 2)
    max_decimal = (2 ** NUM_GENES) - 1
    return LOWER_BOUND + (decimal_value / max_decimal) * (UPPER_BOUND - LOWER_BOUND)

# 3. Roulette Wheel Selection
def roulette_wheel_selection(population, fitness_values):
    total_fitness = sum(fitness_values)
    if total_fitness == 0:
        return list(random.choice(population))
    pick = random.uniform(0, total_fitness)
    current = 0.0
    for seq, fit in zip(population, fitness_values):
        current += fit
        if current >= pick:
            return list(seq)
    return list(population[-1])

# 4. Single-Point Crossover
def crossover(parent1, parent2):
    if random.random() < CROSSOVER_RATE:
        point = random.randint(1, NUM_GENES - 1)
        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]
        return child1, child2
    return list(parent1), list(parent2)

# 5. Bit-Flip Mutation
def mutate(sequence):
    return [1 - bit if random.random() < MUTATION_RATE else bit for bit in sequence]

# 6. Main Gene Expression Algorithm
def gene_expression_algorithm():
    # Initialize population of N random genetic sequences (genotypes)
    population = [
        [random.randint(0, 1) for _ in range(NUM_GENES)]
        for _ in range(POP_SIZE)
    ]

    # Initial Gene Expression and Fitness Evaluation
    functional_solutions = [express_gene(seq) for seq in population]
    fitness_values = [fitness_function(sol) for sol in functional_solutions]

    # Identify initial best sequence
    best_idx = fitness_values.index(max(fitness_values))
    best_sequence = list(population[best_idx])
    best_solution = functional_solutions[best_idx]
    best_fitness = fitness_values[best_idx]

    # Repeat until max generations reached
    for gen in range(1, MAX_GENERATIONS + 1):
        new_population = []

        while len(new_population) < POP_SIZE:
            # a) Selection
            parent1 = roulette_wheel_selection(population, fitness_values)
            parent2 = roulette_wheel_selection(population, fitness_values)

            # b) Crossover
            child1, child2 = crossover(parent1, parent2)

            # c) Mutation
            child1 = mutate(child1)
            child2 = mutate(child2)

            new_population.extend([child1, child2])

        population = new_population[:POP_SIZE]

        # d) Gene Expression
        functional_solutions = [express_gene(seq) for seq in population]

        # e) Evaluate fitness
        fitness_values = [fitness_function(sol) for sol in functional_solutions]

        # f) Update Best Solution
        current_best_idx = fitness_values.index(max(fitness_values))
        if fitness_values[current_best_idx] > best_fitness:
            best_sequence = list(population[current_best_idx])
            best_solution = functional_solutions[current_best_idx]
            best_fitness = fitness_values[current_best_idx]

        if gen == 1 or gen % 10 == 0:
            print(f"Generation {gen:3d}/{MAX_GENERATIONS} | Best x: {best_solution:.4f} | Fitness: {best_fitness:.4f}")

    # Output
    print("\n--- Final Result ---")
    print(f"Best Genetic Sequence: {''.join(map(str, best_sequence))}")
    print(f"Best Functional Solution (x): {best_solution:.4f}")
    print(f"Optimum Fitness f(x): {best_fitness:.4f}")

if __name__ == "__main__":
    gene_expression_algorithm()