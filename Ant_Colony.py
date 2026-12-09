import random

# --- Global Parameters ---
DISTANCES = [
    [0,  29, 20, 21, 16, 31, 10, 12,  4, 31],
    [29,  0, 15, 29, 28, 40, 72, 21, 29, 41],
    [20, 15,  0, 15, 14, 25, 81,  9, 23, 27],
    [21, 29, 15,  0,  4, 12, 92, 12, 25, 13],
    [16, 28, 14,  4,  0, 16, 94,  9, 20, 16],
    [31, 40, 25, 12, 16,  0, 95, 24, 36,  3],
    [10, 72, 81, 92, 94, 95,  0, 90, 10, 99],
    [12, 21,  9, 12,  9, 24, 90,  0, 15, 25],
    [ 4, 29, 23, 25, 20, 36, 10, 15,  0, 35],
    [31, 41, 27, 13, 16,  3, 99, 25, 35,  0]
]
NUM_NODES = len(DISTANCES)
NUM_ANTS = 5
MAX_ITERATIONS = 50
INITIAL_PHEROMONE = 1.0
EVAPORATION_RATE = 0.3
ALPHA = 1.0   # Pheromone importance
BETA = 2.0    # Distance importance
Q = 100.0     # Pheromone deposit constant

# Initialize pheromone levels on all paths
pheromone = [[INITIAL_PHEROMONE for _ in range(NUM_NODES)] for _ in range(NUM_NODES)]

# 1. Select the next node based on pheromone levels and distance
def select_next_node(current_node, unvisited):
    probabilities = []
    for node in unvisited:
        tau = pheromone[current_node][node] ** ALPHA
        eta = (1.0 / DISTANCES[current_node][node]) ** BETA
        probabilities.append(tau * eta)

    total = sum(probabilities)
    probabilities = [p / total for p in probabilities]

    return random.choices(list(unvisited), weights=probabilities, k=1)[0]

# 2. Construct a full path for a single ant
def construct_path():
    start_node = random.randint(0, NUM_NODES - 1)
    path = [start_node]
    unvisited = set(range(NUM_NODES)) - {start_node}

    while unvisited:
        next_node = select_next_node(path[-1], unvisited)
        path.append(next_node)
        unvisited.remove(next_node)

    path.append(start_node)  # Return to starting node
    return path

# 3. Calculate total path length
def calculate_path_length(path):
    return sum(DISTANCES[path[i]][path[i + 1]] for i in range(len(path) - 1))

# 4. Main Ant Colony Optimization
def ant_colony_optimization():
    best_path = None
    best_length = float('inf')

    for iteration in range(1, MAX_ITERATIONS + 1):
        all_paths = []

        # Each ant constructs a path and calculates its length
        for _ in range(NUM_ANTS):
            path = construct_path()
            length = calculate_path_length(path)
            all_paths.append((path, length))

            # Identify the shortest path
            if length < best_length:
                best_length = length
                best_path = path

        # Evaporate pheromones on all paths
        for i in range(NUM_NODES):
            for j in range(NUM_NODES):
                pheromone[i][j] *= (1 - EVAPORATION_RATE)

        # Deposit additional pheromone on paths used by ants
        for path, length in all_paths:
            deposit = Q / length
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                pheromone[u][v] += deposit
                pheromone[v][u] += deposit

        if iteration == 1 or iteration % 10 == 0:
            print(f"Iteration {iteration:2d}/{MAX_ITERATIONS} | Best Path: {best_path} | Length: {best_length}")

    # Display the best path and its length
    print("\n--- Final Result ---")
    print(f"Best Path: {best_path}")
    print(f"Best Path Length: {best_length}")

if __name__ == "__main__":
    ant_colony_optimization()