import random

# --- Global Parameters ---
GRID_ROWS = 4
GRID_COLS = 4
NUM_CELLS = GRID_ROWS * GRID_COLS
MAX_ITERATIONS = 100
LOWER_BOUND = -100.0
UPPER_BOUND = 100.0
STEP_SIZE = 0.25

# 1. Define Objective Function: f(x, y) = x^2 + y^2
def fitness_function(pos):
    x, y = pos
    return x ** 2 + y ** 2

# Helper: Identify adjacent neighbors (Von Neumann: up, down, left, right)
def get_neighbors(r, c):
    return [
        ((r - 1) % GRID_ROWS, c),
        ((r + 1) % GRID_ROWS, c),
        (r, (c - 1) % GRID_COLS),
        (r, (c + 1) % GRID_COLS),
    ]

# Helper: Keep position within bounds
def keep_within_bounds(pos):
    x = max(LOWER_BOUND, min(UPPER_BOUND, pos[0]))
    y = max(LOWER_BOUND, min(UPPER_BOUND, pos[1]))
    return [x, y]

# 2. Main Parallel Cellular Algorithm
def parallel_cellular_algorithm():
    # Randomly initialize positions of all cells in the 2D grid
    grid = [
        [
            [random.uniform(LOWER_BOUND, UPPER_BOUND), random.uniform(LOWER_BOUND, UPPER_BOUND)]
            for _ in range(GRID_COLS)
        ]
        for _ in range(GRID_ROWS)
    ]

    # Evaluate initial fitness for each cell
    fitness = [
        [fitness_function(grid[r][c]) for c in range(GRID_COLS)]
        for r in range(GRID_ROWS)
    ]

    # Identify initial best cell
    best_pos = list(grid[0][0])
    best_fitness = fitness[0][0]
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            if fitness[r][c] < best_fitness:
                best_fitness = fitness[r][c]
                best_pos = list(grid[r][c])

    # Repeat until max iterations reached
    for iteration in range(1, MAX_ITERATIONS + 1):
        new_grid = [[None for _ in range(GRID_COLS)] for _ in range(GRID_ROWS)]

        # Update all cells in parallel (synchronous update)
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                # a) Identify neighboring cells
                neighbors = get_neighbors(r, c)

                # b) Gather neighbor states and find the best neighbor
                best_nb_pos = grid[r][c]
                best_nb_fit = fitness[r][c]
                for nr, nc in neighbors:
                    if fitness[nr][nc] < best_nb_fit:
                        best_nb_fit = fitness[nr][nc]
                        best_nb_pos = grid[nr][nc]

                # c) Update cell state based on best neighbor + small local exploration
                curr_x, curr_y = grid[r][c]
                new_x = curr_x + STEP_SIZE * (best_nb_pos[0] - curr_x) + random.uniform(-1.5, 1.5)
                new_y = curr_y + STEP_SIZE * (best_nb_pos[1] - curr_y) + random.uniform(-1.5, 1.5)

                # d) Keep the new position within bounds
                candidate = keep_within_bounds([new_x, new_y])

                # Keep candidate if it improves the cell's fitness
                if fitness_function(candidate) < fitness[r][c]:
                    new_grid[r][c] = candidate
                else:
                    new_grid[r][c] = list(grid[r][c])

        # Replace old grid with updated cells and evaluate fitness
        grid = new_grid
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                fitness[r][c] = fitness_function(grid[r][c])

                # Update the best cell in the grid
                if fitness[r][c] < best_fitness:
                    best_fitness = fitness[r][c]
                    best_pos = list(grid[r][c])

        if iteration == 1 or iteration % 10 == 0:
            print(
                f"Iteration {iteration:3d}/{MAX_ITERATIONS} | "
                f"Best (x, y): ({best_pos[0]:.4f}, {best_pos[1]:.4f}) | "
                f"Fitness: {best_fitness:.6f}"
            )

    # Output
    print("\n--- Final Result ---")
    print(f"Best Solution (Position of Best Cell): ({best_pos[0]:.6f}, {best_pos[1]:.6f})")
    print(f"Optimum Fitness: {best_fitness:.6f}")

if __name__ == "__main__":
    parallel_cellular_algorithm()