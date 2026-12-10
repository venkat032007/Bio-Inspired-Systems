
import random

# Grid size
ROWS = 8
COLS = 8

# 0 = Free path, 1 = Obstacle
grid = [[0 for _ in range(COLS)] for _ in range(ROWS)]

# Obstacles
obstacles = [
    (1, 2), (2, 2), (3, 2),
    (4, 4), (5, 4), (6, 4)
]

for r, c in obstacles:
    grid[r][c] = 1

# Robot starting position and charging station
start = (0, 0)
charging_station = (7, 7)

# ACO parameters
ants = 30
iterations = 100
alpha = 1.0
beta = 2.0
rho = 0.5
Q = 100

# Initial pheromone
pheromone = {}

# Possible movements
moves = [
    (-1, 0),  # Up
    (1, 0),   # Down
    (0, -1),  # Left
    (0, 1)    # Right
]


# Check valid position
def is_valid(pos):
    r, c = pos

    return (
        0 <= r < ROWS and
        0 <= c < COLS and
        grid[r][c] == 0
    )


# Get neighboring positions
def get_neighbors(pos, visited):
    neighbors = []

    for dr, dc in moves:
        new_pos = (pos[0] + dr, pos[1] + dc)

        if is_valid(new_pos) and new_pos not in visited:
            neighbors.append(new_pos)

    return neighbors


# Get edge pheromone
def get_pheromone(a, b):
    edge = tuple(sorted([a, b]))
    return pheromone.get(edge, 1.0)


# Heuristic: distance to charging station
def heuristic(pos):
    distance = (
        abs(pos[0] - charging_station[0]) +
        abs(pos[1] - charging_station[1])
    )

    return 1 / (distance + 1)


# Select next position using ACO probability
def select_next(current, neighbors):

    weights = []

    for neighbor in neighbors:
        tau = get_pheromone(current, neighbor) ** alpha
        eta = heuristic(neighbor) ** beta

        weights.append(tau * eta)

    return random.choices(
        neighbors,
        weights=weights,
        k=1
    )[0]


# Ant constructs a path to charging station
def construct_path():

    current = start
    path = [start]
    visited = {start}

    for _ in range(ROWS * COLS):

        if current == charging_station:
            return path

        neighbors = get_neighbors(current, visited)

        if not neighbors:
            return None

        next_pos = select_next(current, neighbors)

        path.append(next_pos)
        visited.add(next_pos)
        current = next_pos

    return None


# Update pheromone values
def update_pheromone(paths):

    # Evaporation
    for edge in pheromone:
        pheromone[edge] *= (1 - rho)

    # Deposit pheromone on successful paths
    for path in paths:

        if path is None:
            continue

        distance = len(path) - 1
        deposit = Q / distance

        for i in range(len(path) - 1):

            edge = tuple(sorted([
                path[i],
                path[i + 1]
            ]))

            pheromone[edge] = (
                pheromone.get(edge, 1.0) + deposit
            )


# Main ACO algorithm
best_path = None
best_distance = float('inf')

for iteration in range(iterations):

    paths = []

    for ant in range(ants):

        path = construct_path()
        paths.append(path)

        if path is not None:

            distance = len(path) - 1

            if distance < best_distance:
                best_distance = distance
                best_path = path

    update_pheromone(paths)

    if iteration % 10 == 0:
        print("Iteration:", iteration,
              "Best Distance:", best_distance)


# Robot movement simulation
if best_path is not None:

    # Outbound journey
    print("\n1. ROBOT MOVING TO CHARGING STATION")

    for position in best_path:
        print(position, end=" -> ")

    print("\nRobot reached charging station!")

    # Charging simulation
    print("\n2. ROBOT CHARGING...")
    battery = 100
    print("Battery before charging:", battery, "%")

    battery = 100
    print("Battery after charging:", battery, "%")

    # Return journey
    return_path = best_path[::-1]

    print("\n3. ROBOT RETURNING TO START")

    for position in return_path:
        print(position, end=" -> ")

    print("\nRobot returned to original position!")

    # Total distance
    return_distance = len(return_path) - 1
    total_distance = best_distance + return_distance

    print("\n4. FINAL RESULT")
    print("Distance to charger:", best_distance)
    print("Distance returning:", return_distance)
    print("Total round-trip distance:", total_distance)

    # Display grid
    print("\n5. ROBOT PATH")

    for r in range(ROWS):

        for c in range(COLS):

            pos = (r, c)

            if pos == start:
                print("S", end=" ")

            elif pos == charging_station:
                print("C", end=" ")

            elif grid[r][c] == 1:
                print("#", end=" ")

            elif pos in best_path:
                print("*", end=" ")

            else:
                print(".", end=" ")

        print()

else:
    print("No valid path to charging station found!")
