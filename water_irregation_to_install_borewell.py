
import numpy as np
import random
import math

# --------------------------------
# 1. Agricultural field dimensions
# --------------------------------

FIELD_WIDTH = 100
FIELD_HEIGHT = 100

GRID_SIZE = 11

# Groundwater suitability scores
# Higher score = better location
# These are SAMPLE values, not actual groundwater measurements.

suitability = np.array([
    [30, 35, 40, 45, 50, 55, 60, 65, 60, 55, 50],
    [35, 40, 45, 50, 55, 60, 65, 70, 65, 60, 55],
    [40, 45, 50, 55, 60, 65, 75, 80, 70, 65, 60],
    [45, 50, 55, 60, 70, 75, 85, 90, 80, 70, 65],
    [40, 50, 60, 70, 75, 80, 90, 95, 85, 75, 65],
    [35, 45, 55, 65, 75, 85, 95, 98, 90, 80, 70],
    [30, 40, 50, 60, 70, 80, 90, 95, 85, 75, 65],
    [25, 35, 45, 55, 65, 75, 85, 90, 80, 70, 60],
    [20, 30, 40, 50, 60, 70, 75, 80, 75, 65, 55],
    [25, 35, 45, 55, 60, 65, 70, 75, 70, 60, 50],
    [20, 30, 40, 50, 55, 60, 65, 70, 65, 55, 45]
])

# --------------------------------
# 2. Cuckoo Search parameters
# --------------------------------

NUM_NESTS = 25
MAX_ITERATIONS = 100

PA = 0.25          # Probability of abandoning nests
ALPHA = 0.01       # Step size
BETA = 1.5         # Levy flight parameter

# --------------------------------
# 3. Fitness function
# --------------------------------

def fitness(position):

    x, y = position

    # Convert coordinates into grid indices
    col = int(round(x / FIELD_WIDTH * (GRID_SIZE - 1)))
    row = int(round(y / FIELD_HEIGHT * (GRID_SIZE - 1)))

    col = max(0, min(col, GRID_SIZE - 1))
    row = max(0, min(row, GRID_SIZE - 1))

    # Return groundwater suitability
    return suitability[row][col]


# --------------------------------
# 4. Levy flight calculation
# --------------------------------

def levy_flight():

    sigma = (
        math.gamma(1 + BETA) *
        math.sin(math.pi * BETA / 2) /
        (
            math.gamma((1 + BETA) / 2) *
            BETA *
            2 ** ((BETA - 1) / 2)
        )
    ) ** (1 / BETA)

    u = np.random.normal(0, sigma, 2)
    v = np.random.normal(0, 1, 2)

    step = u / (np.abs(v) ** (1 / BETA))

    return step


# --------------------------------
# 5. Initialize random nests
# --------------------------------

nests = np.random.uniform(
    low=0,
    high=100,
    size=(NUM_NESTS, 2)
)

fitness_values = np.array([
    fitness(nest) for nest in nests
])

best_index = np.argmax(fitness_values)

best_nest = nests[best_index].copy()
best_fitness = fitness_values[best_index]

# --------------------------------
# 6. Cuckoo Search Optimization
# --------------------------------

for iteration in range(MAX_ITERATIONS):

    # Generate new solutions using Levy flight
    for i in range(NUM_NESTS):

        step = levy_flight()

        new_nest = (
            nests[i] +
            ALPHA * step * (nests[i] - best_nest)
        )

        # Keep location inside field boundaries
        new_nest = np.clip(new_nest, 0, 100)

        new_fitness = fitness(new_nest)

        # Replace random nest if new solution is better
        j = random.randint(0, NUM_NESTS - 1)

        if new_fitness > fitness_values[j]:

            nests[j] = new_nest
            fitness_values[j] = new_fitness

    # Abandon poor nests
    abandon_count = int(PA * NUM_NESTS)

    worst_indices = np.argsort(fitness_values)[:abandon_count]

    for j in worst_indices:

        nests[j] = np.random.uniform(0, 100, 2)

        fitness_values[j] = fitness(nests[j])

    # Update best solution
    best_index = np.argmax(fitness_values)

    if fitness_values[best_index] > best_fitness:

        best_fitness = fitness_values[best_index]
        best_nest = nests[best_index].copy()

    print(
        "Iteration:", iteration + 1,
        "Best Suitability:", best_fitness
    )

# --------------------------------
# 7. Display best borewell location
# --------------------------------

x, y = best_nest

print("\n------ OPTIMIZATION RESULT ------")

print("Best Borewell Location:")
print("X Coordinate:", round(x, 2), "meters")
print("Y Coordinate:", round(y, 2), "meters")

print("Groundwater Suitability Score:",
      best_fitness, "/ 100")

print("\nRecommended borewell installation location:")
print("(", round(x, 2), ",", round(y, 2), ")")
