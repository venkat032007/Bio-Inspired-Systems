
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from concurrent.futures import ThreadPoolExecutor

# Grid size
SIZE = 50

# Disease parameters
INFECTION_RATE = 0.30
RECOVERY_TIME = 7
DAYS = 50

# Cell states
HEALTHY = 0
INFECTED = 1
RECOVERED = 2

# Initialize population
grid = np.zeros((SIZE, SIZE), dtype=int)
infection_days = np.zeros((SIZE, SIZE), dtype=int)

# Initially infect a few people
grid[SIZE//2, SIZE//2] = INFECTED
grid[SIZE//2 + 1, SIZE//2] = INFECTED

# Parallel update function
def update_rows(start, end, old_grid, old_days):

    new_grid = old_grid.copy()
    new_days = old_days.copy()

    for i in range(start, end):
        for j in range(SIZE):

            if old_grid[i, j] == INFECTED:

                new_days[i, j] += 1

                if new_days[i, j] >= RECOVERY_TIME:
                    new_grid[i, j] = RECOVERED

            elif old_grid[i, j] == HEALTHY:

                # Check 8 neighboring cells
                infected_neighbors = 0

                for di in [-1, 0, 1]:
                    for dj in [-1, 0, 1]:

                        ni = i + di
                        nj = j + dj

                        if (0 <= ni < SIZE and
                            0 <= nj < SIZE and
                            (di != 0 or dj != 0)):

                            if old_grid[ni, nj] == INFECTED:
                                infected_neighbors += 1

                # Infection probability
                probability = 1 - (
                    1 - INFECTION_RATE
                ) ** infected_neighbors

                if np.random.random() < probability:
                    new_grid[i, j] = INFECTED
                    new_days[i, j] = 0

    return start, end, new_grid[start:end], new_days[start:end]


# Parallel Cellular Automata simulation
def simulate():

    global grid, infection_days

    workers = 4
    chunk = SIZE // workers

    # Store population statistics
    healthy_count = []
    infected_count = []
    recovered_count = []

    for day in range(DAYS):

        old_grid = grid.copy()
        old_days = infection_days.copy()

        # Divide grid into parallel tasks
        ranges = [
            (i * chunk, (i + 1) * chunk)
            for i in range(workers)
        ]

        with ThreadPoolExecutor(max_workers=workers) as executor:

            futures = [
                executor.submit(
                    update_rows, start, end,
                    old_grid, old_days
                )
                for start, end in ranges
            ]

            for future in futures:

                start, end, updated, updated_days = future.result()

                grid[start:end] = updated
                infection_days[start:end] = updated_days

        # Count population states
        healthy_count.append(np.sum(grid == HEALTHY))
        infected_count.append(np.sum(grid == INFECTED))
        recovered_count.append(np.sum(grid == RECOVERED))

        print(
            f"Day {day + 1}: "
            f"Healthy={healthy_count[-1]}, "
            f"Infected={infected_count[-1]}, "
            f"Recovered={recovered_count[-1]}"
        )

    return healthy_count, infected_count, recovered_count
# Run simulation
H, I, R = simulate()
t disease statistics
plt.figure(figsize=(9, 5))

plt.plot(H, label="Healthy")
plt.plot(I, label="Infected")
plt.plot(R, label="Recovered")

plt.xlabel("Days")
plt.ylabel("Number of People")
plt.title("Disease Spread Over Time")
plt.legend()
plt.grid()
plt.show()
