
import random

# Grey Wolf Optimization for Air Conditioner

# Desired room temperature
desired_temp = 24

# Room and AC settings
room_temp = 32
cooling_rate = 3.0
heat_transfer = 0.08

# Grey Wolf Optimization parameters
wolves = 20
iterations = 50

# Fitness function
def fitness(cooling, room, outside):
    next_temp = (
        room
        + heat_transfer * (outside - room)
        - cooling_rate * (cooling / 100)
    )

    # Minimize temperature error and energy usage
    return abs(next_temp - desired_temp) + 0.01 * cooling


# Grey Wolf Optimization
def gwo(room, outside):

    population = [random.uniform(0, 100) for _ in range(wolves)]

    alpha = beta = delta = 0

    for t in range(iterations):

        scores = [fitness(w, room, outside) for w in population]

        ranked = sorted(zip(scores, population))

        alpha = ranked[0][1]
        beta = ranked[1][1]
        delta = ranked[2][1]

        a = 2 - 2 * t / iterations

        new_population = []

        for wolf in population:

            positions = []

            for leader in [alpha, beta, delta]:

                A = 2 * a * random.random() - a
                C = 2 * random.random()

                D = abs(C * leader - wolf)
                X = leader - A * D

                positions.append(X)

            new_wolf = sum(positions) / 3

            new_wolf = max(0, min(100, new_wolf))

            new_population.append(new_wolf)

        population = new_population

    return alpha


# Different seasonal conditions
seasons = {
    "Summer": 42,
    "Winter": 18,
    "Rainy": 28
}

print("GREY WOLF OPTIMIZATION - SMART AC")
print("----------------------------------")

for season, outside_temp in seasons.items():

    room_temp = 32

    print("\nSeason:", season)
    print("Outside Temperature:", outside_temp, "C")

    # Simulate AC operation for 10 hours
    for hour in range(1, 11):

        best_cooling = gwo(room_temp, outside_temp)

        room_temp = (
            room_temp
            + heat_transfer * (outside_temp - room_temp)
            - cooling_rate * (best_cooling / 100)
        )

        print(
            "Hour:", hour,
            "| Room Temp:", round(room_temp, 2), "C",
            "| AC Cooling:", round(best_cooling, 2), "%"
        )

    print("Final Room Temperature:",
          round(room_temp, 2), "C")
