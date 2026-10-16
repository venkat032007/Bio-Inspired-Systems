import numpy as np
a = np.array([0.003, 0.005, 0.004])
b = np.array([5.0, 4.5, 5.5])
c = np.array([100, 120, 150])
P_min = np.array([50, 30, 20]) 
P_max = np.array([200, 150, 100])
P_demand = 300 
POPULATION_SIZE = 50
MAX_GENERATIONS = 
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.1
MUTATION_STRENGTH = 10
ELITE_COUNT = 2
np.random.seed(42)
def fitness(power):
    return np.sum(a * power**2 + b * power + c)
def repair(power):
    power = np.clip(power, P_min, P_max)
    for _ in range(100):
        difference = P_demand - np.sum(power)
        if abs(difference) < 1e-8:
            break
        if difference > 0:
            capacity = P_max - power
        else:
            capacity = power - P_min
        available = np.where(capacity > 1e-10)[0]
        if len(available) == 0:
            break
        share = difference / len(available)
        for i in available:
            adjustment = np.sign(difference) * min(
                abs(share), capacity[i]
            )
            power[i] += adjustment
    return power
def initialize_population():
    population = []
    for _ in range(POPULATION_SIZE):
        power = np.random.uniform(P_min, P_max)
        power = repair(power)
        population.append(power)
    return np.array(population)
def selection(population, scores):
    candidates = np.random.choice(
        len(population), size=3, replace=False
    )
    winner = candidates[np.argmin(scores[candidates])]
    return population[winner].copy()
def crossover(parent1, parent2):
    if np.random.random() < CROSSOVER_RATE:
        alpha = np.random.random(len(parent1))
        child1 = alpha * parent1 + (1 - alpha) * parent2
        child2 = alpha * parent2 + (1 - alpha) * parent1
        return repair(child1), repair(child2)
    return parent1.copy(), parent2.copy()
def mutation(child):
    for i in range(len(child)):
        if np.random.random() < MUTATION_RATE:
            child[i] += np.random.normal(
                0, MUTATION_STRENGTH
            )
    return repair(child)
def genetic_algorithm():
    population = initialize_population()
    best_solution = None
    best_cost = float("inf")
    for generation in range(MAX_GENERATIONS):
        scores = np.array([fitness(ind) for ind in population])
        best_index = np.argmin(scores)
        if scores[best_index] < best_cost:
            best_cost = scores[best_index]
            best_solution = population[best_index].copy()
        elite_indices = np.argsort(scores)[:ELITE_COUNT]
        new_population = [
            population[i].copy() for i in elite_indices
        ]
        while len(new_population) < POPULATION_SIZE:
            parent1 = selection(population, scores)
            parent2 = selection(population, scores)
            child1, child2 = crossover(parent1, parent2)
            child1 = mutation(child1)
            new_population.append(child1)
            if len(new_population) < POPULATION_SIZE:
                child2 = mutation(child2)
                new_population.append(child2)
        population = np.array(new_population)
    return best_solution, best_cost
best_power, minimum_cost = genetic_algorithm()
print("POWER SYSTEM OPTIMIZATION RESULTS")
print("---------------------------------")
for i, power in enumerate(best_power):
    print(f"Generator G{i+1}: {power:.2f} MW")
print(f"\nTotal Power Generated: {np.sum(best_power):.2f} MW")
print(f"Required Load: {P_demand:.2f} MW")
print(f"Minimum Generation Cost: {minimum_cost:.2f} cost units/hour")
