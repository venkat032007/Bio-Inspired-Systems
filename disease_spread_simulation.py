
import numpy as np
import matplotlib.pyplot as plt

# Student Performance Monitoring
# Using Gene Expansion Algorithm

POPULATION_SIZE = 30
GENERATIONS = 50

# Each individual:
# [Study Hours, Attendance, Assignment, Revision Hours]

# Generate initial population
def create_population():
    population = []

    for i in range(POPULATION_SIZE):
        student = [
            np.random.uniform(1, 10),
            np.random.uniform(50, 100),
            np.random.uniform(40, 100),
            np.random.uniform(0, 5)
        ]

        population.append(student)

    return np.array(population)


# Fitness function
def calculate_fitness(student):

    study, attendance, assignment, revision = student

    score = (
        study * 4 +
        attendance * 0.20 +
        assignment * 0.15 +
        revision * 3
    )

    return min(score, 100)


# Gene expansion
def expand_gene(parent, expansion_rate):

    new_gene = parent.copy()

    # Expand or modify each gene
    for i in range(len(new_gene)):

        change = np.random.uniform(
            -expansion_rate,
            expansion_rate
        )

        new_gene[i] += change

    # Keep genes within valid limits
    new_gene[0] = np.clip(new_gene[0], 1, 10)
    new_gene[1] = np.clip(new_gene[1], 50, 100)
    new_gene[2] = np.clip(new_gene[2], 40, 100)
    new_gene[3] = np.clip(new_gene[3], 0, 5)

    return new_gene


# Main optimization
def gene_expansion_algorithm():

    population = create_population()

    best_scores = []

    for generation in range(GENERATIONS):

        # Evaluate fitness
        fitness = np.array([
            calculate_fitness(student)
            for student in population
        ])

        # Sort by fitness
        sorted_indices = np.argsort(fitness)[::-1]

        population = population[sorted_indices]
        fitness = fitness[sorted_indices]

        best_scores.append(fitness[0])

        # Select top 5 candidates
        parents = population[:5]

        new_population = list(parents)

        # Expand genes of best candidates
        while len(new_population) < POPULATION_SIZE:

            parent = parents[
                np.random.randint(len(parents))
            ]

            child = expand_gene(
                parent,
                expansion_rate=1.0
            )

            new_population.append(child)

        population = np.array(new_population)

        print(
            f"Generation {generation + 1}: "
            f"Best Performance = {fitness[0]:.2f}"
        )

    # Final best student plan
    final_fitness = np.array([
        calculate_fitness(student)
        for student in population
    ])

    best_index = np.argmax(final_fitness)

    return population[best_index], final_fitness[best_index], best_scores


# Run algorithm
best_student, best_score, history = gene_expansion_algorithm()


# Display results
print("\n========== OPTIMIZED STUDENT PLAN ==========")

print(f"Study Hours       : {best_student[0]:.2f} hours/day")
print(f"Attendance        : {best_student[1]:.2f}%")
print(f"Assignment        : {best_student[2]:.2f}%")
print(f"Revision Hours    : {best_student[3]:.2f} hours/day")

print(f"\nOptimized Performance Score: {best_score:.2f}/100")


# Performance optimization graph
plt.figure(figsize=(9, 5))

plt.plot(history, marker='o')

plt.xlabel("Generation")
plt.ylabel("Performance Score")

plt.title("Student Performance Optimization")
plt.grid()
plt.show()


# Display student performance chart
labels = [
    "Study Hours",
    "Attendance",
    "Assignments",
    "Revision"
]

values = [
    best_student[0] * 10,
    best_student[1],
    best_student[2],
    best_student[3] * 20
]

plt.figure(figsize=(8, 5))

plt.bar(labels, values)

plt.ylabel("Normalized Value (%)")
plt.title("Optimized Student Performance Factors")

plt.show()
