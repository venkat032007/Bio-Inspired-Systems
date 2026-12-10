
import numpy as np

# -----------------------------------
# Claw Machine Toy Predictor using PSO
# -----------------------------------

np.random.seed(42)

# Target toy location in the machine
TOY_X = 65
TOY_Y = 40

# Ideal settings for this simulated machine
IDEAL_GRIP = 0.75
IDEAL_TIMING = 0.60

# PSO parameters
NUM_PARTICLES = 30
MAX_ITERATIONS = 100
W = 0.7       # Inertia weight
C1 = 1.5      # Personal best coefficient
C2 = 1.5      # Global best coefficient

# Each particle: [x, y, grip, timing]
LOWER = np.array([0, 0, 0, 0], dtype=float)
UPPER = np.array([100, 100, 1, 1], dtype=float)


# Estimate probability of grabbing the toy
def fitness(position):
    x, y, grip, timing = position

    # Distance between claw and toy
    distance = np.sqrt(
        (x - TOY_X) ** 2 + (y - TOY_Y) ** 2
    )

    # Position accuracy
    position_score = np.exp(
        -(distance ** 2) / (2 * 12 ** 2)
    )

    # Grip strength accuracy
    grip_score = np.exp(
        -((grip - IDEAL_GRIP) ** 2) / (2 * 0.18 ** 2)
    )

    # Timing accuracy
    timing_score = np.exp(
        -((timing - IDEAL_TIMING) ** 2) / (2 * 0.15 ** 2)
    )

    # Estimated success probability
    probability = (
        position_score * grip_score * timing_score
    )

    return probability


# Initialize particles randomly
positions = np.random.uniform(
    LOWER, UPPER, (NUM_PARTICLES, 4)
)

velocities = np.random.uniform(
    -5, 5, (NUM_PARTICLES, 4)
)

# Personal best positions
personal_best = positions.copy()
personal_scores = np.array([
    fitness(p) for p in positions
])

# Global best position
best_index = np.argmax(personal_scores)
global_best = personal_best[best_index].copy()
global_score = personal_scores[best_index]

# PSO optimization loop
for iteration in range(MAX_ITERATIONS):

    for i in range(NUM_PARTICLES):

        r1 = np.random.random(4)
        r2 = np.random.random(4)

        # Update velocity
        velocities[i] = (
            W * velocities[i]
            + C1 * r1 * (personal_best[i] - positions[i])
            + C2 * r2 * (global_best - positions[i])
        )

        # Update position
        positions[i] += velocities[i]

        # Keep parameters within valid limits
        positions[i] = np.clip(
            positions[i], LOWER, UPPER
        )

        # Evaluate new strategy
        score = fitness(positions[i])

        # Update personal best
        if score > personal_scores[i]:
            personal_scores[i] = score
            personal_best[i] = positions[i].copy()

    # Update global best
    best_index = np.argmax(personal_scores)

    if personal_scores[best_index] > global_score:
        global_score = personal_scores[best_index]
        global_best = personal_best[best_index].copy()

    if (iteration + 1) % 10 == 0:
        print(
            f"Iteration {iteration + 1}: "
            f"Success probability = {global_score * 100:.2f}%"
        )

# Display final prediction
x, y, grip, timing = global_best

print("\n----- BEST CLAW STRATEGY -----")
print(f"Claw X position : {x:.2f}")
print(f"Claw Y position : {y:.2f}")
print(f"Grip strength   : {grip:.3f}")
print(f"Closing timing  : {timing:.3f}")
print(
    f"Estimated success probability: "
    f"{global_score * 100:.2f}%"
)

if global_score >= 0.70:
    print("Prediction: High estimated chance of grabbing the toy")
elif global_score >= 0.40:
    print("Prediction: Moderate estimated chance")
else:
    print("Prediction: Low estimated chance")
