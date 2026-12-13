# NumPy
import numpy as np

# Matplotlib
import matplotlib.pyplot as plt

# Utils
from alutils import get_logger
logger = get_logger(__name__)

# Logging
import logging
logging.basicConfig(level=logging.DEBUG)
get_logger("matplotlib").setLevel(logging.WARNING)

# Parameters
A = 1.0
x = 1.0
B = 1.0
sigma_hat = 1.0
P = 10.0
q = 1.0
r = 1.0

# Define the function g(u)
def g(u): #, A, x, B, sigma_hat, P, q, r):
    z = A * x + B * u
    numerator = P * z
    denominator = np.sqrt(z**2 + sigma_hat**2)
    term = numerator / denominator + A * x
    coefficient = - (q * B) / (q * B**2 + r)
    return coefficient * term

# Generate u values
u_range = np.linspace(-10, 10, 500)

# Compute g(u) and f(u) = u
g_values = g(u_range)
f_values = u_range  # Identity line

# Create the plot
plt.figure(figsize=(10, 8))

# Plot the main functions
plt.plot(u_range, f_values, label='$f(u) = u$', color='red', linestyle='--', linewidth=1)
plt.plot(u_range, g_values, label='$g(u)$', color='blue', linewidth=2)

# Compute the sequence of iterations
u = None
u_next = 0.8  # Starting value (changed from 81 to better fit our range)
iterations = []
max_iterations = 50
tolerance = 1e-5

for i in range(max_iterations):
    if u is not None and abs(u - u_next) < tolerance:
        break
    u = u_next
    u_next = g(u) #, A, x, B, sigma_hat, P, q, r)
    iterations.append((u, u_next))

# Plot cobweb lines for first 5 iterations
num_iterations_to_show = min(5, len(iterations))
for i in range(num_iterations_to_show):
    u_val, g_val = iterations[i]

    # Vertical line to g(u)
    plt.plot([u_val, u_val], [u_val, g_val], 'green', linestyle='-', linewidth=2)

    # Horizontal line to identity
    plt.plot([u_val, g_val], [g_val, g_val], 'green', linestyle='-', linewidth=2)

    # Mark the point
    plt.scatter(u_val, g_val, color='green', s=50, zorder=5)
    plt.text(u_val, g_val, f' {i+1}', verticalalignment='bottom')

# Mark the converged point if different from last shown iteration
if len(iterations) > num_iterations_to_show:
    converged_u = iterations[-1][0]
    plt.scatter(converged_u, converged_u, color='purple', s=100, marker='*', zorder=6)
    plt.text(converged_u, converged_u, ' Converged', verticalalignment='bottom')

# Add labels and decorations
plt.xlabel('$u$', fontsize=12)
plt.ylabel('Function Value', fontsize=12)
plt.title('Iterations of $u_{n+1} = g(u_n)$ with Cobweb Diagram', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=10)

# Add axis lines
plt.axhline(0, color='black', linewidth=0.5)
plt.axvline(0, color='black', linewidth=0.5)

# Set appropriate limits
plt.xlim(min(u_range), max(u_range))
plt.ylim(min(min(g_values), max(max(g_values), max(u_range))))

plt.tight_layout()
plt.show()

# Print iteration information
print(f"Converged to u = {iterations[-1][0]:.6f} in {len(iterations)} iterations")
print("\nFirst 5 iterations:")
for i, (u_val, g_val) in enumerate(iterations[:5]):
    print(f"Iteration {i+1}: u = {u_val:.6f}, g(u) = {g_val:.6f}")
if len(iterations) > 5:
    print(f"...\nFinal iteration {len(iterations)}: u = {iterations[-1][0]:.6f}")
