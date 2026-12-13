# NumPy
import numpy as np

# Matplotlib
import matplotlib.pyplot as plt

def wass_check(mu, sigma, rho) -> bool:
    return mu**2 + (sigma -1)**2 <= rho**2 and sigma >= 0

def cost(u, mu, sigma) -> float:
    return u**2 + 2 * u* mu + mu ** 2 + sigma ** 2

rho = 1
min_max_cost = np.inf
best_u = None

for sigma in np.linspace(1 - rho, 1 + rho, 100):
    if abs(sigma - 1) < 0.1:
        print(sigma)

N_u = 100
N_sigma = 100
N_mu = 500

mus = np.linspace(-rho, rho, N_mu)
sigmas = np.linspace(1 - rho, 1 + rho, N_sigma)
Z = np.zeros((len(sigmas), len(mus))) - 1

for u in [1]:

    max_cost_u = 0
    mu_sigma_u = (None, None)

    for i, sigma in enumerate(sigmas):
        for j, mu in enumerate(mus):

            if not wass_check(mu, sigma, rho):
                continue

            c = cost(u, mu, sigma)
            if c > max_cost_u:
                max_cost_u = c
                mu_sigma_u = (mu, sigma)

            Z[i, j] = c

    print(f"max J: {max_cost_u:.2f}")
    if max_cost_u < min_max_cost:
        min_max_cost = max_cost_u
        best_u = u
        best_mu_sigma_u = mu_sigma_u

    # Find max for mu=0
    max_cost_mu_0 = 0
    best_sigma_for_mu_0 = (None, None)
    for sigma in sigmas:
        mu = 0
        if not wass_check(mu, sigma, rho):
            continue
        c = cost(u, mu, sigma)
        if c > max_cost_mu_0:
            max_cost_mu_0 = c
            best_sigma_for_mu_0 = sigma

# Computation for specific u
def BR_sigma_mu(u, rho):
    mu = u * rho / np.sqrt(u**2 + 1)
    sigma = 1 + rho/np.sqrt(u**2 + 1)
    return mu, sigma

def max_mu_sigma_cost(u, rho):
    return cost(u, *BR_sigma_mu(u, rho))

u = 1
print(f"BR_sigma_mu for u={u}:", BR_sigma_mu(u, rho))

print(f"min max J: {min_max_cost:.2f}")
print("best_u", best_u)
print("best_mu_sigma_u", best_mu_sigma_u)
print("min_max_cost", min_max_cost)



# Plot heatmap
plt.figure(figsize=(6, 5))
plt.pcolormesh(mus, sigmas, Z, shading='auto', cmap='viridis')
plt.xlabel(r"$\mu$")
plt.ylabel(r"$\sigma$")
plt.colorbar(label=r"$J(\mu, \sigma)$")
plt.title(r"Cost $J^\ast = $" + f"{min_max_cost:.2f}" + r" with max at $\mu^\ast = $" + f"{best_mu_sigma_u[0]:.2f}, " + r"$\sigma^\ast = $" + f"{best_mu_sigma_u[1]:.2f}")

# Mark the argmax with a red circle and a star
plt.scatter(best_mu_sigma_u[0], best_mu_sigma_u[1],
            color="white", edgecolors="red", marker="*", s=200, linewidth=2,
            label=r"($\mu^\ast, \sigma^\ast$)")

plt.scatter(0, best_sigma_for_mu_0,
            color="white", edgecolors="yellow", marker="*", s=200, linewidth=2,
            label=r"argmax for $\mu=0$")

# Show legend
plt.legend(loc="lower right")

plt.show()
