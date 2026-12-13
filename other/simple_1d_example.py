# NumPy
import numpy as np

# Python
import math

# SciPy
from scipy.optimize import minimize_scalar
from scipy.optimize import fsolve

# Matplotlib
import matplotlib.transforms as transforms
import matplotlib.pyplot as plt

# DR-LQG
from drlqg.systems import LTIZeroMeanGaussianSystem, LinearZeroMeanGaussianSystem
from drlqg.controllers import LQGController
from drlqg.simulation import Simulation

# Utils
from alutils import get_logger
logger = get_logger(__name__)

class SimpleExample:

    def __init__(self, A, B, x, r, q, rho, sigma_ref):
        assert r > 0 and q > 0
        assert rho > 0 and sigma_ref > 0
        self.A = A
        self.B = B
        self.x = x
        self.r = r
        self.q = q
        self.rho = rho
        self.mu_ref = 0
        self.sigma_ref = sigma_ref

    def J(self, u, mu, sigma):
        return self.r * u**2 + \
               self.q * (self.A * self.x + self.B * u + mu)**2 + \
               self.q * sigma**2

    def BR_u(self, mu, sigma):
        nom = - self.q * self.B
        den = self.q * self.B ** 2 + self.r
        u = nom/den * (mu + self.A * self.x)
        return u

    def BR_mu_sigma(self, u):
        AxBu = self.A * self.x + self.B * u
        sqrt = math.sqrt(AxBu**2 + self.sigma_ref**2)
        mu = self.rho / sqrt * AxBu
        sigma = self.sigma_ref * (1 + self.rho / sqrt)
        return mu, sigma

    def J_min(self, mu, sigma):
        factor = self.q * self.r / (self.q * self.B**2 + self.r)
        term = factor * (mu + self.A * self.x)**2
        return term + self.q * sigma**2

    def J_max(self, u):
        AxBu = self.A * self.x + self.B * u
        sqrt = math.sqrt(AxBu**2 + self.sigma_ref**2)
        return self.q * (self.rho + sqrt)**2 + self.r * u **2

    def wasserstein_check(self, mu, sigma) -> bool:
        r = (mu - self.mu_ref)**2 + (sigma - self.sigma_ref)**2
        return r <= self.rho**2 and sigma >= 0

    def solve_min_max(self):
        """ (u^*, J^*)"""
        result = minimize_scalar(self.J_max)
        return result.x, result.fun

    def solve_max_min(self):
        """ (mu^*, sigma^*, J^*) """
        # Using scipy
        def sigma_from_mu(mu):
            # Note: there might be two solutions, but the larger one leads to a
            # larger (or equal) cost.
            sqrt = math.sqrt(self.rho**2 - (mu - self.mu_ref)**2)
            sigma = self.sigma_ref + sqrt
            return sigma

        J_mu = lambda mu: -self.J_min(mu, sigma_from_mu(mu))
        result = minimize_scalar(J_mu, bounds=(-self.rho, self.rho))

        mu = result.x
        sigma = sigma_from_mu(mu)
        J = -result.fun
        assert abs(J - self.J_min(mu, sigma)) < 1e-7
        return mu, sigma, J

    def solve_max_min_brute_force(self, N=200):
        # Brute force
        mus, sigmas = self.linspace_disturbances(N, N)
        max_cost = 0
        for mu in mus:
            for sigma in sigmas:
                if not self.wasserstein_check(mu, sigma):
                    continue
                c = self.J_min(mu, sigma)
                if c > max_cost:
                    max_cost = c
                    mu_sigma = (mu, sigma)
        return *mu_sigma, max_cost

        # Using KKT conditions
        factor = self.q * self.r / (self.q * self.B**2 + self.r)
        Ax = self.A * self.x
        def eq(vars):
            mu, sigma, l = vars
            return [
                -factor * (mu - Ax) + l * mu,
                -self.q * sigma + l * (sigma - self.sigma_ref),
                mu**2 + (sigma - self.sigma_ref)**2 - self.rho**2
            ]

        # Provide an initial guess
        initial_guess = [0, sigma_ref, 2]

        # Solve the system
        mu, sigma, l = fsolve(eq, initial_guess)
        return (mu, sigma), self.J_min(mu, sigma)

    def linspace_disturbances(self, N_mu, N_sigma):
        rho = self.rho
        mus = np.linspace(self.mu_ref - rho, self.mu_ref + rho, N_mu)
        sigmas = np.linspace(self.sigma_ref-rho, self.sigma_ref+rho, N_sigma)
        if rho >= self.sigma_ref:
            d = (rho - self.sigma_ref) / 2
            sigmas = np.linspace(-d, self.sigma_ref + rho + d, N_sigma)
        return mus, sigmas

    def show_cost_for_mu_sigma(self, mu, sigma, N=200):
        u_min = self.BR_u(mu, sigma)
        d = 10
        us = np.linspace(u_min-d, u_min+d, N)
        Js = [self.J(u, mu, sigma) for u in us]
        plt.figure()
        plt.plot(us, Js, label=r"$J(u, \mu, \sigma)$")
        plt.xlabel(r"$u$")
        plt.ylabel(r"$J(u, \mu, \sigma)$")
        plt.title(
            r"Cost $J(u, \mu, \sigma)$ for $\mu = $" + \
            f"{mu:.2f}, $\sigma = {sigma:.2f}$"
        )
        plt.scatter(u_min, self.J(u_min, mu, sigma),
                    color="white", edgecolors="red", marker="*", s=200,
                    linewidth=2, label=r"$u^\ast$")
        ax = plt.gca()
        trans = ax.transData
        offset = transforms.ScaledTranslation(
            0, 0.2, ax.figure.dpi_scale_trans
        )
        plt.text(
            u_min, self.J(u_min, mu, sigma),
            f"$J = {self.J(u_min, mu, sigma):.2f}$",
            fontsize=10, color='red', ha='right', va='bottom',
            bbox=dict(facecolor='white', edgecolor='white', pad=2),
            transform=trans + offset
        )

        plt.legend(loc="upper right")
        plt.show()

    def show_cost_for_min_max(self, N=200):
        u_high, J_high = self.solve_min_max()
        d = 10
        us = np.linspace(u_high-d, u_high+d, N)

        Js = [self.J_max(u) for u in us]
        plt.figure()
        plt.plot(us, Js, label=r"$\max_{\mu, \sigma} \; J(u, \mu, \sigma)$")
        plt.xlabel(r"$u$")
        plt.ylabel(r"$\max_{\mu, \sigma} \; J(u, \mu, \sigma)$")
        plt.title(
            r"Min-Max: $\max_{\mu, \sigma} \; J(u, \mu, \sigma)$"
        )
        plt.scatter(u_high, J_high,
                    color="white", edgecolors="red", marker="*", s=200,
                    linewidth=2, label=r"$u_\text{high}$")
        ax = plt.gca()
        trans = ax.transData
        offset = transforms.ScaledTranslation(
            0, 0.2, ax.figure.dpi_scale_trans
        )
        plt.text(
            u_high, J_high,
            r"$J_\text{high} = " + f"{J_high:.2f}$",
            fontsize=10, color='red', ha='right', va='bottom',
            bbox=dict(facecolor='white', edgecolor='white', pad=2),
            transform=trans + offset
        )

        plt.legend(loc="upper right")
        plt.show()

    def show_cost_for_max_min(self, N=300):
        mus, sigmas = self.linspace_disturbances(N, N)
        Z = np.zeros((len(sigmas), len(mus)))

        mu_low, sigma_low, J_low = self.solve_max_min()

        for i, sigma in enumerate(sigmas):
            for j, mu in enumerate(mus):
                if not self.wasserstein_check(mu, sigma):
                    continue
                Z[i, j] = self.J_min(mu, sigma)

        # Plot heatmap
        plt.figure()
        plt.pcolormesh(mus, sigmas, Z, shading='auto', cmap='viridis')
        plt.xlabel(r"$\mu$")
        plt.ylabel(r"$\sigma$")
        plt.colorbar(label=r"$\min_u \; J(u, \mu, \sigma)$")
        plt.title(r"Max-Min: $\min_u \; J(u, \mu, \sigma)$")

        # Marker for best_mu, best_sigma
        plt.scatter(mu_low, sigma_low,
                    color="white", edgecolors="blue", marker="*", s=200,
                    linewidth=2, label=r"$(\mu_\text{low}, \sigma_\text{low})$")
        ax = plt.gca()
        trans = ax.transData
        offset = transforms.ScaledTranslation(
            0.4, -0.4, ax.figure.dpi_scale_trans
        )
        plt.text(
            mu_low, sigma_low, r"$J_\text{low} = $" + f"{J_low:.2f}",
            fontsize=10, color='blue', ha='right', va='bottom',
            bbox=dict(facecolor='white', edgecolor='white', pad=2),
            transform=trans+offset
        )
        self._add_reference_distribution_marker()

        plt.legend(loc="lower right")
        plt.show()

    def _add_reference_distribution_marker(self):
        plt.scatter(self.mu_ref, self.sigma_ref,
                    color="white", edgecolors="white", marker="o",
                    s=100, linewidth=2,
                    label=r"($\mu_\text{ref}, \sigma_\text{ref}$)")
        circle = plt.Circle((self.mu_ref, self.sigma_ref),
                            self.rho, color='lime', fill=False)
        plt.gca().add_artist(circle)

    def show_cost_for_u(self, u, N=200):
        mus, sigmas = self.linspace_disturbances(N, N)
        Z = np.zeros((len(sigmas), len(mus)))

        mu_best, sigma_best = self.BR_mu_sigma(u)
        max_cost = self.J(u, mu_best, sigma_best)

        for i, sigma in enumerate(sigmas):
            for j, mu in enumerate(mus):
                if not self.wasserstein_check(mu, sigma):
                    continue
                Z[i, j] = self.J(u, mu, sigma)

        # Plot heatmap
        plt.figure()
        plt.pcolormesh(mus, sigmas, Z, shading='auto', cmap='viridis')
        plt.xlabel(r"$\mu$")
        plt.ylabel(r"$\sigma$")
        plt.colorbar(label=r"$J(u, \mu, \sigma)$")
        plt.title(r"Cost $J(u, \mu, \sigma)$ for $u = $" + f"{u:.2f}.")
        self._add_reference_distribution_marker()

        # Argmax marker
        plt.scatter(mu_best, sigma_best,
                    color="white", edgecolors="red", marker="*", s=300,
                    linewidth=2, label=r"($\mu^\ast, \sigma^\ast$)")
        ax = plt.gca()
        trans = ax.transData
        offset = transforms.ScaledTranslation(
            0.4, -0.4, ax.figure.dpi_scale_trans
        )
        plt.text(
            mu_best, sigma_best, r"$J = $" + f"{max_cost:.2f}",
            fontsize=10, color='red', ha='right', va='bottom',
            bbox=dict(facecolor='white', edgecolor='white', pad=2),
            transform=trans+offset
        )

        # Show legend
        plt.legend(loc="lower right")
        plt.show()

    def show_feasible_disturbances(self, N=200):
        mus, sigmas = self.linspace_disturbances(N, N)
        Z = np.zeros((len(sigmas), len(mus))) - 1

        for i, sigma in enumerate(sigmas):
            for j, mu in enumerate(mus):
                if not self.wasserstein_check(mu, sigma):
                    continue
                Z[i, j] = 1

        # Plot heatmap
        plt.figure()
        plt.pcolormesh(mus, sigmas, Z, shading='auto', cmap='Greens')
        plt.xlabel(r"$\mu$")
        plt.ylabel(r"$\sigma$")
        plt.title(r"Feasible set of ($\mu,\sigma)$")
        self._add_reference_distribution_marker()
        plt.legend(loc="lower right")
        plt.show()

    def present(self):
        self.show_feasible_disturbances()
        self.show_cost_for_max_min()
        self.show_cost_for_min_max()

        u_high, J_high = example.solve_min_max()
        mu_low, sigma_low, J_low = example.solve_max_min()

        # Brute force check (can only be worse)
        _, _, J_low_2 = example.solve_max_min_brute_force()
        assert J_low >= J_low_2

        logger.info(f"Min-Max: u = {u_high:.2f}, J = {J_high:.2f}")
        logger.info(f"Max-Min: mu = {mu_low:.2f}, " + \
                    f"sigma = {sigma_low:.2f}, J = {J_low:.2f}")

    def to_lti_zero_mean_gaussian_system(self) -> LTIZeroMeanGaussianSystem:
        A = self.A
        B = self.B
        C = 1
        Q = 0
        P = self.q # Attention: terminal cost is q * x_1^2
        R = self.r
        cov_v = self.sigma_ref
        cov_w = 0
        x_0 = self.x
        T = 1
        sys = LTIZeroMeanGaussianSystem(
            A=A, B=B, C=C,
            Q=Q, P=P, R=R,
            v_cov=cov_v, w_cov=cov_w,
            time_horizon=T
        )
        sys.state = x_0
        return sys

import logging
logging.basicConfig(level=logging.DEBUG)
get_logger("matplotlib").setLevel(logging.WARNING)
get_logger("PIL").setLevel(logging.WARNING)

# System
A, B = 0, 1

# Initial state
x = 0

# Cost with q > 0 and r > 0
q, r = 1, 1

# Reference distribution
sigma_ref = 1

# Wasserstein ball
rho = 1

# Pre-defined examples
# - Example with non-zero mean Nash
non_zero_mean_nash_1 = SimpleExample(
    A=1, B=0, x=1, r=1, q=1, rho=1, sigma_ref=1
)
non_zero_mean_nash_2 = SimpleExample(
    A=1, B=0, x=10, r=1, q=1, rho=1, sigma_ref=1
)

# Build an example
example = SimpleExample(A=A, B=B, x=x, r=r, q=q, rho=rho, sigma_ref=sigma_ref)
#example.show_cost_for_u(1)
#example = non_zero_mean_nash_1
#example = non_zero_mean_nash_2

# Present the example
example.present()

# other surff
u_high, J_high = example.solve_min_max()
mu_low, sigma_low, J_low = example.solve_max_min()
example.show_cost_for_u(u_high)
example.show_cost_for_mu_sigma(mu_low, sigma_low)

logger.info("Done.")
