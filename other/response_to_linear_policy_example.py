# NumPy
import numpy as np

# DR-LQG
from drlqg import InfiniteTimeHorizon
from drlqg.distributions import Normal
from drlqg.disturbances import StationaryNormalDisturbance
from drlqg.systems import LTIGaussianSystem, LinearGaussianSystem
from drlqg.controllers import HistoryAffineController
from drlqg.game import DRAffineStationaryGaussian1DGame

# Logging
from alutils import get_logger
import logging
logging.basicConfig(level=logging.DEBUG)
get_logger("matplotlib").setLevel(logging.WARNING)
get_logger("PIL").setLevel(logging.WARNING)

def _best_disturbances_responses_to_policy_visualization(
        self: DRAffineStationaryGaussian1DGame,
        policy: HistoryAffineController
    ) -> None:
    """
    Copy from `best_disturbances_responses_to_policy` method of the class
    `DRAffineGaussian1DGame` adapted for visualization.
    """
    # Verify policy assumptions: affine policy
    self.check_policy_assumptions(policy)

    # Grid search for the best response disturbances
    v_ref_mean, r_v = self.v_reference.mean.item(), self.r_v_bound
    w_ref_mean, r_w = self.w_reference.mean.item(), self.r_w_bound
    v_mean_bounds = (v_ref_mean - r_v, v_ref_mean + r_v)
    w_mean_bounds = (w_ref_mean - r_w, w_ref_mean + r_w)

    # Expected cost depending on the disturbances to minimize
    def cost(v_w_mean: tuple[float, float]) -> float:
        v, w = self._optimal_normal_from_v_w_mean(*v_w_mean)

        system_v_w = LinearGaussianSystem.copy_with_disturbances(
            self.system,
            v_t=StationaryNormalDisturbance(v, InfiniteTimeHorizon),
            w_t=StationaryNormalDisturbance(w, InfiniteTimeHorizon),
        )

        cost = policy.analytical_expected_cost(
            system_v_w, self.x_reference
        )
        return cost

    N_v, N_w = 21, 21
    vs = np.linspace(v_mean_bounds[0], v_mean_bounds[1], N_v)
    ws = np.linspace(w_mean_bounds[0], w_mean_bounds[1], N_w)
    costs = np.zeros((N_v, N_w))
    for i, v_mean in enumerate(vs):
        for j, w_mean in enumerate(ws):
            costs[i, j] = cost((v_mean, w_mean))

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots()
    im = ax.imshow(costs, interpolation='nearest', cmap='RdYlGn_r', origin='lower')
    ax.set_xticks(np.arange(N_w))
    ax.set_yticks(np.arange(N_v))
    ax.set_xticklabels([f"{w:.1f}" for w in ws])
    ax.set_yticklabels([f"{v:.1f}" for v in vs])
    ax.set_xlabel(r"$\bar{w}$ mean")
    ax.set_ylabel(r"$\bar{v}$ mean")
    ax.set_title("Expected cost")
    plt.colorbar(im)
    plt.show()

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    X, Y = np.meshgrid(ws, vs)
    ax.plot_surface(X, Y, costs, cmap='RdYlGn_r')
    ax.set_xlabel(r"$\bar{w}$ mean")
    ax.set_ylabel(r"$\bar{v}$ mean")
    ax.set_zlabel("Expected cost")
    ax.set_title("Expected cost")
    plt.show()

    costs_v, costs_w = [], []
    N = 500
    vs = np.linspace(v_mean_bounds[0], v_mean_bounds[1], N)
    ws = np.linspace(w_mean_bounds[0], w_mean_bounds[1], N)
    for v_mean in vs:
        costs_v.append(cost((v_mean, w.mean.item())))
    for w_mean in ws:
        costs_w.append(cost((v.mean.item(), w_mean)))
    fig, ax = plt.subplots()
    ax.plot(vs, costs_v)
    ax.set_xlabel(r"$\bar{v}$ mean")
    ax.set_ylabel("Expected cost")
    ax.set_title("Expected cost")
    plt.show()

    fig, ax = plt.subplots()
    ax.plot(ws, costs_w)
    ax.set_xlabel(r"$\bar{w}$ mean")
    ax.set_ylabel("Expected cost")
    ax.set_title("Expected cost")
    plt.show()

# TODO
raise NotImplementedError("TODO: adapt code...")

# Reference zero-mean Gaussian distribution standard deviations
v_ref_std, w_ref_std = 1, 1

# Wasserstein radii
r_v, r_w = 5, 5

# Linear system with one timestep
system = LTIGaussianSystem(
    A=0, B=1, C=0,
    Q=0, P=1, R=1,
    v = Normal(), w = Normal(), # useless
    time_horizon=1
)

# Build DR LQG game
game = DRAffineStationaryGaussian1DGame(
    system=system,
    x_reference=Normal(0, 0),
    v_reference=Normal(0, v_ref_std**2),
    w_reference=Normal(0, w_ref_std**2),
    r_x_bound=0,
    r_v_bound=r_v,
    r_w_bound=r_w,
)

# Build policy U=1, q=0
policy = HistoryAffineController(np.array([[[[1]]]]), np.array([[0]]))

# Best disturbances response to the above policy
v, w = game.best_disturbances_responses_to_policy(policy)[0]
J = game.expected_cost(policy, (v, w))

# Analytical expected cost
def J_analytic(v_mean, w_mean):
    cst = r_v**2 + v_ref_std**2 + 2 * (r_w**2 + w_ref_std**2)
    cost = cst
    cost += 2 * v_ref_std * np.sqrt(r_v**2 - v_mean**2)
    cost += 2 * v_mean * w_mean
    cost += 4 * w_ref_std * np.sqrt(r_w**2 - w_mean**2)
    return cost

# Guess a)
v_a = Normal(0, (v_ref_std + r_v)**2)
w_a = Normal(0, (w_ref_std + r_w)**2)
J_a = game.expected_cost(policy, (v_a, w_a))
J_a_analytic = J_analytic(0, 0)
assert abs(J_a - J_a_analytic) < 1e-6

# Guess b)
v_b = Normal(r_v, v_ref_std**2)
w_b = Normal(r_w, w_ref_std**2)
J_b = game.expected_cost(policy, (v_b, w_b))
J_b_analytic = J_analytic(r_v, r_w)
assert abs(J_b - J_b_analytic) < 1e-6

# Guesses can only be worse than the optimal
assert J_a <= J + 1e-6 and J_b <= J + 1e-6

print("Optimal")
print("J:", J)
print("v:", v)
print("w:", w)

print("\nGuess a)")
print("J_a:", J_a)
print("v_a:", v_a)
print("w_a:", w_a)

print("\nGuess b)")
print("J_b:", J_b)
print("v_b:", v_b)
print("w_b:", w_b)

# Visualize
_best_disturbances_responses_to_policy_visualization(game, policy)


# Compare with linear zero-mean Gaussian game solution
from drlqg.game import DRLinearZeroMeanGaussianGame
from drlqg.systems import LinearZeroMeanGaussianSystem
system_zero = LinearZeroMeanGaussianSystem.copy_system_with_new_disturbances(
    system, v_t_cov=lambda t: 0, w_t_cov=lambda t: 0 # useless
)
game_zero = DRLinearZeroMeanGaussianGame(
    system= system_zero,
    v_reference=Normal(0, v_ref_std**2),
    w_reference=Normal(0, w_ref_std**2),
    r_v_bound=r_v,
    r_w_bound=r_w,
    x_0_distribution=Normal(0, 0)
)

# Best disturbances response to the above policy
v_zero, w_zero = game_zero.best_disturbances_responses_to_policy(policy)[0]
J_zero = game_zero.expected_cost(policy, (v_zero, w_zero))

# Iterated best response of the affine 1D game
game.solve_iterated_best_response(
    output_html="out/test.html",
    policy_init=policy,
    max_num_iterations=2
)
