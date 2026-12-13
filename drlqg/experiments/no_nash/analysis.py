# NumPy
import numpy as np

# Python
from pathlib import Path

# SymPy
import sympy as sp

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LTIGaussianSystem
from drlqg.game import DRAffineStationaryGaussian1DGame
from drlqg.utils import OUT_FOLDER

# Utils
from alutils.symbolic import quadratic_polynomial_Abc

# Logging
from alutils import get_logger
logger = get_logger(__name__, OUT_FOLDER / "no_nash_example.txt")

# Logging configuration
import logging
logging.basicConfig(level=logging.DEBUG)
get_logger("alutils").setLevel(logging.INFO)
get_logger("matplotlib").setLevel(logging.WARNING)
get_logger("PIL").setLevel(logging.WARNING)

# System and game parameters
# ==========================

# Define system
system = LTIGaussianSystem(
    A=1,
    B=1,
    C=1,
    Q=0,
    P=1,
    R=1,
    v=Normal(0, 0), # useless
    w=Normal(0, 0), # useless
    time_horizon=2
)

# Define game parameters
v_reference = Normal(0, 1**2)
w_reference = Normal(0, 3**2)
r_v_bound = 3
r_w_bound = 1

# Build the DR game
game = DRAffineStationaryGaussian1DGame(
    system=system,
    x_reference=Normal(0, 0),
    v_reference=v_reference,
    w_reference=w_reference,
    r_x_bound=0,
    r_v_bound=r_v_bound,
    r_w_bound=r_w_bound,
)

# Manual analytical analysis
# ==========================
logger.info("**MANUAL ANALYTICAL ANALYSIS**")
# Define symbols
q_0, q_1, U_0_0, U_1_0, U_1_1 = sp.symbols(
    "q_0 q_1 U_0_0 U_1_0 U_1_1", real=True,
)
v_bar = sp.symbols("v_bar", real=True)
w_bar = sp.symbols("w_bar", real=True)
V = sp.symbols("V", real=True, nonnegative=True) # V >= 0
W = sp.symbols("W", real=True, positive=True)    # W > 0 !

# Compute expected cost J
J = 0
# Exp[]^2 terms
J += (U_0_0 * w_bar + q_0)**2
J += (U_1_0 * w_bar + U_1_1 * (v_bar + w_bar) + q_1)**2
J += ((U_0_0 + U_1_0) * w_bar + U_1_1 * w_bar + \
      (1 + U_1_1) * v_bar + v_bar + q_0 + q_1)**2

# Cov[] terms
J += U_0_0**2 * W
J += U_1_0**2 * W + U_1_1**2 * V + U_1_1**2 * W
J += (U_0_0 + U_1_0)**2 * W + U_1_1**2 * W + \
     (1 + U_1_1)**2 * V + V

# Formulate the expected cost J as a quadratic polynomial
A, b, c = quadratic_polynomial_Abc(J, [q_0, q_1, U_0_0, U_1_0, U_1_1])
x = sp.Matrix([q_0, q_1, U_0_0, U_1_0, U_1_1]) # (5, 1)
J_quadratic = (0.5 * x.T @ A @ x + b.T @ x)[0, 0] + c
assert (J - J_quadratic).expand() == 0

# Print the expected cost expression
logger.info("Expected cost J = 0.5 x^T A x + b^T x + c")
logger.info(f"J =\n{J}")
logger.info(f"A =\n{A}")
logger.info(f"b =\n{b}")
logger.info(f"c =\n{c}")

# Derive an optimal controller
# A) Case where W > 0
logger.info("**\nA) Case where W > 0**")

x_opt_A = A.LUsolve(-b)
x_opt_A = x_opt_A.expand()
x_opt_A.simplify()

J_opt_A = J.subs({
    q_0: x_opt_A[0], q_1: x_opt_A[1],
    U_0_0: x_opt_A[2], U_1_0: x_opt_A[3], U_1_1: x_opt_A[4]
})
J_opt_A = J_opt_A.expand().simplify()

logger.info(f"  - Uq_opt = {x_opt_A}")
logger.info(f"  - J_opt = {J_opt_A}")

# B) Case where W = 0, V > 0
logger.info("**\nB) Case where W = 0, V > 0**")

x_opt_B, params = A.subs({W: 0}).gauss_jordan_solve(-b.subs({W:0}))

J_opt_B = J.subs({
    W: 0,
    q_0: x_opt_B[0], q_1: x_opt_B[1],
    U_0_0: x_opt_B[2], U_1_0: x_opt_B[3], U_1_1: x_opt_B[4]
})
J_opt_B = J_opt_B.expand().simplify()

logger.info(f"  - Uq_opt = {x_opt_B}")
logger.info(f"  - J_opt = {J_opt_B}")

# C) Case where W = V = 0
logger.info("**\nC) Case where W = 0, V = 0**")
x_opt_C, params = A.subs({W: 0, V:0}).gauss_jordan_solve(-b.subs({W:0, V:0}))

J_opt_C = J.subs({
    W: 0, V: 0,
    q_0: x_opt_C[0], q_1: x_opt_C[1],
    U_0_0: x_opt_C[2], U_1_0: x_opt_C[3], U_1_1: x_opt_C[4]
})
J_opt_C = J_opt_C.expand().simplify()

logger.info(f"  - Uq_opt = {x_opt_C}")
logger.info(f"  - J_opt = {J_opt_C}")

# Max-min cost
logger.info("**\nMax-min problem**")
V_ref, r_v = game.v_reference.cov.item(), game.r_v_bound
W_ref, r_w = game.w_reference.cov.item(), game.r_w_bound
V_max = (np.sqrt(V_ref) + r_v)**2
W_max = (np.sqrt(W_ref) + r_w)**2
logger.info(
   f"  - It can be shown that the max-min cost is achieved by the " +
   f"disturbances v_bar=0, V=V_max={V_max}, w_bar=0, W=W_max={W_max}."
)
Uq_opt_max_min = x_opt_A.subs({
    v_bar: 0, V: V_max,
    w_bar: 0, W: W_max,
})
J_max_min = J_opt_A.subs({v_bar: 0, V: V_max, w_bar: 0, W: W_max})
logger.info(
   f"  - The max-min cost is given by: {J_max_min}\n" +
   f"  - The inner minimizer is unique and given by: {Uq_opt_max_min}"
)

v_bar_guess, V_guess = r_v, V_ref
w_bar_guess, W_guess = -r_w, W_ref
logger.info("**\nDisturbance guess against the inner min policy**")
logger.info(
    f"  - Take disturbances v_bar={v_bar_guess}, V={V_guess} and " +
    f"w_bar={w_bar_guess}, W={W_guess} which belong to the ambiguity set."
)
J_guess = J.subs({
    v_bar: v_bar_guess, V: V_guess,
    w_bar: w_bar_guess, W: W_guess,
    q_0: Uq_opt_max_min[0], q_1: Uq_opt_max_min[1],
    U_0_0: Uq_opt_max_min[2], U_1_0: Uq_opt_max_min[3], U_1_1: Uq_opt_max_min[4]
})
logger.info(
    f"  - The cost of the guessed disturbances is: {J_guess} " +
    f"({float(J_guess)})\n" +
    f"  ==> This is strictly larger than the max-min cost: {J_max_min} " +
    f"({float(J_max_min)})\n"
)

# Automated analytical analysis
# ==========================
logger.info("\nAUTOMATED ANALYTICAL ANALYSIS**")

game.symbolic_max_min_analysis()

# Grid search analysis
# ==========================
logger.info("**\nGRID SEARCH ANALYSIS**")

# Pick grid search parameters
# Note: in the 1D case `N_v_cov_theta` and `N_w_cov_theta` are irrelevant.
grid_params_max_min = {
    "N_v_loc": 3, "N_v_cov_eig": 3, "N_v_cov_theta": 1,
    "N_w_loc": 3, "N_w_cov_eig": 3, "N_w_cov_theta": 1,
}
grid_params_br = {
    "N_v_loc": 3, "N_v_cov_eig": 3, "N_v_cov_theta": 1,
    "N_w_loc": 3, "N_w_cov_eig": 3, "N_w_cov_theta": 1,
}

game.analyze_max_min_via_grid_search(
    grid_params_max_min=grid_params_max_min,
    grid_params_br=grid_params_br,
)

logger.info("Successfully finished the analyses.")
