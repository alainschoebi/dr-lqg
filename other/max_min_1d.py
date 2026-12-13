# NumPy
import numpy as np

# Scipy
from scipy.optimize import minimize

# SymPy
import sympy as sp

# Utils
from alutils import get_logger
logger = get_logger(__name__)

# Logging
import logging
logging.basicConfig(level=logging.DEBUG)
get_logger("matplotlib").setLevel(logging.WARNING)

# Define variables
U, q = sp.symbols('U q')
R, P = sp.symbols('R P', positive=True)
A, B, C, mu_x, cov_x, sigma_w, sigma_v = sp.symbols('A B C mu_x cov_x sigma_w sigma_v', real=True)
w_bar, v_bar = sp.symbols('w_bar ν_bar', real=True)

# Define the expression
expr = (
    R * (U * C * mu_x + U * w_bar + q)**2
    + R * U**2 * C**2 * cov_x
    + R * U**2 * sigma_w**2
    + P * (A * mu_x + B * U * C * mu_x + B * U * w_bar + B * q + v_bar)**2
    + P * (A + B * U * C)**2 * cov_x
    + P * B**2 * U**2 * sigma_w**2
    + P * sigma_v**2
)

# Compute partial derivatives and solve
dq_expr = sp.diff(expr, q)
dU_expr = sp.diff(expr, U)

# Solve dq_expr = 0 for q
q_sol = sp.solve(dq_expr, q)[0]  # q = -U*(C*μ + ϖ) - (P*B*(A*μ + ν_bar))/(R + P*B**2)

# Substitute q_sol into dU_expr and solve for U
dU_sol = dU_expr.subs(q, q_sol)
U_sol = sp.solve(dU_sol, U)[0]

# Substitute back to get q_sol_final
q_sol_final = q_sol.subs(U, U_sol)

print("Analytical U:", U_sol)
print("Analytical q:", q_sol_final)

def f(params, R_val, P_val, A_val, B_val, C_val, mu_x_val, cov_x_val, sigma_w_val, sigma_v_bal, w_bar_val, v_bar_val):
    U_val, q_val = params
    term1 = R_val * (U_val * C_val * mu_x_val + U_val * w_bar_val + q_val)**2
    term2 = R_val * U_val**2 * C_val**2 * cov_x_val
    term3 = R_val * U_val**2 * sigma_w_val**2
    term4 = P_val * (A_val * mu_x_val + B_val * U_val * C_val * mu_x_val + B_val * U_val * w_bar_val + B_val * q_val + v_bar_val)**2
    term5 = P_val * (A_val + B_val * U_val * C_val)**2 * cov_x_val
    term6 = P_val * B_val**2 * U_val**2 * sigma_w_val**2
    term7 = P_val * sigma_v_bal**2
    return term1 + term2 + term3 + term4 + term5 + term6 + term7

# Example numerical values (arbitrary)
R_val, P_val = 1.0, 0.5
A_val, B_val, C_val, = 1.0, 1.0, 1.0
mu_x_val, cov_x_val = 5.0, 20.0

w_bar_val, v_bar_val = 0.2, 0.3
sigma_w_val, sigma_v_val = 0.1, 0.1

# Initial guess
initial_guess = [0.0, 0.0]

# Minimize
result = minimize(
    f, initial_guess,
    args=(R_val, P_val, A_val, B_val, C_val, mu_x_val, cov_x_val, sigma_w_val, sigma_v_val, w_bar_val, v_bar_val),
    method='L-BFGS-B'
)

print("\nNumerical U:", result.x[0])
print("Numerical q:", result.x[1])

# Substitute numerical values into analytical solutions
subs_dict = {
    R: R_val, P: P_val, A: A_val, B: B_val, C: C_val, mu_x: mu_x_val,
    cov_x: cov_x_val,
    sigma_w: sigma_w_val, sigma_v: sigma_v_val,
    w_bar: w_bar_val, v_bar: v_bar_val
}

U_analytical = float(U_sol.subs(subs_dict))
q_analytical = float(q_sol_final.subs(subs_dict))

print("\nAnalytical vs Numerical:")
print(f"U: {U_analytical:.6f} (analytical) vs {result.x[0]:.6f} (numerical)")
print(f"q: {q_analytical:.6f} (analytical) vs {result.x[1]:.6f} (numerical)")

r_v = 1
sigma_v_ref = 1
r_w = 5
sigma_w_ref = 1

def J(params) -> float:
    w_bar_val, v_bar_val = params
    sigma_v_val = sigma_v_ref + np.sqrt(r_v**2 - v_bar_val**2)
    sigma_w_val = sigma_w_ref + np.sqrt(r_w**2 - w_bar_val**2)

    Uq = minimize(
        f, [0.0, 0.0],
        args=(R_val, P_val, A_val, B_val, C_val, mu_x_val, cov_x_val, sigma_w_val, sigma_v_val, w_bar_val, v_bar_val),
        method='L-BFGS-B'
    )

    U_val, q_val = Uq.x[0], Uq.x[1]
    subs_dict = {
        R: R_val, P: P_val, A: A_val, B: B_val, C: C_val, mu_x: mu_x_val,
        cov_x: cov_x_val,
        sigma_w: sigma_w_val, sigma_v: sigma_v_val,
        w_bar: w_bar_val, v_bar: v_bar_val
    }
    U_analytical, q_analytical = U_sol.subs(subs_dict), q_sol_final.subs(subs_dict)

    cost = f((U_val, q_val), R_val, P_val, A_val, B_val, C_val, mu_x_val, cov_x_val, sigma_w_val, sigma_v_val, w_bar_val, v_bar_val)
    return -cost

bounds = ((0, r_w), (0, r_v))
max_result = minimize(
    J, [0., 0.],
    bounds=bounds,
    method='L-BFGS-B'
)

w_bar_val, v_bar_val = max_result.x[0], max_result.x[1]
sigma_v_val = sigma_v_ref + np.sqrt(r_v**2 - v_bar_val**2)
sigma_w_val = sigma_w_ref + np.sqrt(r_w**2 - w_bar_val**2)
subs_dict = {
    R: R_val, P: P_val, A: A_val, B: B_val, C: C_val, mu_x: mu_x_val,
    cov_x: cov_x_val,
    sigma_w: sigma_w_val, sigma_v: sigma_v_val,
    w_bar: w_bar_val, v_bar: v_bar_val
}

U_val, q_val = U_sol.subs(subs_dict), q_sol_final.subs(subs_dict)

print("\nMaximization Result:")
print(f"w_bar: {max_result.x[0]:.6f}, v_bar: {max_result.x[1]:.6f}")
print(f"U: {U_val:.6f}, q: {q_val:.6f}")
print(f"Maximized cost: {-max_result.fun:.6f}")
