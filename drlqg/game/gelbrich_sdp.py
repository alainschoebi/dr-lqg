# Typing
from typing import overload, Literal, Optional, cast

# NumPy
import numpy as np
from numpy.typing import NDArray

# SciPy
from scipy.optimize import bisect

# Utils
from alutils import get_logger
logger = get_logger(__name__)

@overload
def solve_sdp_optimization_gelbrich(
        G: NDArray,
        Z_ref: NDArray,
        r: float,
        return_optimal_lagrange_multiplier: Literal[False] = False,
    ) -> NDArray: ...

@overload
def solve_sdp_optimization_gelbrich(
    	G: NDArray,
    	Z_ref: NDArray,
    	r: float,
    	return_optimal_lagrange_multiplier: Literal[True]
	) -> tuple[NDArray, float]: ...

def solve_sdp_optimization_gelbrich(
	    G: NDArray,
    	Z_ref: NDArray,
    	r: float,
    	return_optimal_lagrange_multiplier: bool = False
	) -> NDArray | tuple[NDArray, float]:
	"""
	Solve the non-linear SDP optimization problem:

		max tr(G @ Z)

		s.t. Z >= 0,                 (positive semi-definite)
			 Gel(Z, Z_ref) <= r      (Gelbrich constraint)

	where the Gelbrich distance Gel(Z, Z_ref) is defined as:
		Gel(Z, Z_ref) = sqrt(tr(Z + Z_ref - 2(Z_ref^1/2 Z Z_ref^1/2)^1/2))).

    This equivalent to finding the unique solution `lambda > maxeig(G)` to the
	non-linear equation:
        tr(Z_ref @ G^2 @ (lambda I - G)^{-2}) = r^2,
	and then computing the optimal covariance matrix as:
        Z^* = lambda^2 * (lambda I - G)^{-1} @ Z_ref @ (lambda I - G)^{-1}.

	Assumptions:
        1. `G` is a nonzero symmetric positive semi-definite matrix (>=0, =/=0).
        2. `Z_ref` is a symmetric positive definite matrix (>0).
        3. `r` is a strictly positive scalar (>0).

	Args:
        G: `NDArray(n, n)` nonzero symmetric positive semi-definite
            matrix, i.e., G =/= 0 and G >= 0.
        Z_ref: `NDArray(n, n)` symmetric positive definite matrix, i.e.,
                Z_ref > 0.
        r: `float` strictly positive scalar (>0).

	Optional Args:
        return_optimal_lagrange_multiplier: `bool` if True, return the optimal
            Lagrange multiplier `lambda_star` along with the optimal covariance
            matrix `Z`. Defualt is False.

	Returns:
        Z: `NDArray(n, n)` symmetric positive semi-definite matrix (>=0), the
           optimal covariance matrix.
        lambda_star: `float` the optimal Lagrange multiplier if
                     `return_optimal_lagrange_multiplier` is True.
	"""
	# Assertions
	if not isinstance(G, np.ndarray) or not G.ndim == 2 or \
	   not isinstance(Z_ref, np.ndarray) or not Z_ref.ndim == 2:
		raise ValueError(
			"The matrix `G` and `Z_ref` must be 2D numpy arrays."
		)

	n = G.shape[0]
	if not G.shape == (n, n) or not np.allclose(G, G.T, rtol=1e-4) or \
	   not Z_ref.shape == (n, n) or not np.allclose(Z_ref, Z_ref.T):
		raise ValueError(
			"The matrices `G` and `Z_ref` must be symmetric matrices of " +
			"matching dimensions (n, n)."
		)

	if np.all(G == 0):
		raise ValueError("The matrix `G` must be a nonzero matrix.")
	if np.any(np.linalg.eigvalsh(G) < -1e-8):
		raise ValueError(
			"The matrix `G` must be a symmetric positive semi-definite " +
			"matrix, i.e., G >= 0."
		)

	if not np.all(np.linalg.eigvalsh(Z_ref) > 0):
		raise ValueError(
			"The matrix `Z_ref` must be a symmetric positive definite " +
			"matrix, i.e., Z_ref > 0."
		)

	if not isinstance(r, (int, float)) or r <= 0:
		raise ValueError(
			"The parameter `alpha` must be a strictly positive scalar (>0)."
		)

	# Eigendecomposition of G = P D P^T
	eig_G, P_G = np.linalg.eigh(G)
	PZP_eig2_diag = np.diag(P_G.T @ Z_ref @ P_G) * eig_G**2 # (n,)

	def equation_z(lambda_: float) -> float:
		return np.sum(PZP_eig2_diag / (lambda_- eig_G)**2) - r**2

	# Min and max eigenvalues of G
	min_eig_G: float = eig_G.min()
	max_eig_G: float = eig_G.max()
	assert eig_G[np.argmax(eig_G)] == eig_G[-1] # NumPy eig order check

	# Compute lambda and sigma ranges
	# range lambda_low <= lambda <= lambda_high and max_eig_G < lambda
	lambda_high:  float = max_eig_G + np.sqrt(np.sum(PZP_eig2_diag)) / r
	lambda_low_1: float = min_eig_G + np.sqrt(np.sum(PZP_eig2_diag)) / r
	lambda_low_2: float = max_eig_G + np.sqrt(PZP_eig2_diag[-1]) / r
	lambda_low = max(lambda_low_1, lambda_low_2)
	# lambda_high_from_Kuhn = max_eig_G * (1 + np.sqrt(np.trace(Z_ref)) / r)

	# Ensure max_eig_G < lambda_low
	lambda_low = max(lambda_low, max_eig_G + 1e-7)
	# Note: max_eig_G < lambda_high always holds (unless G = 0).

	# Handle issues when the bounds are too close to eachother
	lambda_star: float
	if abs(equation_z(lambda_low)) < 1e-10:
		lambda_star = lambda_low
	else:
		if equation_z(lambda_low) < 0:
			lambda_low -= min(1e-8, (lambda_low - max_eig_G)/2)
		if equation_z(lambda_high) > 0:
			lambda_high += 1e-8

		# Solve for lambda using the bisection method
		lambda_star = cast(float, bisect(equation_z, lambda_high, lambda_low))

	# Compute maximizer Z
	lambdaI_G_inv = P_G @ np.diag(1/(lambda_star - eig_G)) @ P_G.T
	Z = lambda_star**2 * lambdaI_G_inv @ Z_ref @ lambdaI_G_inv # (n, n)

	# Return optimal Z (and lambda_star if requested)
	if return_optimal_lagrange_multiplier:
		return Z, lambda_star
	return Z

def solve_sdp_optimization_gelbrich_general(
        P: NDArray,
        cov_reference: NDArray,
        r: float,
		cov_optimal_substitute: Optional[NDArray] = None
    ) -> NDArray:
    """
	Solve the non-linear SDP optimization problem:

		max tr(G @ Z)

		s.t. Z >= 0,                 (positive semi-definite)
			 Gel(Z, Z_ref) <= r      (Gelbrich constraint)

	where the Gelbrich distance Gel(Z, Z_ref) is defined as:
		Gel(Z, Z_ref) = sqrt(tr(Z + Z_ref - 2(Z_ref^1/2 Z Z_ref^1/2)^1/2))).

    Under some assumptions, this is equivalent to to finding the unique solution
    `lambda > maxeig(G)` to the non-linear equation:
        tr(Z_ref @ G^2 @ (lambda I - G)^{-2}) = r^2,
	and then computing the optimal covariance matrix as:
        Z^* = lambda^2 * (lambda I - G)^{-1} @ Z_ref @ (lambda I - G)^{-1}.

    Note:
        This function is a generalization of the
        `solve_sdp_optimization_gelbrich` function, where:
            - the matrix `G` is allowed to be the zero matrix,
            - the radius `r` is allowed to be zero, and,
            - if `r==0`, the reference covariance `Z_ref` is allowed to be
            positive semi-definite (instead of positive definite).

	Assumptions:
        1. `G` is a symmetric positive semi-definite matrix (>=0).
        2. `Z_ref` is a symmetric positive definite matrix (>0), or a positive semi-
        definite matrix (>=0) if `r==0`.
        3. `r` is a nonnegative scalar (>=0).

	Args:
        P: `NDArray(n, n)` symmetric positive semi-definite matrix, i.e.,
           G >= 0.
        Z_ref: `NDArray(n, n)` symmetric positive semi-definite matrix, i.e.,
                Z_ref >= 0.
        r: `float` nonnegative scalar (>=0).
        cov_optimal_substitute: `NDArray(n, n)` optional symmetric positive
                                semi-definite matrix (>=0) that is used as a
                                substitute for the optimal covariance matrix
                                if `P` is close to being a zero matrix.

	Returns:
        Z: `NDArray(n, n)` symmetric positive semi-definite matrix (>=0), the
           optimal covariance matrix.
    """
    # Almost zero matrix P (reached stationary point)
    eigval, eigvec = np.linalg.eigh(P)

    if r == 0:
        return cov_reference

    if np.any(eigval < 0):
        if np.any(eigval < -1e-2):
            raise ValueError(
                "The matrix `P` must be a symmetric positive semi-" +
                "definite matrix (>=0), but it has negative eigenvalues."
			)
        logger.warning("Clipping negative eigenvalues of `P` to zero.")
        eigval = np.clip(eigval, 0, None)
        P = eigvec @ np.diag(eigval) @ eigvec.T

    if np.all(eigval < 1e-12):
        logger.error(
            "The matrix `P` is close to the zero matrix. This may lead to " +
            "numerical issues. Returning the optimal covariance substitue " +
            "`cov_optimal_substitute` if provided, otherwise returning the " +
            "reference covariance `cov_reference`."
        )
        if cov_optimal_substitute is not None:
            logger.warning(
				"Using `cov_optimal_substitute` as the optimal covariance " +
				"matrix since `P` is close to be a zero matrix."
			)
            return cov_optimal_substitute
        return cov_reference

    if np.linalg.eigvalsh(cov_reference).min() < 1e-8:
        logger.error(
			"The matrix `cov_reference` must be a positive definite matrix " +
			"(>0) if the radius `r > 0` is strictly positive."
		)
        raise ValueError(
			"The matrix `cov_reference` must be a positive definite matrix " +
			"(>0) if the radius `r > 0` is strictly positive."
		)

    # Assumptions: P =/= 0, P >= 0, r > 0
    # Solve SDP problem under Gelbrich distance constraints
    return solve_sdp_optimization_gelbrich(
        G=P, Z_ref=cov_reference, r=r
    )
