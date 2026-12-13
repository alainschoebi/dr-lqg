# Typing
from typing import Optional, overload, Literal, Sequence

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg.distributions import Normal

@overload
def normal_2d_ellipse_points(
        normals: Normal | Sequence[Normal],
        *,
        projection: Optional[NDArray] = ...,
        std_factor: float = ...,
        num_points: int = ...,
        return_projection: Literal[False] = False
    ) -> tuple[NDArray, NDArray]: ...

@overload
def normal_2d_ellipse_points(
        normals: Normal | Sequence[Normal],
        *,
        projection: Optional[NDArray] = ...,
        std_factor: float = ...,
        num_points: int = ...,
        return_projection: Literal[True]
    ) -> tuple[NDArray, NDArray, NDArray]: ...

def normal_2d_ellipse_points(
        normals: Normal | Sequence[Normal],
        *,
        projection: Optional[NDArray] = None,
        std_factor: float = 2.0,
        num_points: int = 256,
        return_projection: bool = False
    ) -> tuple[NDArray, NDArray] | tuple[NDArray, NDArray, NDArray]:
    """
    Generate points on the ellipses (or lines/points in singular cases)
    defined by the Normal distributions in `normals`.

    Parameters
    ----------
    normals : Normal or Sequence[Normal]
        A single Normal distribution or a list of Normal distributions.

    projection : NDArray, optional
        A (d, 2) NumPy array representing the projection matrix to project the
        Normal distributions to 2D. If None, the function will compute a basis
        using PCA on the covariance matrices of the Normal distributions.

    std_factor : float, optional
        The factor by which the standard deviation is scaled to generate the
        points on the ellipse. Default is 2.0.

    num_points : int, optional
        The number of points to generate on each ellipse. Default is 256.

    return_basis : bool, optional
        If True, the function will return the 2x2 basis used for the PCA
        projection. Default is False.

    Returns
    -------
    points_mean: NDArray
        An array of shape `(2,)` or `(N, 2)` where `N` is
        the number of Normal distributions in `normals`. The array contains the
        2D means of the ellipses defined by the Normal distributions.

    points_std : NDArray
        An array of shape `(num_points, 2)` or `(N, num_points, 2)` where `N` is
        the number of Normal distributions in `normals`. The array contains the
        2D points on the ellipses defined by the Normal distributions.

    basis : NDArray, optional
        If `return_basis` is True, the function will also return the `(2, 2)`
        basis used for the PCA projection.
    """
    # Input verifications
    single_normal = False
    if isinstance(normals, Normal):
        single_normal = True
        normals = [normals]

    if not isinstance(normals, Sequence) or \
       not all(isinstance(n, Normal) for n in normals):
        raise TypeError("`normals` must be a list of Normal distributions.")

    if len(normals) == 0:
        basis_tuple = (np.empty((0, 2)), ) if return_projection else tuple()
        return np.empty((0, 2)), np.empty((0, num_points, 2)) + basis_tuple

    d = normals[0].dim
    if not all(n.dim == d for n in normals):
        raise ValueError(
            "All Normal distributions must have the same dimension."
        )

    # Extract mean and covariances
    locs = np.array([normal.loc for normal in normals]) # (N, d)
    covs = np.array([normal.cov for normal in normals]) # (N, d, d)

    # Compute basis
    U = np.eye(2)
    if d < 2:
        raise ValueError(
            "The dimension of the Normal distributions must be at least 2."
        )
    if projection is not None:
        if not isinstance(projection, np.ndarray) or \
           not projection.shape == (d, 2):
            raise ValueError(
                "If provided, the projection matrix `projection` must be a " +
                "NumPy (d, 2) matrix."
            )
        U = projection
	# PCA to project the distributions to two dimensions (d > 2 case)
    if projection is None and d > 2:
    	# Compute the mean of the differences of the covariance matrices
        x_covs_diff = covs[1:] - covs[:-1] # (N-1, d, d)
        mean_cov = np.mean(x_covs_diff, axis=0)
        _, eigvecs = np.linalg.eigh(mean_cov)
        U = eigvecs[:, :2] # (d, 2)

    # Project the locations and covariance matrices to 2D
    locs = (U.T @ locs[..., None])[..., 0] # (N, 2,)
    covs = U.T @ covs @ U # (N, 2, 2)

    # Avoid singular covariance matrices by using the pseudo-inverse
    cov_inv = np.linalg.pinv(covs) # (N, 2, 2)
    eigvals, eigvecs = np.linalg.eigh(cov_inv) # (N, 2) and (N, 2, 2)

    # Compute the principal vectors of the ellipse x^T COV^{-1} x = 1
    eps = 1e-8
    zero_eigvals = eigvals < eps # (N, 2)
    eigvals[zero_eigvals] = eps # avoid division by zero
    zero_eigvals = zero_eigvals[:, None, :][:, [0, 0], :] # (N, 2, 2)
    # Note: columns of P are the eigenvectors, i.e., along axis 2, not axis 3.
    P = eigvecs / np.sqrt(eigvals[:, None, :]) # (N, 2, 2)
    P[zero_eigvals] = 0 # zero principal vectors where eigvalues are zero

    # Generate points on the ellipse (or line/point in singular cases)
    theta = np.linspace(0, 2 * np.pi, num_points) # (S,) with S=num_points
    cos_sin = np.c_[np.cos(theta), np.sin(theta)][..., None] # (S, 2, 1)
    points_std = std_factor * P[:, None, :, :] @ cos_sin # (N, S, 2, 1)
    points_std = locs[:, None, :] + points_std[..., 0] # (N, S, 2)

    basis_tuple = (U, ) if return_projection else tuple()

    if single_normal:
        return (locs[0], points_std[0]) + basis_tuple
    else:
        return (locs, points_std) + basis_tuple
