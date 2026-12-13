# Pytest
import pytest

# Typing
from typing import Callable, Iterator

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg.distributions import Normal
from drlqg.systems import LinearZeroMeanGaussianSystem, LinearGaussianSystem, \
    LTIZeroMeanGaussianSystem
from drlqg.controllers import HistoryAffineController
from drlqg.disturbances import StationaryNormalDisturbancesXVW, \
    StationaryZeroMeanNormalDisturbancesXVW
from drlqg.game import DRAffineStationaryGaussian1DGame, \
    DRAffineStationaryGaussianGame, DRLinearStationaryZeroMeanGaussianGame

def test_dr_game_assumptions():
    n, m, p, T = 2, 3, 5, 7

    # Not zero means
    with pytest.raises(Exception):
        DRLinearStationaryZeroMeanGaussianGame(
            system=LTIZeroMeanGaussianSystem.random(n, m, p, T),
            x_reference=Normal(2 * np.ones(n), np.eye(n)),
            v_reference=Normal(0 * np.ones(n), np.eye(n)),
            w_reference=Normal(0 * np.ones(p), np.diag(np.random.rand(p) + 3)),
            r_x_bound=0,
            r_v_bound=7,
            r_w_bound=2,
        )

    with pytest.raises(Exception):
        DRLinearStationaryZeroMeanGaussianGame(
            system=LinearZeroMeanGaussianSystem.random(n, m, p, T),
            x_reference=Normal(np.zeros(n), np.eye(n)),
            v_reference=Normal(2 * np.ones(n), np.eye(n)),
            w_reference=Normal(0 * np.ones(p), np.diag(np.random.rand(p) + 3)),
            r_x_bound=3,
            r_v_bound=7,
            r_w_bound=2,
        )

    with pytest.raises(Exception):
        DRLinearStationaryZeroMeanGaussianGame(
            system=LinearZeroMeanGaussianSystem.random(n, m, p, T),
            x_reference=Normal(np.zeros(n), np.eye(n)),
            v_reference=Normal(0 * np.ones(n), 2 * np.eye(n)),
            w_reference=Normal(3 * np.ones(p), np.diag(np.random.rand(p) + 3)),
            r_x_bound=1,
            r_v_bound=7,
            r_w_bound=2,
        )

    # Not positive definite covariance matrices
    # TODO pos. def. assumption on covariance matrices or not?
#    with pytest.raises(Exception):
#        DRLinearStationaryZeroMeanGaussianGame(
#            system=LinearZeroMeanGaussianSystem.random(n, m, p, T),
#            x_reference=Normal(np.zeros(n), np.eye(n)),
#            v_reference=Normal(0 * np.ones(n), 0 * np.eye(n)),
#            w_reference=Normal(0 * np.ones(p), np.diag(np.random.rand(p) + 3)),
#            r_x_bound=1,
#            r_v_bound=7,
#            r_w_bound=2,
#        )

    # TODO pos. def. assumption on covariance matrices or not?
    #with pytest.raises(Exception):
    #    DRLinearStationaryZeroMeanGaussianGame(
    #        system=LinearZeroMeanGaussianSystem.random(n, m, p, T),
    #        x_reference=Normal(np.zeros(n), np.eye(n)),
    #        v_reference=Normal(0 * np.ones(n), np.eye(n)),
    #        w_reference=Normal(0 * np.ones(p), np.zeros((p, p))),
    #        r_x_bound=1,
    #        r_v_bound=7,
    #        r_w_bound=2,
    #    )
#

    DRLinearStationaryZeroMeanGaussianGame(
        system=LinearZeroMeanGaussianSystem.random(n, m, p, T),
        x_reference=Normal(np.zeros(n), np.eye(n)),
        v_reference=Normal(np.zeros(n), 3 * np.eye(n)),
        w_reference=Normal(np.zeros(p), 4 * np.eye(p)),
        r_x_bound=1,
        r_v_bound=7,
        r_w_bound=2,
    )

def test_linear_zero_mean_gaussian_game_disturbances_local_optimality(
        n: int = 2, m : int = 3, p: int = 5, T: int = 7,
    ):

    system = LinearZeroMeanGaussianSystem.random(n, m, p, T)
    v_reference = Normal(np.zeros(n), np.diag(np.random.rand(n) + 3))
    w_reference = Normal(np.zeros(p), 2 * np.eye(p))
    r_v_bound = 7
    r_w_bound = 2
    x_0_distribution = Normal(np.zeros(n), np.zeros((n, n)))

    game = DRLinearStationaryZeroMeanGaussianGame(
        system=system,
        x_reference=x_0_distribution,
        v_reference=v_reference,
        w_reference=w_reference,
        r_x_bound=0,
        r_v_bound=r_v_bound,
        r_w_bound=r_w_bound,
    )

    policy = HistoryAffineController.random(n, m, p, T, affine_term=False)
    policy = HistoryAffineController(policy.U_t_tau / 10, policy.q_t)

    def cost_fct(vw: tuple[Normal, Normal]) -> float:
        xvw = StationaryZeroMeanNormalDisturbancesXVW(
            x=x_0_distribution,
            v=vw[0],
            w=vw[1],
            T=T
        )
        return DRAffineStationaryGaussianGame.expected_cost(game, policy, xvw)

    def feasible_fct(vw: tuple[Normal, Normal]) -> bool:
        xvw = StationaryZeroMeanNormalDisturbancesXVW(
            x=x_0_distribution,
            v=vw[0],
            w=vw[1],
            T=T
        )
        return game.in_ambiguity_set(xvw, rtol=1e-10, atol=1e-9)

    _, v, w = game.best_disturbances_responses_to_policy(policy)[0]

    validate_locally_optimal_disturbances_vw(
        cost_fct=cost_fct,
        feasible_fct=feasible_fct,
        disturbances_vw = (v, w),
        perturb_mean=False
    )

def test_affine_gaussian_1D_game_disturbances_local_optimality():

    n, m, p, T = 1, 1, 1, int(np.random.randint(2, 15))
    system = LinearGaussianSystem.random(n, m, p, T)

    v_reference = Normal(np.random.choice([0, 2, 5]) * np.ones(n),
                         np.diag(np.random.rand(n) + 3))
    w_reference = Normal(np.random.choice([0, 3, 6]) * np.ones(p),
                         np.diag(np.random.rand(p) + 2))
    r_v_bound = int(np.random.choice([0, 3, 6, 9]))
    r_w_bound = int(np.random.choice([0, 2, 7, 8]))

    x_0_distribution = Normal(np.random.choice([0, 1, 2]) * np.ones(n),
                              (lambda x: x @ x.T)(np.random.randn(n, n)))

    game = DRAffineStationaryGaussian1DGame(
        system=system,
        x_reference=x_0_distribution,
        v_reference=v_reference,
        w_reference=w_reference,
        r_x_bound=0,
        r_v_bound=r_v_bound,
        r_w_bound=r_w_bound,
    )

    policy = HistoryAffineController.random(n, m, p, T) # with affine term

    def cost_fct(vw: tuple[Normal, Normal]) -> float:
        xvw = StationaryNormalDisturbancesXVW(x_0_distribution, *vw, T)
        return game.expected_cost(policy, xvw)

    def feasible_fct(vw: tuple[Normal, Normal]) -> bool:
        xvw = StationaryNormalDisturbancesXVW(x_0_distribution, *vw, T)
        return game.in_ambiguity_set(xvw, rtol=1e-10, atol=1e-9)

    _, v, w = game.best_disturbances_responses_to_policy(policy)[0]

    validate_locally_optimal_disturbances_vw(
        cost_fct=cost_fct,
        feasible_fct=feasible_fct,
        disturbances_vw = (v, w),
        perturb_mean=True,
    )

@pytest.mark.slow
def test_disturbances_local_optimality_random():
    # Random seed
    np.random.seed(0)

    for _ in range(50):
        n, m, p, T = map(lambda x: int(x), np.random.randint(1, 10, size=4))
        test_linear_zero_mean_gaussian_game_disturbances_local_optimality(
            n, m, p, T
        )
        test_affine_gaussian_1D_game_disturbances_local_optimality()

# Structures
Disturbances_v_w = tuple[Normal, Normal]
def validate_locally_optimal_disturbances_vw(
        cost_fct: Callable[[Disturbances_v_w], float],
        feasible_fct: Callable[[Disturbances_v_w], bool],
        disturbances_vw: Disturbances_v_w,
        perturb_mean: bool = False,
    ) -> None:
    """
    Validates that the disturbances are locally optimal for the given policy
    with respect to all "nearby" Gaussian disturbances that lie in the ambiguity
    set.
    """
    # Optimal cost
    J_optimal = cost_fct(disturbances_vw)

    def validate_inferior_disturbances_vw(v_p: Normal, w_p: Normal) -> bool:
        if not feasible_fct((v_p, w_p)):
            return True
        # TODO: inefficient cost evaluation
        J_p = cost_fct((v_p, w_p))
        if J_p >= J_optimal * (1 + 1e-7):
            raise ValueError(
                f"The perturbation does not appear to be locally optimal. " +
                f"Got J_optimal: {J_optimal}, J_pertured: {J_p}."
            )
        return True

    # Unpack optimal disturbances
    v, w = disturbances_vw

    # Perturb mean of v and w
    if perturb_mean:
        for v_mean_p in vector_perturbations(v.mean):
            v_p = Normal(v_mean_p, v.cov)
            validate_inferior_disturbances_vw(v_p, w)

        for w_mean_p in vector_perturbations(w.mean):
            w_p = Normal(w_mean_p, w.cov)
            validate_inferior_disturbances_vw(v, w_p)

    # Perturb covariance of v and w
    for v_cov_p in symmetric_pos_def_matrix_perturbations(v.cov):
        v_p = Normal(v.mean, v_cov_p)
        validate_inferior_disturbances_vw(v_p, w)

    for w_cov_p in symmetric_pos_def_matrix_perturbations(w.cov):
        w_p = Normal(w.mean, w_cov_p)
        validate_inferior_disturbances_vw(v, w_p)

def vector_perturbations(
        x: NDArray, eps: float | None = None
    ) -> Iterator[NDArray]:
    """
    Generates vector perturbations.

    Inputs
    - x: `NDArray(n,)` input vector.

    Optional Inputs
    - eps: `float` perturbation size. If `None`, it is set to a special value
           based on the input vector. Default is `None`.

    Returns
    - iter: An iterator over all the possible perturbations.
    """
    if not isinstance(x, np.ndarray) or not x.ndim == 1:
        raise ValueError("Input must be a 1D NumPy array.")

    if eps is None:
        eps = max(1e-5, np.abs(x).max()/1e3)

    perturbation = np.zeros(len(x))
    for i in range(len(x)):
        perturbation[i] = 1
        yield x + eps * perturbation
        yield x - eps * perturbation
        perturbation[i] = 0

def symmetric_pos_def_matrix_perturbations(
        X: NDArray, eps: float | None = None
    ) -> Iterator[NDArray]:
    """
    Generates symmetric positive-definite matrix "perturbations".

    Inputs
    - x: `NDArrray(n, n)` input symmetric positive-definite matrix.

    Optional Inputs
    - eps: `float` perturbation size. If `None`, it is set to a special value
           based on the input vector. Default is `None`.

    Returns
    - iter: An iterator over all the possible perturbations.
    """
    if not np.allclose(X, X.T):
        raise ValueError("Matrix is not symmetric.")
    eig_min = np.min(np.linalg.eigvalsh(X))
    if not eig_min > 1e-20:
        raise ValueError("Matrix is not positive-definite.")

    n = len(X)

    if eps is None:
        eps = max(1e-5, np.abs(X).max()/1e3)

    for i in range(n):
        for j in range(i, n):
            perturbation = np.zeros((n, n))
            perturbation[i, j] += 0.5
            perturbation[j, i] += 0.5

            X_p = X + eps * perturbation # positive-definite
            yield X_p

            X_p = X - eps * perturbation # not necessarily positive-definite
            # Verify is still positive-definite
            if eps < eig_min or np.linalg.eigvalsh(X_p)[0] > 1e-20:
                yield X_p
