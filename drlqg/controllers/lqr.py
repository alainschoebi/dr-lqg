# Typing
from typing import Callable, cast, Optional, Literal

# NumPy
import numpy as np
from numpy.typing import NDArray

# SciPy
import scipy as sp
from scipy.linalg import solve_discrete_are

# Matplotlib
import matplotlib.pyplot as plt

# DR-LQG
from drlqg.definitions.structures import Timestep
from drlqg.systems import LinearZeroMeanGaussianSystem, \
     LTIZeroMeanGaussianSystem, LTISystem
from drlqg.controllers.controller import Controller
from drlqg.controllers.affine_controller import AffineController
from drlqg.utils import time_bounded, force_psd
from drlqg.controllers.utils import for_finite_horizon_controllers_only

# Utils
from alutils import get_logger
logger = get_logger(__name__)

class LQRController(AffineController):
    """
    Linear Quadratic Regulator (LQR) controller for systems with perfect state
    information. That is, the observations are precisely equal to the states.
    """

    def __init__(
            self,
            system: LinearZeroMeanGaussianSystem
        ):
        """
        Design a LQR controller for a given linear zero-mean Gaussian system.

        Note:
            The stage control cost matrices `R_t` are required to be positive
            definite.

        Inputs:
            system: `LinearZeroMeanGaussianSystem` system.
        """
        # Pre-initialize the time horizon of the controller
        Controller.__init__(self, time_horizon=system.time_horizon)

        if not isinstance(system, LinearZeroMeanGaussianSystem):
            logger.error(
                "LQR controller can only be used for systems of type " + \
                "`LinearGaussianSystem` i.e., for linear systems with " + \
                "Gaussian disturbances."
            )
            raise ValueError(
                "LQR controller can only be used for systems of type " + \
                "`LinearGaussianSystem` i.e., for linear systems with " + \
                "Gaussian disturbances."
            )

        # Verify that the control input cost matrices `R_t` are positive
        # definite (>0)
        if not system.R_t_appear_positive_definite():
            raise ValueError(
                "The LQR controller can only handle linear systems with " +
                "positive definite control input cost matrices, i.e., " +
                "`R_t > 0` for all t."
            )

        # Save associated system
        self.system = system

        # Infinite and finite horizon checks
        self.infinite_horizon = np.isinf(system.time_horizon)

        # Compute P_t matrices
        if self.infinite_horizon:
            if not isinstance(system, LTIZeroMeanGaussianSystem):
                raise ValueError(
                    "LQR controller cannot be used with an infinite " + \
                    "horizon for time-varying linear systems (`LinearSystem`)."
                )
            self.__P_t = self._compute_infinite_horizon_P()

        # Finite horizon
        else:
            self.__P_t = self._compute_finite_horizon_P_t()

        # Build affine controller
        q_t = lambda t: np.zeros((system.m,))
        def F_t(t: Timestep) -> NDArray:
            A_t, B_t, R_t = self.system.A_t, self.system.B_t, self.system.R_t
            R_BPB = R_t(t) + B_t(t).T @ self.P_t(t+1) @ B_t(t)

            # Compute U = -(R + BPB)^{-1} @ BPA
            # U = -sp.linalg.pinvh(R_BPB) @ B_t(t).T @ self.P_t(t+1) @ A_t(t)
            U = sp.linalg.solve(
                R_BPB,
                -B_t(t).T @ self.P_t(t+1) @ A_t(t),
                assume_a='pos'
            )
            return U

        super().__init__(F_t, q_t, time_horizon=system.time_horizon)

    @time_bounded("T")
    def P_t(self, t: Timestep) -> NDArray:
        return self.__P_t(t)

    @for_finite_horizon_controllers_only
    def _compute_finite_horizon_P_t(self) -> Callable[[Timestep], NDArray]:
        A_t, B_t, Q_t, P, R_t = self.system.A_t, self.system.B_t, \
                                self.system.Q_t, self.system.P, self.system.R_t

        n, m, p, T = self.system.dim
        P_t = np.zeros((T+1, n, n))
        P_t[T] = P

        # Solve recursion for P_t
        for t in range(T-1, -1, -1):
            if not np.linalg.det(R_t(t)) > 1e-20:
                raise ValueError(
                    "The LQR controller can only handle linear systems with " +
                    "positive definite control input cost matrices, i.e., " +
                    "`R_t > 0` for all t."
                )

            APA = A_t(t).T @ P_t[t+1] @ A_t(t)
            BPA = B_t(t).T @ P_t[t+1] @ A_t(t)
            R_BPB = R_t(t) + B_t(t).T @ P_t[t+1] @ B_t(t)

            R_BPB_inv = sp.linalg.pinvh(R_BPB)

            P_t[t] = force_psd(
                Q_t(t) + APA - BPA.T @ R_BPB_inv @ BPA
            )

        return lambda t: P_t[t]

    def _compute_infinite_horizon_P(self) -> Callable[[Timestep], NDArray]:
        self.system = cast(LTIZeroMeanGaussianSystem, self.system)
        A, B, Q, R = self.system.A, self.system.B, self.system.Q, self.system.R

        try:
            P_inf = solve_discrete_are(A, B, Q, R)
        except Exception as e:
            logger.error(
                f"Error while computing the infinite horizon LQR gain: {e}"
            )
            raise e
        return lambda t: P_inf

    @for_finite_horizon_controllers_only
    def ricatti_recursion_numerical_analysis(self) -> None:
        """
        Perform numerical analysis on the P_t matrices computed by the LQR
        controller.
        """
        A_t, B_t, Q_t, P, R_t = self.system.A_t, self.system.B_t, \
                                self.system.Q_t, self.system.P, self.system.R_t

        n, m, p, T = self.system.dim

        if not isinstance(self.system, LTISystem):
            logger.warning(
                "The Riccati recursion numerical analysis might not converge "
                "for time-varying linear systems. Consider using a "
                "`LTISystem` instead."
            )

        def P_with_force_psd(
                APA: NDArray,
                BPA: NDArray,
                Q: NDArray,
                level: Literal[0, 1, 2, 3],
                *,
                R_BPB_inv: Optional[NDArray] = None,
                BPA_R_BPB_inv_BPA: Optional[NDArray] = None,
            ) -> NDArray:
            if R_BPB_inv is None and BPA_R_BPB_inv_BPA is None or \
                R_BPB_inv is not None and BPA_R_BPB_inv_BPA is not None:
                raise ValueError(
                    "Either R_BPB_inv or BPA_R_BPB_inv_BPA must be " +
                    "provided, but not both."
                )
            # Handle level 1 slightly differently
            if level == 1:
                if R_BPB_inv is not None:
                    R_BPB_inv = force_psd(R_BPB_inv)

            if R_BPB_inv is not None:
                BPA_R_BPB_inv_BPA = BPA.T @ R_BPB_inv @ BPA
            BPA_R_BPB_inv_BPA = cast(NDArray, BPA_R_BPB_inv_BPA)

            # Apply force_psd
            if level in (0, 1):
                return Q + APA - BPA_R_BPB_inv_BPA
            if level == 2:
                return Q + APA - force_psd(BPA_R_BPB_inv_BPA)
            if level == 3:
                return force_psd(Q + APA - BPA_R_BPB_inv_BPA)
            else:
                raise ValueError(
                    f"Invalid level {level} for adaptive force_psd."
                )

        P_t_results = []
        for approach in range(5):
            P_t_results.append([])
            for force_psd_level in range(4):

                # Initialize P_t
                P_t = np.ma.zeros((T+1, n, n))
                P_t.mask = True
                P_t[T] = P

                # Solve recursion for P_t
                for t in range(T-1, -1, -1):
                    if not np.linalg.det(R_t(t)) > 1e-20:
                        raise ValueError(
                            "The LQR controller can only handle linear systems "
                            "with positive definite control input cost "
                            "matrices, i.e., `R_t > 0` for all t."
                        )

                    assert not P_t[t+1].mask.any()
                    P_t_1 = P_t[t+1].data
                    APA = A_t(t).T @ P_t_1 @ A_t(t)
                    BPA = B_t(t).T @ P_t_1 @ A_t(t)
                    R_BPB = R_t(t) + B_t(t).T @ P_t_1 @ B_t(t)

                    R_BPB_inv = None
                    BPA_R_BPB_inv_BPA = None

                    try:
                        # Approach n°0: NumPy inverse
                        if approach == 0:
                            R_BPB_inv = np.linalg.inv(R_BPB)

                        # Approach n°1: SciPy pseudo-inverse (for symmetric)
                        elif approach == 1:
                            R_BPB_inv = sp.linalg.pinvh(R_BPB)

                        # Approach n°2: Cholesky inverse
                        elif approach == 2:
                            L, lower = sp.linalg.cho_factor(R_BPB)
                            I = np.eye(m)
                            R_BPB_inv = sp.linalg.cho_solve((L, lower), I)

                        # Approach n°3: direct with Cholesky
                        elif approach == 3:
                            L, lower = sp.linalg.cho_factor(R_BPB)
                            Z = sp.linalg.cho_solve((L, lower), BPA)
                            BPA_R_BPB_inv_BPA = BPA.T @ Z

                        # Approach n°4: direct with SciPy solve for PSD matrices
                        elif approach == 4:
                            Z = sp.linalg.solve(R_BPB, BPA, assume_a='pos')
                            BPA_R_BPB_inv_BPA = BPA.T @ Z

                        # Unknown approach
                        else:
                            raise NotImplementedError("Unknown approach.")
                    # Stop recursion if an error occurs
                    except:
                        break

                    assert force_psd_level in (0, 1, 2, 3)
                    P_t[t] = P_with_force_psd(
                        APA, BPA, Q_t(t),
                        level=force_psd_level,
                        R_BPB_inv=R_BPB_inv,
                        BPA_R_BPB_inv_BPA=BPA_R_BPB_inv_BPA,
                    )

                # Store the results for this approach and force_psd level
                P_t_results[-1].append(P_t)

        # Plotting the results
        fig, axes = plt.subplots(
            nrows=5, ncols=4, figsize=(15, 10), sharex=True, sharey=True
        )
        Ts = np.arange(T+1)

        approaches_legends = [
            "NumPy inverse",
            "SciPy pseudo-inverse",
            "Cholesky inverse",
            "Direct with Cholesky",
            "Direct SciPy solve (PSD) "
        ]
        force_psd_legends = [
            "No PSD enforcement",
            r"force_psd($(R+B^TPB)^{-1}$)",
            r"force_psd($A^TPB (R + B^TPB)^{-1} B^TPA$)",
            r"force_psd($Q + A^TPA - \ldots$)"
        ]

        # Plot each approach and force_psd level
        for approach in range(5):
            for force_psd_level in range(4):
                ax = axes[approach, force_psd_level]
                if force_psd_level == 1 and approach in (3, 4):
                    ax.set_visible(False)
                    continue

                # Compute P_t traces with masks
                P_t_traces = np.linalg.trace(
                    P_t_results[approach][force_psd_level],
                )
                mask = P_t_results[approach][force_psd_level].mask[:, 0, 0]
                P_t_traces = np.ma.array(data=P_t_traces, mask=mask)

                # PLot
                ax.plot(Ts, P_t_traces)
                ax.tick_params(labelsize=8)

                # Annotate
                if approach == 0:
                    ax.set_title(
                        f"{force_psd_legends[force_psd_level]}",
                        fontsize=10
                    )
                if force_psd_level == 0:
                    ax.set_ylabel(
                        f"{approaches_legends[approach]}",
                        fontsize=10
                    )

        # Layout
        plt.tight_layout()
        plt.subplots_adjust(top=0.9, left=0.08, right=0.92, bottom=0.08)
        plt.ylim(0, np.linalg.trace(P_t_results[-1][-1]).max() * 1.5)
        fig.suptitle(r"Riccati recursion numerical stability", fontsize=16)
        fig.text(0.5, 0.04, r'Timestep $t$', ha='center', fontsize=12)
        fig.text(0.01, 0.5, r'$\mathrm{tr}(P_t)$', va='center',
                 rotation='vertical', fontsize=12)
        fig.text(
            0.5, 0.94,
            r"$P_t = Q + A^TP_{t+1}A - A^TP_{t+1}B(R + B^TP_{t+1}B)^{-1}B^TP_{t+1}A$",
            ha='center', fontsize=10
        )
        plt.show()
