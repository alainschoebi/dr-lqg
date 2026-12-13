from __future__ import annotations

# Typing
from typing import Callable, cast

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg import Timestep, Matrix, Vector, TimeHorizon, InfiniteTimeHorizon
from drlqg.controllers.controller import Controller
from drlqg.utils import no_inheritance_classmethod, time_bounded

# Utils
from alutils import Number

class AffineController(Controller[NDArray, NDArray]):
    """
    Memoryless affine controller where the control input is given via the law
        u_t = F_t @ y_t + q_t
    where F_t are q_t are matrices and vectors characterizing the controller.

    Note:
        Unlike `HistoryAffineController`, this `AffineController` does not
        maintain a history of the observations. It is suitable for systems where
        the control input can be computed solely from the current observation
        without the need of the history.
    """

    # Constructors
    def __init__(
            self,
            F_t: Callable[[Timestep], Matrix],
            q_t: Callable[[Timestep], Vector],
            time_horizon: TimeHorizon = InfiniteTimeHorizon
        ):
        """
        Construct a memoryless affine controller.

        Args:
            F_t: `(m, p)` control gain matrix at timestep `t`.
            q_t: `(m,)` control offset vector at timestep `t`.

        Optional Args:
            time_horizon: `(int)` or `np.inf` time horizon of the system.
                          Default is infinite horizon, i.e., `np.inf`.
        """
        super().__init__(time_horizon)

        if isinstance(F_t(0), Number):
            self.__F_t = lambda t: np.array([[F_t(t)]])
        elif isinstance(F_t(0), np.ndarray):
            self.__F_t = lambda t: cast(np.ndarray, F_t(t))
        else:
            raise TypeError(
                "The callable `F_t` must return a scalar, or a NumPy array."
            )

        if isinstance(q_t(0), Number):
            self.__q_t = lambda t: np.array([q_t(t)])
        elif isinstance(q_t(0), np.ndarray):
            self.__q_t = lambda t: cast(np.ndarray, q_t(t))
        else:
            raise TypeError(
                "The callable `q_t` must return a scalar, or a NumPy array."
            )

        m = self.F_t(0).shape[0]
        if not self.q_t(0).shape == (m,):
            raise ValueError("Incompatible dimensions between `F_t` and `q_t`.")

    @time_bounded("T-1")
    def F_t(self, t: Timestep) -> NDArray:
        """ `NDArray(m, p)`: Control gain matrix `F_t` at timestep `t`. """
        return self.__F_t(t)

    @time_bounded("T-1")
    def q_t(self, t: Timestep) -> NDArray:
        """ `NDArray(m,)`: Control offset vector `q_t` at timestep `t`. """
        return self.__q_t(t)

    @classmethod
    @no_inheritance_classmethod
    def from_lists(
            cls,
            F_t: list[Matrix],
            q_t: list[Vector]
        ) -> AffineController:
        """
        Construct a memoryless affine controller from lists of gain matrices and
        offset vectors.

        Args:
            F_t: list of `(m, p)` control gain matrices.
            q_t: list of `(m,)` control offset vectors.
        """

        if not len(F_t) == len(q_t):
            raise ValueError(
                "The length of the lists `F_t` and `q_t` must be equal."
            )

        return AffineController(
            F_t=lambda t: F_t[t],
            q_t=lambda t: q_t[t]
        )

    def _control_input(self, observation: NDArray) -> NDArray:
        t = self.timestep
        return self.F_t(t) @ observation + self.q_t(t)
