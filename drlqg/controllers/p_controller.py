# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg.controllers.controller import Controller

class PController(Controller[NDArray, NDArray]):
    """
    A simple proportional controller that computes the control input via the
    linear control law
        u_t = P * y_t
    where P is a constant gain matrix and y_t is the observation at timestep t.
    """

    def __init__(self, P: NDArray):
        super().__init__()
        if not isinstance(P, np.ndarray):
            raise TypeError(
                f"Expected the argument `P` to be of type `np.ndarray`, but "
                f"got `{type(P)}` instead."
            )
        self.__P = P

    @property
    def P(self) -> NDArray:
        """ `NDArray`: The gain matrix of the controller. """
        return self.__P

    def _control_input(self, observation: NDArray) -> NDArray:
        return self.P @ observation
