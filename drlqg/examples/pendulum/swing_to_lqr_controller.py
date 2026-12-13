# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg.controllers import Controller, LQRController
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum
from drlqg.examples.pendulum.linearized_inverted_pendulum import \
    LinearizedInvertedPendulum
from drlqg.examples.pendulum.swing_controller import SwingController

class SwingToLQRController(Controller[float, NDArray]):

    def __init__(
            self,
            pendulum: InvertedPendulum,
            k_swing: float = 5,
            angle_threshold: float = np.deg2rad(13),
        ):
        super().__init__()
        linearized_pendulum = \
            LinearizedInvertedPendulum.from_inverted_pendulum(pendulum)
        # Swing controller
        self.swing_controller = SwingController(pendulum, k_swing)

        # LQR controller for linearized system
        self.lqr_controller = LQRController(linearized_pendulum)

        # Angle threshold for switching to LQR
        self.angle_threshold = angle_threshold
        self.switched = False

    def _control_input(self, observation: NDArray) -> float:

        # Unpack state
        x, x_dot, theta, theta_dot = tuple(observation)

        # Switch to LQR if the angle if pendulum is close to upright
        # Note: angles such as -360°, +360°, won't work since LQR controller
        #       brings the state to the origin.
        # Modify the observation to overcome +360° multiples? (TODO)
        if not self.switched and np.abs(theta) < self.angle_threshold:
            self.switched = True

        # If the angle is too far from upright, switch back to swing
        if self.switched and np.abs(theta) > self.angle_threshold * 3:
            self.switched = False

        # If we have switched to LQR, use the LQR controller
        if self.switched:
            return float(self.lqr_controller(observation)[0])
        # Otherwise keep using the swing controller
        return self.swing_controller(observation)

    def reset(self) -> None:
        """ Reset the controller. """
        super().reset()
        self.swing_controller.reset()
        self.lqr_controller.reset()
        self.switched = False
