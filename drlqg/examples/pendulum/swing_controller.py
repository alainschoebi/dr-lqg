# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg.controllers import Controller
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum

class SwingController(Controller):

    def __init__(self, pendulum: InvertedPendulum, k_swing: float = 5):
        super().__init__()
        self.pendulum = pendulum
        self.k_swing = k_swing

    def _control_input(self, observation: NDArray) -> float:

        # Unpack state
        x, x_dot, theta, theta_dot = tuple(observation)

        # Theta to phi transformation
        phi = theta + np.pi
        phi_dot = theta_dot

        m_p = self.pendulum.m_p
        m_c = self.pendulum.m_c
        l = self.pendulum.l
        I = self.pendulum.I
        g = self.pendulum.g

        # Current energy of the system
        E = 0.5 * (I + m_p * l**2) * phi_dot**2 + m_p * g * l * (1 - np.cos(phi))

        # desired energy so when pedulum is at angle pi
        Ed = 2 * m_p * g * l

        # Calculate E_tilde
        E_tilde = E - Ed
        x_ddot_d = self.k_swing * phi_dot * np.cos(phi) * E_tilde

        # Compute the components
        # term1 = C * X_dot
        term2 = (m_c + m_p) * x_ddot_d
        term3 = m_p * l * np.cos(phi)
        term3 *= (-m_p * l * x_ddot_d * np.cos(phi) - m_p * g * l * np.sin(phi))
        term3 /= (m_p * l**2 + I)
        term4 = -m_p * l * phi_dot**2 * np.sin(phi)

        # Full equation for the force F
        u = term2 + term3 + term4 #+ term1
        return u
