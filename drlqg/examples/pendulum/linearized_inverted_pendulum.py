from __future__ import annotations

# NumPy
import numpy as np

# DR-LQG
from drlqg.systems import LTIZeroMeanGaussianSystem
from drlqg.utils import continuous2discrete

# DR-LQG Pendulum
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum

class LinearizedInvertedPendulum(LTIZeroMeanGaussianSystem, InvertedPendulum):
    """
    Linearized inverted pendulum system.

    See the InvertedPendulum class for more details.
    """

    def __init__(self, *args, **kwargs):
        # InvertedPendulum constructor
        InvertedPendulum.__init__(self, *args, **kwargs)

        # Parameters
        I, m_c, m_p, l = self.I, self.m_c, self.m_p, self.l
        b, g = self.b_cart, self.g

        # Continous-time linear system
        den = I*(m_c+m_p) + m_c*m_p*l**2
        A_c = np.array([
            [0,                   1,                       0, 0],
            [0, -(I+m_p*l**2)*b/den,     (m_p**2*g*l**2)/den, 0],
            [0,                   0,                       0, 1],
            [0,        -m_p*l*b/den,   m_p*g*l*(m_c+m_p)/den, 0]
        ])
        B_c = np.array([
            [               0],
            [(I+m_p*l**2)/den],
            [               0],
            [       m_p*l/den]
        ])

        # Convert to discrete-time linear system
        A, B, _ = continuous2discrete(A_c, B_c, np.zeros(0), self.dt)

        # LTIZeroMeanGaussianSystem constructor
        # Note: the attributes self.v, self.w, self.C, self.Q and self.R that
        #       were set by InvertedPendulum will be overwritten by the
        #       LTIZeroMeanGaussianSystem constructor.
        R = np.array([[self.R_u]])
        LTIZeroMeanGaussianSystem.__init__(
            self, A=A, B=B, C=self._C, Q=self._Q, P=None, R=R,
            v_cov=self._v.cov, w_cov=self._w.cov,
        )

    @staticmethod
    def from_inverted_pendulum(
            pendulum: InvertedPendulum
        ) -> LinearizedInvertedPendulum:
        """
        Create a `LinearizedInvertedPendulum` from an `InvertedPendulum`
        instance.
        """
        perfect_state_information = pendulum._C.shape == (4,4)

        return LinearizedInvertedPendulum(
            m_c=pendulum.m_c,
            m_p=pendulum.m_p,
            b_cart=pendulum.b_cart,
            l=pendulum.l,
            I=pendulum.I,
            g=pendulum.g,
            dt=pendulum.dt,
            Q=pendulum._Q,
            R_u=pendulum.R_u,
            cov_v=pendulum._v.cov,
            cov_w=pendulum._w.cov,
            integration=pendulum.integration,
            perfect_state_information=perfect_state_information,
        )
