# Typing
from typing import Optional, Callable, TypeVar, Generic, cast, overload, \
    Literal, Sequence

# Python
import random

# NumPy
import numpy as np

# DR-LQG
from drlqg.minmax.best_response_iterations import BestResponseIterations

# Utils
from alutils import get_logger
logger = get_logger(__name__)

ActionX = TypeVar("ActionX")
ActionY = TypeVar("ActionY")

class ZeroSumGame(Generic[ActionX, ActionY]):
    """
    Zero-sum games class where player A and player B play in an adversarial
    setting. In particular, player A is said to be the "minimizer" and aims to
    minimize the payoff, while player B is said to be the "maximizer" and aims
    to maximize the payoff.
    """

    def __init__(
            self,
            payoff: Callable[[ActionX, ActionY], float],
            best_response_x: Callable[[ActionY], Sequence[ActionX]],
            best_response_y: Callable[[ActionX], Sequence[ActionY]]
        ):
        self.__payoff = payoff
        self.__best_response_x = best_response_x
        self.__best_response_y = best_response_y
        pass

    def payoff(self, x: ActionX, y: ActionY) -> float:
        """
        Payoff function for the zero-sum game.

        Args:
            x: `ActionX` player A's action.
            y: `ActionY` player B's action.

        Returns:
            payoff: `float` payoff for player A.
        """
        return self.__payoff(x, y)

    def J(self, x: ActionX, y: ActionY) -> float:
        """
        Alias for the payoff function `payoff`.
        """
        return self.payoff(x, y)

    def best_response_x(self, y: ActionY) -> Sequence[ActionX]:
        """
        Best response actions `x` for player A given player B's action `y`.

        Args:
            y: `ActionY` player B's action.

        Returns:
            x: `Sequence[ActionX]` player A's best response set of actions.
        """
        return self.__best_response_x(y)

    def best_response_y(self, x: ActionX) -> Sequence[ActionY]:
        """
        Best response actions `y` for player B given player A's action `x`.

        Args:
            x: `ActionX` player A's action.

        Returns:
            y: `Sequence[ActionY]` player B's best response set of actions.
        """
        return self.__best_response_y(x)

    @overload
    def is_nash(
            self,
            x: ActionX,
            y: ActionY,
            *,
            rtol: float = ...,
            atol: float = ...,
            return_payoffs: Literal[False] = False
        ) -> bool: ...

    @overload
    def is_nash(
            self,
            x: ActionX,
            y: ActionY,
            *,
            rtol: float = ...,
            atol: float = ...,
            return_payoffs: Literal[True]
        ) -> tuple[bool, float, float]: ...

    def is_nash(
            self,
            x: ActionX,
            y: ActionY,
            *,
            rtol: float = 1e-5,
            atol: float = 1e-5,
            return_payoffs: bool = False
        ) -> bool | tuple[bool, float, float]:
        """
        Check if the action pair `(x, y)` is Nash equilibrium.

        Args:
            x: `ActionX` player A's action.
            y: `ActionY` player B's action.

        Returns:
            is_nash: `bool` True if the action pair `(x, y)` is Nash
                equilibrium, False otherwise.

        Optional Returns:
            J_low:  `float` the payoff of player A's best response to player B's
                    provided action `y`.
            J_high: `float` the payoff of player B's best response to player A's
                    provied action `x`.
        """
        J = self.payoff(x, y)
        J_low = self.payoff(self.best_response_x(y)[0], y)
        J_high = self.payoff(x, self.best_response_y(x)[0])

        if J_low > J * (1 + rtol) + atol or J > J_high * (1 + rtol) + atol:
            raise ValueError(
                "Something went wrong in the best-response payoff computations."
            )

        is_nash = bool(np.isclose(J, J_high, rtol=rtol, atol=atol) and \
                       np.isclose(J, J_low, rtol=rtol, atol=atol))

        if return_payoffs:
            return is_nash, J_low, J_high
        return is_nash

    @overload
    def solve_iterated_best_response(
            self,
            x_init: Optional[ActionX] = ...,
            y_init: Optional[ActionY] = ...,
            distance: Optional[Callable[[ActionX | ActionY,
                                         ActionX | ActionY], float]] = None,
            eps: Optional[float] = ...,
            *,
            distance_x: Optional[Callable[[ActionX, ActionX], float]] = ...,
            eps_x: Optional[float] = ...,
            distance_y: Optional[Callable[[ActionY, ActionY], float]] = ...,
            eps_y: Optional[float] = ...,
            max_num_iterations: int = ...,
            return_details: Literal[False] = False,
    ) -> tuple[ActionX, ActionY]: ...

    @overload
    def solve_iterated_best_response(
            self,
            x_init: Optional[ActionX] = ...,
            y_init: Optional[ActionY] = ...,
            distance: Optional[Callable[[ActionX | ActionY,
                                         ActionX | ActionY], float]] = None,
            eps: Optional[float] = ...,
            *,
            distance_x: Optional[Callable[[ActionX, ActionX], float]] = ...,
            eps_x: Optional[float] = ...,
            distance_y: Optional[Callable[[ActionY, ActionY], float]] = ...,
            eps_y: Optional[float] = ...,
            max_num_iterations: int = ...,
            return_details: Literal[True],
    ) -> tuple[ActionX, ActionY, BestResponseIterations[ActionX, ActionY]]: ...

    def solve_iterated_best_response(
            self,
            x_init: Optional[ActionX] = None,
            y_init: Optional[ActionY] = None,
            distance: Optional[Callable[[ActionX | ActionY,
                                         ActionX | ActionY], float]] = None,
            eps: Optional[float] = None,
            *,
            distance_x: Optional[Callable[[ActionX, ActionX], float]] = None,
            eps_x: Optional[float] = None,
            distance_y: Optional[Callable[[ActionY, ActionY], float]] = None,
            eps_y: Optional[float] = None,
            max_num_iterations: int = int(1e5),
            return_details: bool = False,
        ) -> tuple[ActionX, ActionY] | \
             tuple[ActionX, ActionY, BestResponseIterations[ActionX, ActionY]]:
        """
        Attempt solving the zero-sum game using best iterate response algorithm.

        Partially Required Args:
            x_init: `ActionX` initial action for player A.
            y_init: `ActionY` initial action for player B.

        Note:
            Either `x_init` or `y_init` must be provided, not both.

        Optional Args:
            distance: `Callable[[ActionX | ActionY, ActionX | ActionY], float]`
                      distance function used to detect potential equilibriums
                      for the actions `x` of player A and the actions `y` of
                      player B. Default is the Euclidean distance.
            eps:      `float` distance tolerance used to detect potential
                      equilibriums, both for players A and B. Default is 1e-6.
            max_num_iterations: `int` maximum number of iterations if convergence
                                is not reached. Default is 1e5.
            return_details: `bool` whether to return iteration details. Default
                            is False.

        Returns:
            x: `ActionX` best response action for player A.
            y: `ActionY` best response action for player B.

        Optional Returns:
            details: `BestResponseIterations` details of the best response
                      iterations.
        """
        # Check inputs
        if x_init is None and y_init is None:
            raise ValueError("Either `x_init` or `y_init` must be provided.")
        if x_init is not None and y_init is not None:
            raise ValueError(
            "Either `x_init` or `y_init` must be provided, not both."
        )

        if distance is None and distance_x is None and distance_y is None:
            distance = lambda x, y: \
                float(np.linalg.norm(cast(np.ndarray, x) - cast(np.ndarray, y)))
        elif distance is None and (distance_x is None or distance_y is None):
            raise ValueError(
                "If `distance` is not provided, then `distance_x` and "
                "`distance_y` must both be provided."
            )
        elif distance is not None and \
            (distance_x is not None or distance_y is not None):
            raise ValueError(
                "If `distance` is provided, then `distance_x` and `distance_y` "
                "must not be provided."
            )

        if eps is None and eps_x is None and eps_y is None:
            eps = 1e-6
        elif eps is None and (eps_x is None or eps_y is None):
            raise ValueError(
                "If `eps` is not provided, then `eps_x` and `eps_y` must both "
                "be provided."
            )
        elif eps is not None and (eps_x is not None or eps_y is not None):
            raise ValueError(
                "If `eps` is provided, then `eps_x` and `eps_y` must not be "
                "be provided."
            )

        # Pick distances and epsilons
        if distance is not None:
            distance_x, distance_y = distance, distance
        if eps is not None:
            eps_x, eps_y = eps, eps
        assert distance_x is not None and distance_y is not None
        assert eps_x is not None and eps_y is not None

        # Define order of the iterations
        order = "xy" if x_init is not None else "yx"

        # Initialize the missing action
        x = x_init if x_init is not None else \
            self.best_response_x(cast(ActionY, y_init))[0]
        y = y_init if y_init is not None else \
            self.best_response_y(cast(ActionX, x_init))[0]

        # Save details
        details = BestResponseIterations(order)
        if return_details:
            details.append(x, y, None, self.payoff(x, y), order)

        # Iterate
        i = 0
        while i < max_num_iterations:

            # Pick any best response from the set of best responses
            if order == "xy":
                x_new = random.choice(self.best_response_x(y))
                y_new = random.choice(self.best_response_y(x_new))
            else:
                y_new = random.choice(self.best_response_y(x))
                x_new = random.choice(self.best_response_x(y_new))

            # Save details
            if return_details:
                if order == "xy":
                    intermediate_payoff = self.payoff(x_new, y)
                else:
                    intermediate_payoff = self.payoff(x, y_new)
                details.append(
                    x_new, y_new,
                    intermediate_payoff, self.payoff(x_new, y_new),
                    order
                )

            # Check convergence
            if distance_x(x, x_new) < eps_x and distance_y(y, y_new) < eps_y:
                break

            # Update actions
            x, y = x_new, y_new

            # Increment iteration counter
            i += 1

        # Convergence verification
        converged = not i == max_num_iterations
        if not converged:
            logger.warning(
                f"Iterated best response did not converge after "
                f"{max_num_iterations} iterations.")

        if return_details:
            details.converged = converged
            return x, y, details
        return x, y
