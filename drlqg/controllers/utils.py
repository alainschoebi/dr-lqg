from __future__ import annotations

# Typing
from typing import Callable, TypeVar, ParamSpec, cast, TYPE_CHECKING

# Python
import functools

# DR-LQG
if TYPE_CHECKING:
    from drlqg.controllers.lqg import LQGController
    from drlqg.controllers.lqg_zero_mean import LQGZeroMeanController

# Utils
from alutils import get_logger
logger = get_logger(__name__)

P = ParamSpec("P")
R = TypeVar("R")

def for_finite_horizon_controllers_only(
    method: Callable[P, R]
) -> Callable[P, R]:
    @functools.wraps(method)
    def wrapper(self: LQGZeroMeanController | LQGZeroMeanController,
                *args: P.args, **kwargs: P.kwargs) -> R:
        if self.is_infinite_horizon:
            raise ValueError(
                f"The method `{method.__name__}` is only defined for "
                f"controllers whose time horizon is finite (i.e., `T` must be "
                f"finite)."
            )
        if not self.time_horizon == self.system.time_horizon:
            raise ValueError(
                f"The method `{method.__name__}` is only defined for "
                f"controllers whose time horizon matches the time horizon of "
                f"the associated system (i.e., `T` must match "
                f"`system.T`)."
            )
        return method(self, *args, **kwargs)

    return cast(Callable[P, R], wrapper)
