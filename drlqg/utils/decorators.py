from __future__ import annotations

# Typing
from typing import Any, Callable, ParamSpec, TypeVar, cast, Literal

# Python
import functools
from functools import update_wrapper

# NumPy
import numpy as np

P = ParamSpec("P")
R = TypeVar("R")


def no_inheritance_classmethod(method: Callable[P, R]) -> Callable[P, R]:
    """ Decorate a class method that cannot be called from subclasses. """

    @functools.wraps(method)
    def wrapper(cls: Any, *args, **kwargs) -> R:
        class_name = method.__qualname__.split(".")[0]
        if not cls.__name__ == class_name:
            raise NotImplementedError(
                f"The `{method.__name__}` can only be called from "
                f"class `{class_name}`."
            )
        return method(cls, *args, **kwargs)

    return cast(Callable[P, R], classmethod(wrapper))


def no_inheritance_method(method: Callable[P, R]) -> Callable[P, R]:
    """ Decorate an instance method that cannot be called from subclasses. """

    @functools.wraps(method)
    def wrapper(self: Any, *args, **kwargs) -> R:
        class_name = method.__qualname__.split(".")[0]
        if not self.__class__.__name__ == class_name:
            raise NotImplementedError(
                f"The `{method.__name__}` method can only be called from "
                f"class `{class_name}`."
            )
        return method(self, *args, **kwargs)

    return cast(Callable[P, R], wrapper)


def finite_horizon_only(method: Callable[P, R]) -> Callable[P, R]:
    """ Decorate a method that is only defined for finite horizons. """

    @functools.wraps(method)
    def wrapper(self: Any, *args: P.args, **kwargs: P.kwargs) -> R:
        cls_name = self.__class__.__name__

        def raise_error() -> None:
            raise ValueError(
                f"The method `{method.__name__}` is only defined for finite "
                f"horizon `{cls_name}` (i.e., `time_horizon` must be finite)."
            )

        if hasattr(self, "is_infinite_horizon"):
            if self.is_infinite_horizon:
                raise_error()

        elif hasattr(self, "time_horizon"):
            if np.isinf(self.time_horizon):
                raise_error()
        else:
            raise ValueError(
                "The instance must have either `is_infinite_horizon` or " +
                "`time_horizon` attribute to check for finite horizon."
            )

        return method(self, *args, **kwargs)

    return cast(Callable[P, R], wrapper)


class TimeLimitedMethod:
    """ Descriptor for a method whose time argument has a finite bound. """

    def __init__(self, method: Callable[P, R], bound: str):
        self.method = method
        self.bound = bound
        update_wrapper(self, method)

    def __get__(
            self,
            instance: Any,
            owner: Any,
        ) -> TimeLimitedMethod | MethodWrapper:
        if instance is None:
            return self
        return MethodWrapper(self, instance)


class MethodWrapper:
    """ Bound wrapper that validates the time argument before a method call. """

    def __init__(self, decorator: TimeLimitedMethod, instance: Any):
        self.decorator = decorator
        self.instance = instance

        if hasattr(self.instance, "time_horizon"):
            T = self.instance.time_horizon
        elif hasattr(self.instance, "T"):
            T = self.instance.T
        else:
            raise ValueError(
                "The instance must have either `time_horizon` or `T` attribute."
            )

        if self.decorator.bound == "T":
            self.bound = T
        elif self.decorator.bound == "T-1":
            self.bound = T - 1
        else:
            raise NotImplementedError("Supported bounds are `T` and `T-1`.")
        update_wrapper(self, decorator.method)

    def __call__(self, t: int) -> R:
        if not isinstance(t, int) or t < 0 or t > self.bound:
            raise ValueError(
                f"Cannot access property `{self.decorator.method.__name__}` of "
                f"`{self.instance.__class__.__name__}` at t={t}. "
                f"The time step `t` must be an integer in the range: "
                f"[0, {self.bound}] (T={self.instance.T})"
            )
        return self.decorator.method(self.instance, t)

    def __repr__(self) -> str:
        return (
            f"Property `{self.decorator.method.__name__}` of "
            f"`{self.instance.__class__.__name__}` with time index "
            f"range [0, {self.bound}]."
        )


def time_bounded(bound: Literal["T", "T-1"]) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """
    Decorate a method whose time argument is bounded by `T` or `T-1`.

    Args:
        bound: upper bound, either `"T"` or `"T-1"`.
    """
    if bound not in ["T", "T-1"]:
        raise ValueError("Bound must be 'T' or 'T-1'")

    def decorator(method: Callable[P, R]) -> Callable[P, R]:
        return cast(Callable[P, R], TimeLimitedMethod(method, bound))

    return decorator
