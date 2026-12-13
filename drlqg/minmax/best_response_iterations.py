from __future__ import annotations

# Typing
from typing import Literal, TypeVar, Generic, cast, Callable, Optional

# NumPy
import numpy as np

# Python
from pathlib import Path

ActionX = TypeVar("ActionX")
ActionY = TypeVar("ActionY")

class BestResponseIteration(Generic[ActionX, ActionY]):
    def __init__(
            self,
            x: ActionX, y: ActionY,
            intermediate_payoff: float | None, final_payoff: float,
            order: Literal["xy", "yx"],
        ):
        if order not in ["xy", "yx"]:
            raise ValueError("Order must be 'xy' or 'yx'.")
        self.x = x
        self.y = y
        self.intermediate_payoff = intermediate_payoff
        self.final_payoff = final_payoff
        self.order = order

class BestResponseIterations(Generic[ActionX, ActionY]):

    def __init__(self, order: Literal["xy", "yx"]):
        if order not in ["xy", "yx"]:
            raise ValueError("Order must be 'xy' or 'yx'.")

        self.__xs: list[ActionX] = []
        self.__ys: list[ActionY] = []
        self.__final_payoffs: list[float] = []
        self.__intermediate_payoffs: list[float | None] = []
        self.__order = order
        self.__converged = None

    def append(
            self,
            x: ActionX, y: ActionY,
            intermediate_payoff: float | None, final_payoff: float,
            order: Literal["xy", "yx"],
        ) -> None:
        if len(self) == 0 and intermediate_payoff is not None:
            raise ValueError(
                "The initial iteration can't have an intermediate payoff."
            )

        if intermediate_payoff is not None and \
           not isinstance(intermediate_payoff, float) or \
           not isinstance(final_payoff, float):
            raise ValueError("Payoffs must be floats or integers.")

        self.__xs.append(x)
        self.__ys.append(y)
        self.__intermediate_payoffs.append(intermediate_payoff)
        self.__final_payoffs.append(final_payoff)
        if not order == self.order:
            raise ValueError("Order mismatch.")

    # Properties
    @property
    def x_type(self) -> type:
        """ type of the first player's actions. """
        if len(self) == 0:
            raise ValueError("No actions recorded yet.")
        return type(self.xs[0])

    @property
    def y_type(self) -> type:
        """ type of the second player's actions. """
        if len(self) == 0:
            raise ValueError("No actions recorded yet.")
        return type(self.ys[0])

    @property
    def xs(self) -> list[ActionX]:
        """ list of `N` actions of the first player. """
        return self.__xs

    @property
    def ys(self) -> list[ActionY]:
        """ list of `N` actions of the second player. """
        return self.__ys

    @property
    def payoffs(self) -> list[float]:
        """ list of `2*N - 1` payoffs. """
        intermediate = np.array(self.intermediate_payoffs)
        final = np.array(self.final_payoffs)
        intermediate[0] = 0
        return list(np.array([intermediate, final]).T.flatten()[1:])

    @property
    def final_payoffs(self) -> list[float]:
        """ list of `N` final payoffs. """
        return self.__final_payoffs

    @property
    def intermediate_payoffs(self) -> list[float | None]:
        """ list of `N` intermediate payoffs where the first one is `None`. """
        return self.__intermediate_payoffs

    @property
    def order(self) -> Literal["xy", "yx"]:
        """
        Order `Literal["xy", "yx"]` of the iterations. Either `xy` or `yx`.
        """
        return cast(Literal["xy", "yx"], self.__order)

    @property
    def N(self) -> int:
        """
        `int`: the number of iterations + 1. That is, the number of records in
        the list of iterations.
        """
        return len(self.xs)

    def __len__(self) -> int:
        """
        `int`: the number of iterations + 1. That is, the number of records in
        the list of iterations.

        Alias for `N`.
        """
        return self.N

    def __getitem__(self, idx: int) -> BestResponseIteration[ActionX, ActionY]:
        return BestResponseIteration(
            self.xs[idx], self.ys[idx],
            self.intermediate_payoffs[idx], self.final_payoffs[idx],
            self.order
        )

    @property
    def converged(self) -> bool | None:
        """ `bool`: whether the best response iterations converged or not. """
        return self.__converged

    @converged.setter
    def converged(self, converged: bool) -> None:
        if not isinstance(converged, bool):
            raise ValueError("The converged attribute must be a boolean.")
        self.__converged = converged

    def __iter__(self):
        for idx in range(len(self)):
            yield self[idx]

    # Representations
    def __str__(self) -> str:
        return f"BestResponseIterations(N={len(self)})"

    def __repr__(self) -> str:
        return str(self)

    # Export
    def export_to_folder(
            self,
            folder: str | Path,
            x_export_fct: Optional[Callable[[ActionX, str], None]] = None,
            y_export_fct: Optional[Callable[[ActionY, str], None]] = None,
        ) -> None:
        """
        Export the best response iterations to the specified folder.
        """
        folder = Path(folder)
        if not folder.parent.exists() or folder.exists():
            raise ValueError(
                f"The output folder `{folder}` must not exist, but the "
                f"parent folder must exist."
            )
        folder.mkdir(exist_ok=False)

        # Export actions
        n_digits = len(str(len(self)))
        for idx in range(len(self)):
            if x_export_fct is not None:
                x_export_fct(self.xs[idx], str(folder / f"x_{idx:0{n_digits}}"))
            if y_export_fct is not None:
                y_export_fct(self.ys[idx], str(folder / f"y_{idx:0{n_digits}}"))

        # Export payoffs
        np.savez(
            folder / "payoffs.npz",
            payoff=self.payoffs,
            order=self.order,
        )

    # Import
    @staticmethod
    def from_folder(
            folder: str | Path,
            x_import_fct: Optional[Callable[[str], ActionX]] = None,
            y_import_fct: Optional[Callable[[str], ActionY]] = None,
    ) -> BestResponseIterations:
        """
        Import the best response iterations from the specified folder.
        """
        folder = Path(folder)
        if not folder.exists():
            raise ValueError(f"The folder `{folder}` must exist.")

        # Import payoffs and order
        payoffs = np.load(folder / "payoffs.npz")["payoff"]
        order = str(np.load(folder / "payoffs.npz")["order"])
        if order not in ["xy", "yx"]:
            raise ValueError(f"The order must be 'xy' or 'yx'. Got `{order}`.")
        order = cast(Literal["xy", "yx"], order)

        N = (len(payoffs) + 1) //2

        # Import actions
        xs, ys = [], []

        x_files = sorted([f for f in folder.glob("x_*") if f.is_file()])
        y_files = sorted([f for f in folder.glob("y_*") if f.is_file()])

        if x_import_fct is not None:
            if not len(x_files) == N:
                raise ValueError(
                    f"If an import function `x_import_fct` is provided, "
                    f"the folder must contain exactly `{N}` files starting "
                    f"with `x_`. Got {len(x_files)} files instead."
                )

            for x_file in x_files:
                xs.append(x_import_fct(str(x_file)))

        if y_import_fct is not None:
            if not len(y_files) == N:
                raise ValueError(
                    f"If an import function `y_import_fct` is provided, "
                    f"the folder must contain exactly `{N}` files starting "
                    f"with `y_`. Got {len(y_files)} files instead."
                )

            for y_file in y_files:
                ys.append(y_import_fct(str(y_file)))

        # Transform payoffs to intermediate and final payoffs
        intermediate_payoffs = payoffs[1::2].tolist() # (N-1,)
        intermediate_payoffs = [None] + intermediate_payoffs # (N,)
        final_payoffs = payoffs[::2] # (N,)

        iterations = BestResponseIterations(order=order)

        for idx in range(N):
            iterations.append(
                x=xs[idx] if len(xs) > 0 else None,
                y=ys[idx] if len(ys) > 0 else None,
                intermediate_payoff=intermediate_payoffs[idx],
                final_payoff=final_payoffs[idx],
                order=order,
            )
        return iterations
