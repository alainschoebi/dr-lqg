# Typing
from typing import Any, Optional, Sequence, TYPE_CHECKING

# NumPy
import numpy as np
from numpy.typing import NDArray

# Plotly
import plotly.graph_objects as go

# DR-LQG

# Utils
from alutils.plotly import array_to_latex

if TYPE_CHECKING:
    from drlqg.game import DRGame  # Only for type checkers, no runtime import
    from drlqg.systems import LTISystem

# Improve encapsulation of visualization function (TODO)
def game_description_plotly_table(
        game: "DRGame",
        *,
        additional_mid_variables: list[str] = [],
        additional_mid_values: list[Any] = [],
        additional_end_variables: list[str] = [],
        additional_end_values: list[Any] = [],
        maximum_matrix_dim: int = 3,
        t_indices: Optional[Sequence[int]] = None,
    ) -> go.Table:
    """
    Inputs
    - system: `LinearSystem` the system to visualize.

    Optional Inputs
    - additional_mid_variables: `list[str]` additional variables to show in
                                the middle of the table.
    - additional_mid_values:    `list[str]` additional values to show in
                                the middle of the table.
    - additional_end_variables: `list[str]` additional variables to show at
                                the end of the table.
    - additional_end_values:    `list[str]` additional values to show at
                                the end of the table.
    - maximum_matrix_dim:       `int` the maximum dimension allowed for
                                showing matrices in the table. Default is
                                `3`, which means that matrices larger than
                                `3x3` will be shown as a string with their
                                dimensions.
    """
    if not len(additional_mid_variables) == len(additional_mid_values) or \
       not len(additional_end_variables) == len(additional_end_values):
        raise ValueError(
            "The additional variables and values must have the same length."
        )

    # Format provided values
    def format(value: Any) -> str:
        if isinstance(value, np.ndarray):
            return array_to_latex(value, max_dimension=maximum_matrix_dim)
        elif isinstance(value, (int, float, np.number)):
            return f"${value}$"
        elif isinstance(value, str):
            if value.startswith("$") and value.endswith("$"):
                return value
            else:
                return r"$\text{" + value + r"}$"
        else:
            try:
                return f"{value}"
            except Exception as e:
                raise ValueError(
                    f"Cannot format value `{value}` of type `{type(value)}`. " +
                    f"Error: {e}"
                )

    additional_mid_values_formatted = [
        format(value) for value in additional_mid_values
    ]
    additional_end_values_formatted = [
        format(value) for value in additional_end_values
    ]

    # System description
    system = game.system
    n, m, p, T = system.dim
    variables = [
        r"$\text{System type}$",
        r"$\text{State dimension } n$",
        r"$\text{Control input dimension } m$",
        r"$\text{Observation dimension } p$",
        r"$\text{Time horizon } T$",
    ] + additional_mid_variables

    if t_indices is None:
        t_indices = list(range(T))
    ellipsis = r"$\vdots$"

    if hasattr(game, "r_v_bound"):
        variables += [
            r"$\text{Reference initial state disturbance } \hat x$",
            r"$\text{Reference process disturbance } \hat v$",
            r"$\text{Reference measurement disturbance } \hat w$",
            r"$\text{Wasserstein radius } r_x$",
            r"$\text{Wasserstein radius } r_v$",
            r"$\text{Wasserstein radius } r_w$",
        ]
    else:
        variables.append(
            r"$\text{Reference initial state disturbance } \hat x$",
        )
        for t in t_indices:
            if t is None:
                variables.append(ellipsis)
                continue
            variables.append(
                r"$\text{Reference process disturbance }\hat v_{" +
                f"{t}" + r"}$"
            )

        for t in t_indices:
            if t is None:
                variables.append(ellipsis)
                continue
            variables.append(
                r"$\text{Reference measurement disturbance }\hat w_{" +
                f"{t}" + r"}$"
            )

        variables.append(
            r"$\text{Wasserstein radius } r_x$",
        )
        for t in t_indices:
            if t is None:
                variables.append(ellipsis)
                continue
            variables.append(
                r"$\text{Wasserstein radius } r_{v_{" + f"{t}" + r"}}$"
            )

        for t in t_indices:
            if t is None:
                variables.append(ellipsis)
                continue
            variables.append(
                r"$\text{Wasserstein radius } r_{w_{" + f"{t}" + r"}}$"
            )

    values = [
        format(system.__class__.__name__),
        format(n),
        format(m),
        format(p),
        format(T),
    ] + additional_mid_values_formatted

    if hasattr(game, "r_v_bound"):
        values += [
            game.xvw_reference.x.latex(decimals=1, max_dim=maximum_matrix_dim),
            game.xvw_reference.v.latex(decimals=1, max_dim=maximum_matrix_dim),
            game.xvw_reference.w.latex(decimals=1, max_dim=maximum_matrix_dim),
            format(game.r_x_bound),
            format(game.r_v_bound),
            format(game.r_w_bound),
        ]
    else:
        values.append(
            game.xvw_reference.x.latex(decimals=1, max_dim=maximum_matrix_dim)
        )
        for t in t_indices:
            if t is None:
                values.append(ellipsis)
                continue
            values.append(
                game.xvw_reference.v_t(t).latex(decimals=1,
                                                max_dim=maximum_matrix_dim)
            )

        for t in t_indices:
            if t is None:
                values.append(ellipsis)
                continue
            values.append(
                game.xvw_reference.w_t(t).latex(decimals=1,
                                                max_dim=maximum_matrix_dim)
            )

        values.append(format(game.r_x_bound))

        for t in t_indices:
            if t is None:
                values.append(ellipsis)
                continue
            values.append(
                format(game.r_v_t_bound(t))
            )

        for t in t_indices:
            if t is None:
                values.append(ellipsis)
                continue
            values.append(
                format(game.r_w_t_bound(t))
            )

    def add_array_to_table(array: NDArray, name: str) -> None:
        variables.append(name)
        values.append(format(array))

    if hasattr(system, "A"):
        # i.e., isinstance(system, LTISystem) or
        add_array_to_table(system.A, r"$A$")
        add_array_to_table(system.B, r"$B$")
        add_array_to_table(system.C, r"$C$")
        add_array_to_table(system.Q, r"$Q$")
        add_array_to_table(system.P, r"$P$")
        add_array_to_table(system.R, r"$R$")

    # Append end variables and values
    variables.extend(additional_end_variables)
    values.extend(additional_end_values_formatted)

    system_description = go.Table(
        header=dict(
            values=[r"$\text{Variable}$", r"$\text{Value}$"],
            fill_color="lightgray", line_color="gray"
        ),
        cells=dict(
            values=[variables, values],
            align=["left", "right"],
            font=dict(size=12),
            fill_color="white",
            line_color="gray"
        ),
        columnwidth=[8, 7],
    )
    return system_description
