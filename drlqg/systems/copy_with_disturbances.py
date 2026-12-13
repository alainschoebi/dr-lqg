# Typing
from typing import overload

# DR-LQG
from drlqg.disturbances.disturbances_xvw import (
    Disturbance, NormalDisturbance, ZeroMeanNormalDisturbance,
    StationaryDisturbance, StationaryNormalDisturbance,
    StationaryZeroMeanNormalDisturbance,
)
from drlqg.systems.linear import LinearSystem
from drlqg.systems.linear_gaussian import LinearGaussianSystem
from drlqg.systems.linear_zero_mean_gaussian import \
    LinearZeroMeanGaussianSystem
from drlqg.systems.lti import LTISystem
from drlqg.systems.lti_gaussian import LTIGaussianSystem
from drlqg.systems.lti_zero_mean_gaussian import LTIZeroMeanGaussianSystem

# Utils
from alutils import RuntimeUnreachableError

@overload
def LinearSystemCopyWithDisturbances(
        system: LTIZeroMeanGaussianSystem,
        v_t: StationaryZeroMeanNormalDisturbance,
        w_t: StationaryZeroMeanNormalDisturbance,
    ) -> LTIZeroMeanGaussianSystem: ...

@overload
def LinearSystemCopyWithDisturbances(
        system: LTIGaussianSystem,
        v_t: StationaryNormalDisturbance,
        w_t: StationaryNormalDisturbance,
    ) -> LTIGaussianSystem: ...

@overload
def LinearSystemCopyWithDisturbances(
        system: LinearZeroMeanGaussianSystem,
        v_t: ZeroMeanNormalDisturbance,
        w_t: ZeroMeanNormalDisturbance,
    ) -> LinearZeroMeanGaussianSystem: ...

@overload
def LinearSystemCopyWithDisturbances(
        system: LTISystem,
        v_t: StationaryDisturbance,
        w_t: StationaryDisturbance,
    ) -> LTISystem: ...

@overload
def LinearSystemCopyWithDisturbances(
        system: LinearGaussianSystem,
        v_t: NormalDisturbance,
        w_t: NormalDisturbance,
    ) -> LinearGaussianSystem: ...

@overload
def LinearSystemCopyWithDisturbances(
        system: LinearSystem,
        v_t: Disturbance,
        w_t: Disturbance,
    ) -> LinearSystem: ...

def LinearSystemCopyWithDisturbances(
        system: LinearSystem,
        v_t: Disturbance,
        w_t: Disturbance,
    ) -> LinearSystem:
    """
    Copy a linear system with new disturbances. The method automatically
    determines the most precise output system type based on the input system and
    disturbances types.

    Args:
        system: `LinearSystem` to copy.
        v_t: `Disturbance` for the process noise.
        w_t: `Disturbance` for the measurement noise.

    Returns:
        `LinearSystem`: A new system with the same properties as the input
        system, but with the specified disturbances.
    """
    # Verify time horizons
    if not system.time_horizon == v_t.time_horizon or \
       not system.time_horizon == w_t.time_horizon:
        raise ValueError(
            "Time horizons of the system and disturbances do not match."
        )

    if isinstance(system, LTIZeroMeanGaussianSystem) and \
       isinstance(v_t, StationaryZeroMeanNormalDisturbance) and \
       isinstance(w_t, StationaryZeroMeanNormalDisturbance):
        return LTIZeroMeanGaussianSystem.copy_with_disturbances(
            system,
            v_t=v_t,
            w_t=w_t,
        )

    if isinstance(system, LTIGaussianSystem) and \
       isinstance(v_t, StationaryNormalDisturbance) and \
       isinstance(w_t, StationaryNormalDisturbance):
        return LTIGaussianSystem.copy_with_disturbances(
            system,
            v_t=v_t,
            w_t=w_t,
        )

    if isinstance(system, LTISystem) and \
       isinstance(v_t, StationaryDisturbance) and \
       isinstance(w_t, StationaryDisturbance):
        return LTISystem.copy_with_disturbances(
            system,
            v_t=v_t,
            w_t=w_t,
        )

    if isinstance(system, LinearZeroMeanGaussianSystem) and \
       isinstance(v_t, ZeroMeanNormalDisturbance) and \
       isinstance(w_t, ZeroMeanNormalDisturbance):
        return LinearZeroMeanGaussianSystem.copy_with_disturbances(
            system,
            v_t=v_t,
            w_t=w_t,
        )

    if isinstance(system, LinearGaussianSystem) and \
       isinstance(v_t, NormalDisturbance) and \
       isinstance(w_t, NormalDisturbance):
        return LinearGaussianSystem.copy_with_disturbances(
            system,
            v_t=v_t,
            w_t=w_t,
        )

    if isinstance(system, LinearSystem) and \
       isinstance(v_t, Disturbance) and \
       isinstance(w_t, Disturbance):
        return LinearSystem.copy_with_disturbances(
            system,
            v_t=v_t,
            w_t=w_t,
        )

    raise RuntimeUnreachableError()
