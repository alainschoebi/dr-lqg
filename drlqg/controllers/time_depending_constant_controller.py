# Typing
from typing import Callable, TypeVar

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg import Timestep
from drlqg.controllers.controller import Controller

ControlInput = TypeVar("ControlInput")
Observation = TypeVar("Observation")

class OpenLoopController(Controller[ControlInput, Observation]):

    def __init__(
            self,
            control_inputs: Callable[[Timestep], ControlInput] | \
                            list[ControlInput] | NDArray
        ):
        super().__init__()
        self.constant_control_inputs: Callable[[Timestep], ControlInput]
        if isinstance(control_inputs, (list, np.ndarray)):
            self.constant_control_inputs = lambda t: control_inputs[t]
        elif callable(control_inputs):
            self.constant_control_inputs = control_inputs
        else:
            raise Exception("Control inputs must be a list or a function.")


    def _control_input(self, observation: Observation) -> ControlInput:
        t = self.timestep
        return self.constant_control_inputs(t)
