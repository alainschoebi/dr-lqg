# Typing
from typing import TypeVar

# NumPy
import numpy as np
from numpy.typing import NDArray

# DR-LQG
from drlqg.controllers.controller import Controller
from drlqg.controllers.transformed import TransformedController

ControlInput = TypeVar("ControlInput", bound=NDArray | float)
Observation = TypeVar("Observation")

class ClippedController(TransformedController[ControlInput, Observation]):
    """
    A controller clipping the control inputs to a specified interval [-a, +a].
    """
    def __init__(
            self,
            controller: Controller[ControlInput, Observation],
            clip_value: float = 1.0,
        ):
        pre_transform = lambda x: x
        post_transform = lambda u: np.clip(u, -clip_value, clip_value)
        super().__init__(controller, pre_transform, post_transform)
