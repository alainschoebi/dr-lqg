# Typing
from typing import TypeVar

# DR-LQG
from drlqg.controllers.controller import Controller

ControlInput = TypeVar("ControlInput")
Observation = TypeVar("Observation")

class ConstantController(Controller[ControlInput, Observation]):
    """
    Controller outputing a constant control value.
    """

    def __init__(self, control_input: ControlInput):
        super().__init__()
        self.constant_control_input = control_input
        pass

    def _control_input(self, observation: Observation) -> ControlInput:
        return self.constant_control_input
