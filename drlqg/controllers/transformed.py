# Typing
from typing import TypeVar, Callable

# DR-LQG
from drlqg.controllers.controller import Controller

ControlInput = TypeVar("ControlInput")
Observation = TypeVar("Observation")

class TransformedController(Controller[ControlInput, Observation]):
    """
    A controller that applies a transformation to the observation before
    computing the control input, and a transformation to the control input
    after it is computed.
    """
    def __init__(
            self, controller: Controller[ControlInput, Observation],
            pre_transform:
                Callable[[Observation], Observation] = lambda x: x,
            post_transform:
                Callable[[ControlInput], ControlInput] = lambda x: x,
        ):
        super().__init__(time_horizon=controller.time_horizon)

        self.controller = controller
        self.post_transform = post_transform
        self.pre_transform = pre_transform

    def _control_input(
            self, observation: Observation
    ) -> ControlInput:
        """
        Apply the pre-transform to the observation, then call the wrapped
        controller's control input method, and finally apply the post-transform
        to the result.
        """
        # Apply pre-transform to observation
        transformed_observation = self.pre_transform(observation)

        # Call the wrapped controller's control input method
        control_input = self.controller(transformed_observation)

        # Apply post-transform to control input
        return self.post_transform(control_input)

    def reset(self) -> None:
        super().reset()
        self.controller.reset()
