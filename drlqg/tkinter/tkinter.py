# Typing
from typing import Optional, TypeVar, cast

# Tkinter
import tkinter as tk
from tkinter import ttk, messagebox

# NumPy
import numpy as np

# Python
import traceback
import time

# DR-LQG
from drlqg.distributions import Distribution
from drlqg.controllers.controller import Controller
from drlqg.systems.system import System
from drlqg.simulation import Simulation

# Utils
from alutils import get_logger
logger = get_logger(__name__)

State = TypeVar("State")
ControlInput = TypeVar("ControlInput")
Observation = TypeVar("Observation")
Disturbance = TypeVar("Disturbance")

class ErrorHandlingRootTk(tk.Tk):
    """
    Handle all exceptions by showing an error message and closing the window.
    """
    def report_callback_exception(self, exc, val, tb):
        logger.error(val)
        messagebox.showerror(
            "Error",
            "An error occurred during the simulation.\n\n" +
            ''.join(traceback.format_exception(exc, val, tb))
        )
        self.destroy() # Close the window

def visualize_tk(
        systems: dict[
        str, dict[
                str, System[State, ControlInput, Observation, Disturbance] | \
                float | dict[str, Controller[ControlInput, Observation]] | \
                dict[str, State | Distribution]
            ]
        ],
        FPS: int = 60,
        title: Optional[str] = None,
        only_testing: bool = False
        ) -> None:
    """
    Visualize a system with various controllers and initial states using tkinter.

    Args:
        systems: `dict` dictionary of systems, controllers, and initial states.
        FPS: `int` number frames per second to display.

    Optional Args:
        title: `str` title of the window.
        only_testing: `bool` if True, the window will automatically close after
                        one second. Useful for testing.

    Systems Dictionary Example Structure:
        {
            "system_1": {
                "system": System1(),
                "timestep": 0.01,
                "controllers": {
                    "controller_A": ControllerA(),
                    "controller_B": ControllerB()
                    ...
                },
                "initial_states": {
                    "initial_state_i": StateI(),
                    "initial_state_j": DistributionJ()
                    ...
            },
            "system_2": {
                ...
            }
            ...
        }

    First Note:
        The methods `draw` and `print` of any `System` are solely used for the
        visualization.

    Second Note:
        The `system_timestep` can be significantly smaller than `1/FPS` to
        enable a preciser simulation while keeping a low frame rate. However,
        `1/FPS` should ideally be a multiple of `system_timestep`, such that
        between every frame, the system is updated for an integer number of
        times.
    """

    # Parameters
    WIDTH, HEIGHT = 800, 500
    simulating = False

    # Root window
    root = ErrorHandlingRootTk()
    root.title(title if title else f"Simulation")

    # Top Frame
    frame_top = tk.Frame(root)
    frame_top.pack(fill=tk.BOTH, expand=True)

    # Canvas
    canvas = tk.Canvas(frame_top, width=WIDTH, height=HEIGHT, bg="white")
    canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

    # Column area
    tree = ttk.Treeview(
        frame_top, columns=("Name", "Value"), show="headings", height=6
    )
    tree.heading("Name", text="Name")
    tree.heading("Value", text="Value")
    tree.column("Name", width=100, anchor="w")
    tree.column("Value", width=200, anchor="e")
    tree.pack(side=tk.RIGHT, fill=tk.Y, padx=0, pady=0)

    # UI frame
    frame_bottom = tk.Frame(root)
    frame_bottom.pack()

    # System dropdown
    system_frame = tk.Frame(frame_bottom)
    system_frame.pack(side=tk.LEFT, padx=30, pady=2)
    tk.Label(system_frame, text="System", font=("Arial", 9)).pack()
    system_names = list(systems.keys())
    selected_system = tk.StringVar(value=system_names[0])
    system_dropdown = ttk.Combobox(
        system_frame, textvariable=selected_system,
        values=system_names, state="readonly", width=40
    )
    system_dropdown.pack()

    # Controller dropdown
    controller_frame = tk.Frame(frame_bottom)
    controller_frame.pack(side=tk.LEFT, padx=30, pady=2)
    tk.Label(controller_frame, text="Controller", font=("Arial", 9)).pack()
    selected_controller = tk.StringVar(value=None)
    controller_dropdown = ttk.Combobox(
        controller_frame, textvariable=selected_controller,
        values=[], state="readonly"
    )
    controller_dropdown.pack()

    # Initial state dropdown
    state_frame = tk.Frame(frame_bottom)
    state_frame.pack(side=tk.LEFT, padx=30, pady=2)
    tk.Label(state_frame, text="Initial State", font=("Arial", 9)).pack()
    selected_initial_state = tk.StringVar(value=None)
    initial_state_dropdown = ttk.Combobox(
        state_frame, textvariable=selected_initial_state,
        values=[], state="readonly"
    )
    initial_state_dropdown.pack()

    # Start button
    start_button = tk.Button(
        frame_bottom, text="Start", font=("Arial", 12, "bold"),
    )
    start_button.config(width=8, height=1)
    start_button.pack(side=tk.LEFT, padx=10)

    # Configure button
    reset_button = tk.Button(
        frame_bottom, text="Reset", font=("Arial", 12, "bold"),
    )
    reset_button.config(width=8, height=1)
    reset_button.pack(side=tk.RIGHT, padx=10)

    # Nonlocal variables
    simulation, n_simulation_steps, system_timestep = None, None, None
    controllers: dict[str, Controller[ControlInput, Observation]] = {}
    initial_states: dict[str, State | Distribution] = {}
    simulation_start_time: float = 0
    simulation_start_timestep: int = 0

    def pick_system(event=None) -> None:
        # Get controllers and initial states for the selected system
        nonlocal controllers, initial_states
        controllers = systems.get(selected_system.get(), {}).get("controllers", {})
        initial_states = cast(
            dict[str, State | Distribution],
            systems.get(selected_system.get(), {}).get("initial_states", {})
        )

        # Assertions
        if len(controllers) == 0:
            raise ValueError(f"No controllers found for the selected system `{selected_system.get()}`.")
        if len(initial_states) == 0:
            raise ValueError(f"No initial states found for the selected system `{selected_system.get()}`.")
        if not "system" in systems[selected_system.get()]:
            raise ValueError(f"No `system` found for the selected system `{selected_system.get()}`.")
        if not "timestep" in systems[selected_system.get()]:
            raise ValueError(f"No `timestep` found for the selected system `{selected_system.get()}`.")

        # Update dropdowns
        controller_dropdown["values"] = list(controllers.keys())
        controller_dropdown.current(0)

        initial_state_dropdown["values"] = list(initial_states.keys())
        initial_state_dropdown.current(0)

        # Configure and verify system time settings
        nonlocal system_timestep, n_simulation_steps
        system_timestep = systems[selected_system.get()]["timestep"]
        n_simulation_steps = int(np.round(1 / system_timestep / FPS))

        # Verify that `1/FPS` is a multiple of `system_timestep`
        if np.abs(n_simulation_steps - 1 / system_timestep / FPS) > 1e-6 or \
           n_simulation_steps < 1:
           raise ValueError(
               "`1/FPS` should be a multiple of `system_timestep` to ensure " +
               "that the system gets updated an integer number of times " +
               "between every two frames."
            )
        _system: System = systems[selected_system.get()]["system"]
        if hasattr(_system, "dt"):
            if not _system.dt == system_timestep:
                logger.warning("System timestep is different from `system.dt`.")

        reset_and_configure()

    def reset_and_configure(event=None):
        # Stop simulation
        nonlocal simulating
        simulating = False
        start_button.config(text="Start", state="normal")

        nonlocal simulation, n_simulation_steps

        # Pick system
        system: System = systems[selected_system.get()]["system"]

        # Pick controller
        controller: Controller = controllers[selected_controller.get()]

        # Create simulation with initial state
        initial_state = initial_states[selected_initial_state.get()]
        simulation = Simulation(system, controller, initial_state)

        # Refresh
        refresh(None)

        # No `draw` function implemented
        if not hasattr(system, "draw"):
            text = f"No `draw` function implemented for system of type " + \
                   f"`{simulation.system.__class__.__name__}`."
            canvas.create_text(WIDTH//2, HEIGHT//2, text=text,
                               font=('Helvetica', 12, 'italic'), fill='gray')

    # Toggle simulation
    def toggle_simulation():
        nonlocal simulating
        nonlocal simulation_start_time, simulation_start_timestep
        simulating = not simulating
        start_button.config(text="Stop" if simulating else "Resume")
        if simulating:
            simulation_start_time = time.time()
            simulation_start_timestep = simulation.timestep

    # Update info display
    def update_info_display(text: str):
        data = [("", "") if t == "" else t.split(":") for t in text.split("\n")]
        update_info_table(data)  # Update info table

    # Update info table
    def update_info_table(data):
        # Clear table
        for item in tree.get_children():
            tree.delete(item)

        # Insert data into the table
        for label, value in data:
            tree.insert("", "end", values=(label, value))

    # Refresh function
    def refresh(control_input: Optional[ControlInput], only_text: bool = False):

        nonlocal simulation, canvas
        system = simulation.system

        # Draw
        if not only_text and hasattr(system, "draw"):
            system.draw(control_input, canvas)

        # Update state display
        if hasattr(system, "print"):
            text = system.print(control_input)
        else:
            text = f"state: {system.state}\n" + \
                   f"control_input: {control_input}"
        try:
            text = f"timestep: {system.timestep}\n" + \
                f"time horizon: {simulation.simulation_time_horizon}\n" + \
                f"horizon reached: {simulation.time_horizon_reached}\n" + \
                f"time: {system.timestep * system_timestep:.2f} [s]\n" + \
                f"\n" + \
                text + "\n" + \
                f"\n" + \
                f"cost: {system.accumulated_cost:.2f}\n" + \
                f"\n" + \
                f"system: {simulation.system.__class__.__name__}\n" + \
                f"controller: {simulation.controller.__class__.__name__}\n" + \
                f"\n" + \
                f"FPS: {FPS} [frames/s]\n" + \
                f"steps/frame: {n_simulation_steps} [steps/frame]\n" + \
                f"simulation freq: {1/system_timestep:.4g} [Hz]\n" + \
                f"simulation dt: {system_timestep:.4g} [s]\n"
        except Exception as e:
            logger.error(f"Error while updating state display: {e}")
        update_info_display(text)

    # Simulation time horizon reached
    def simulation_time_horizon_reached():
        nonlocal simulating
        simulating = False
        start_button.config(state="disabled")

        # Update info display
        refresh(None, only_text=True)

    # Simulation Loop
    def update():

        nonlocal simulating
        nonlocal simulation_start_time, simulation_start_timestep

        # Save the current time
        last_update_time = time.time()

        # Simulate (a few) timesteps between every frame
        control_input = None
        if simulating:
            for _ in range(n_simulation_steps):
                if not simulation.time_horizon_reached:
                    control_input = simulation.step()
                else:
                    simulation_time_horizon_reached()
                    break

        # Refresh
        if simulating:
            refresh(control_input)

        # Schedule next frame
        if simulating:
            current_frame_time = simulation_start_time + \
                (simulation.timestep - simulation_start_timestep) * system_timestep
            next_frame_time = current_frame_time + 1 / FPS
            delay = next_frame_time - time.time() # in seconds

            # Warning if delay is too high (i.e., > 1 seconds)
            if delay < -1:
               logger.warning(
                    f"Accumulated simulation and visualization delay is too " +
                    f"high ({abs(delay):.2f}s). " +
                    "This may lead to performance issues. Consider reducing " +
                    "FPS or increasing the system timestep." +
                    f"Alternatively, the code could be adapted to skip " +
                    "frames to keep up with the simulation."
               )

            # Ensure delay is non-negative
            delay = max(0, delay)
        else:
            delay = 1 / FPS

        # Plan update after the delay
        root.after(int(1000 * delay), update)

    # Bind callbacks
    start_button.config(command=toggle_simulation)
    reset_button.config(command=reset_and_configure)

    system_dropdown.bind("<<ComboboxSelected>>", pick_system)
    controller_dropdown.bind("<<ComboboxSelected>>", reset_and_configure)
    initial_state_dropdown.bind("<<ComboboxSelected>>", reset_and_configure)

    # Pick system and configure once
    pick_system()

    # Automatically close window for testing
    if only_testing:
        root.after(1000, root.destroy)

    # Start simulation loop
    update()
    root.mainloop()
