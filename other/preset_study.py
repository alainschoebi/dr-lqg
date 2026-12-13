# NumPy
import numpy as np

# Python
from pathlib import Path

# DR-LQG
from drlqg.distributions import Normal
from drlqg.utils import OUT_FOLDER

# DR-LQG Pendulum
from drlqg.examples.pendulum.config import CONFIG_PENDULUM
from drlqg.examples.pendulum.inverted_pendulum import InvertedPendulum
from drlqg.examples.pendulum.robust.scenario import \
    run_pendulum_scenario

# Utils
from alutils import get_logger
logger = get_logger(__name__, log_file=OUT_FOLDER.parent / "log" / "loop.log")

# Logging
import logging
logging.basicConfig(level=logging.INFO)

# Edit folder
EDIT_FOLDER = CONFIG_PENDULUM / "edits"

T_s = np.arange(100, 500)
physical_pendulum_file_s = np.array([
    EDIT_FOLDER / "physical_1.yaml",
    EDIT_FOLDER / "physical_2.yaml",
    EDIT_FOLDER / "physical_3.yaml",
    EDIT_FOLDER / "physical_4.yaml",
], dtype=Path)
initial_state_file_s = np.array([
    EDIT_FOLDER / "initial_state_1.yaml",
    EDIT_FOLDER / "initial_state_2.yaml",
    EDIT_FOLDER / "initial_state_3.yaml",
    EDIT_FOLDER / "initial_state_4.yaml",
], dtype=Path)
reference_v_file_s = np.array([
    EDIT_FOLDER / "reference_v_1.yaml",
    EDIT_FOLDER / "reference_v_2.yaml",
    EDIT_FOLDER / "reference_v_3.yaml",
    EDIT_FOLDER / "reference_v_4.yaml",
], dtype=Path)
reference_w_file_s = np.array([
    EDIT_FOLDER / "reference_w_1.yaml",
    EDIT_FOLDER / "reference_w_2.yaml",
    EDIT_FOLDER / "reference_w_3.yaml",
    EDIT_FOLDER / "reference_w_4.yaml",
], dtype=Path)
r_v_bound_s = np.array([
    0.02,
    0.062,
    0.08,
    0.1
])
r_w_bound_s = np.array([
    0.07,
    0.11,
    0.15,
    0.19
])

i = 0
while True:

    # Pick random parameters
    T = int(np.random.choice(T_s))
    physical_pendulum_file = np.random.choice(physical_pendulum_file_s)
    initial_state_file = np.random.choice(initial_state_file_s)
    reference_v_file = np.random.choice(reference_v_file_s)
    reference_w_file = np.random.choice(reference_w_file_s)
    r_v_bound = np.random.choice(r_v_bound_s)
    r_w_bound = np.random.choice(r_w_bound_s)

    physical_pendulum = InvertedPendulum.from_yaml(
        physical_pendulum_file
    )
    initial_state = Normal.from_yaml(initial_state_file)
    reference_v = Normal.from_yaml(reference_v_file)
    reference_w = Normal.from_yaml(reference_w_file)

    description = ", ".join([
        f"edit {i}",
        f"{physical_pendulum_file.name}",
        f"{initial_state_file.name}",
        f"T={T}",
        f"{reference_v_file.name}",
        f"{reference_w_file.name}",
        f"r_v={r_v_bound}",
        f"r_w={r_w_bound}",
    ])

    logger.info(f"Running robust pendulum edit experiment: {description}")
    run_pendulum_scenario(
        physical_pendulum=physical_pendulum,
        initial_state=initial_state,
        T=T,
        reference_v=reference_v,
        reference_w=reference_w,
        r_v_bound=r_v_bound,
        r_w_bound=r_w_bound,
        file_postfix="_" + description.replace(" ", "_").replace(",", "_").replace("=", "_").replace(".", "_"),
        description=description,
        output_folder=OUT_FOLDER / "robust_pendulum_edits",
        n_episodes=300,
        n_frank_wolfe_iterations=25,
        force_recompute_robust_policy=True,
    )

    # Increment index
    i += 1
