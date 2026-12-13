<div align="center">

<a href="https://arxiv.org/abs/2410.22826">
  <img src="media/title.png" alt="Distributionally Robust Linear Quadratic Gaussian Regulator with Stationary Distributions" width="100%">
</a>

[![arXiv](https://img.shields.io/badge/arXiv-2410.22826-b31b1b)](https://arxiv.org/abs/2410.22826)
[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/downloads/release/python-3100/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/alainschoebi/dr-lqg?style=social&v=2)](https://github.com/alainschoebi/dr-lqg)

**Alain Schöbi · Nicolas Lanzetti · Florian Dörfler · Raffaello D'Andrea · Antonio Terpin**

[Paper](https://arxiv.org/abs/2410.22826) · [Quick start](#quick-start) · [Pendulum demo](#pendulum-example) · [Robust control](#distributionally-robust-control) · [Experiments](#experiments) · [Citation](#citation)

</div>

**DR-LQG** is a Python research toolbox for control under uncertainty in the noise distributions. It combines reusable system, controller, and simulation interfaces with algorithms for distributionally robust linear quadratic Gaussian regulation and experiments accompanying the [paper](https://arxiv.org/abs/2410.22826).

<p align="center">
  <img src="media/cover.gif" alt="A control engineer chooses a feedback policy while a fictitious adversary, depicted as the Devil, chooses process and measurement noise distributions." width="800">
</p>

*Robust control as a zero-sum game: the controller minimizes the expected control cost, while a fictitious adversary, depicted as the Devil, selects noise distributions within prescribed ambiguity sets.*

If you find this work useful, give the repository a star (⭐). It's the best way to support the project and help others discover it! We encourage you to reach out, open issues with questions or feedback, and submit pull requests with edits, fixes, or new ideas.

## Overview

Classical LQG control designs a feedback policy for specified Gaussian noise distributions. Here, those distributions are uncertain: process and measurement noise laws can vary within Wasserstein balls around reference Gaussian distributions. The main setting uses independent, zero-mean disturbances whose distributions remain fixed over time.

The paper studies how this stationarity assumption affects robust control design, establishes the optimality of linear output-feedback policies under its assumptions, and connects iterated best response with Frank–Wolfe optimization. It also examines what can fail when noise means are allowed to vary and evaluates robust control on an inverted pendulum. See the [paper](https://arxiv.org/abs/2410.22826) for the precise assumptions and theoretical results.

The repository provides:

- **A general control toolbox:** discrete-time systems, LQR and LQG controllers, probability distributions, and simulation tools.
- **Distributionally robust games:** stationary and nonstationary ambiguity models, policy and disturbance best responses, and numerical equilibrium checks.
- **Optimization algorithms:** iterated best response, Frank–Wolfe methods, and scalar grid-search examples.
- **Experiments and visualization:** interactive pendulum demonstrations, Monte Carlo evaluation, Plotly reports, and NumPy data export.

## Installation

Clone with the utility submodule, then create the Python 3.10 environment:

```sh
git clone --recurse-submodules https://github.com/alainschoebi/dr-lqg.git
cd dr-lqg
conda env create -f environment.yml
conda activate dr_lqg
```

This installs both `drlqg` and `alain-utils` in editable mode and includes Tcl/Tk for the interactive demos, which require a graphical display.

## Quick start

Create a scalar system, design an LQG controller, and simulate:

```python
from drlqg.controllers import LQGZeroMeanController
from drlqg.distributions import Normal
from drlqg.simulation import Simulation
from drlqg.systems import LTIZeroMeanGaussianSystem

system = LTIZeroMeanGaussianSystem(
    A=2, B=1, C=1, Q=1, P=1, R=1,
    v_cov=2, w_cov=1, time_horizon=10,
)
initial_state = Normal(cov=1)
controller = LQGZeroMeanController(system, initial_state)
simulation = Simulation(system, controller, initial_state)

episode = simulation.run_episode()
print("Total cost:", episode.total_cost)
print("States:", episode.states)

episodes = simulation.run_n_episodes(100)
print("Average total cost:", episodes.average_total_cost)
```

`Episode` and `Episodes` record trajectories and costs and support `.npz` export/import. For infinite-horizon models, give `Simulation` a finite `time_horizon`.

## Pendulum example

Start with the interactive inverted pendulum: select a system, controller, and initial state, then watch the simulation and live state values. Run from the repository root with `dr_lqg` activated:

```sh
python -m drlqg.examples.pendulum
```

![Interactive pendulum simulator showing the controlled pendulum, live state values, and controller selection.](media/pendulum.gif)

To generate plots or evaluate a robust controller:

```sh
# Monte Carlo trajectory plots
python -m drlqg.examples.pendulum.plot

# Robust controller design and pendulum evaluation
python -m drlqg.examples.pendulum.robust
```

Pendulum parameters live in [config/pendulum/](config/pendulum/).

## General control toolbox

### Systems

| Class | Capabilities |
| --- | --- |
| `System` | Base interface for discrete-time dynamics, observations, stage and terminal costs, and simulation state. |
| `LinearSystem` | Time-varying linear dynamics with user-supplied disturbance distributions. |
| `LinearGaussianSystem`, `LinearZeroMeanGaussianSystem` | Gaussian noise models with general or zero means. |
| `LTISystem`, `LTIGaussianSystem`, `LTIZeroMeanGaussianSystem` | Time-invariant variants with constant system matrices. |

Supported linear system classes provide `.random()` constructors for numerical experiments. System models support finite and infinite horizons.

### Controllers

| Class | Capabilities |
| --- | --- |
| `Controller` | Base interface for feedback policies and controller state. |
| `LQRController` | Linear quadratic state-feedback control. |
| `LQGController`, `LQGZeroMeanController` | Output-feedback control with state estimation for Gaussian systems. |
| `AffineController`, `HistoryAffineController` | Affine policies, including policies depending on observation history and batch representations. |
| `ConstantController`, `OpenLoopController`, `PController` | Baseline controllers for custom simulations. |
| `ClippedController`, `TransformedController` | Wrappers for clipping or transforming controller behavior. |

### Distributions and simulation

| Class | Capabilities |
| --- | --- |
| `Distribution` | Common sampling and moment interface for initial-state and disturbance distributions, including `Normal`, `Dirac`, `Uniform`, `Logistic`, and `Laplace`; Wasserstein-distance calculations for supported distribution pairs. |
| `Simulation` | Step-by-step execution, single episodes, and repeated simulation runs. |
| `Episode`, `Episodes` | Recorded trajectories and costs, batch cost statistics, and `.npz` import/export. |

For custom models, start from the [system](drlqg/systems/system.py) and [controller](drlqg/controllers/controller.py) interfaces or the [inverted-pendulum implementation](drlqg/examples/pendulum/inverted_pendulum.py).

## Distributionally robust control

The [game module](drlqg/game/) designs feedback policies against worst-case noise distributions within Wasserstein ambiguity sets. It supports stationary and nonstationary models, with iterated best-response and Frank–Wolfe algorithms for computing policies and adversarial disturbances. See [game_library.py](drlqg/experiments/game_library.py) for ready-to-run setups.

## Experiments

Run each module with `python -m <module>`:

| Study | Module |
| --- | --- |
| Zero-mean Gaussian best-response iterations | `drlqg.experiments.ibr.linear_zero_mean_gaussian` |
| Scalar affine Gaussian games with grid search | `drlqg.experiments.ibr.affine_gaussian_1d` |
| Frank–Wolfe and step-size comparisons | `drlqg.experiments.frank_wolfe` |
| Stationary versus nonstationary ambiguity | `drlqg.experiments.stationary_vs_nonstationary` |

Results default to `out/`, with paths configured in [config/config.json](config/config.json). Reports use Plotly HTML; data export uses `.npz` where supported.

### Reproducing the paper

See the [Figure 3 data guide](drlqg/experiments/FIGURE_3.md) for generating the randomized pendulum scenarios and simulation data.

## Citation

If you use this work in your research, please cite the [paper](https://arxiv.org/abs/2410.22826):

```bibtex
@article{schoebi2026distributionally,
  title   = {Distributionally Robust Linear Quadratic Gaussian Regulator
             with Stationary Distributions},
  author  = {Sch{\"o}bi, Alain and Lanzetti, Nicolas and D{\"o}rfler, Florian
             and D'Andrea, Raffaello and Terpin, Antonio},
  journal = {IEEE Control Systems Letters},
  year    = {2026},
  doi     = {10.1109/LCSYS.2026.3710803}
}
```

## License

This project is licensed under the [MIT License](LICENSE).
