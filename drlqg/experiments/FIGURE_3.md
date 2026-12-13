# Obtaining the data for Figure 3

Figure 3 of the [paper](https://arxiv.org/abs/2410.22826) compares ideal, nominal, and robust controllers across **more than 6,000 randomized scenarios**, with **500 episodes per controller**, each lasting up to **15 seconds at 30 Hz**.

## Workflow

| File | Role |
| --- | --- |
| [study.py](../examples/pendulum/robust/study.py) | Samples noise covariances and ambiguity radii, then runs each scenario. |
| [scenario.py](../examples/pendulum/robust/scenario.py) | `run_pendulum_scenario()` designs the three controllers for one scenario and saves its results. |
| [scenario_plot.py](../examples/pendulum/robust/scenario_plot.py) | `plot_scenario()` runs the Monte Carlo simulations and prepares comparison plots. |
| [study_analysis.py](../examples/pendulum/robust/study_analysis.py) | Reads saved scenarios and aggregates their performance. |

The ideal controller knows the true noise covariances; the nominal controller uses the reference covariances; the robust controller guards against distributions around the reference. All are evaluated on the same nonlinear physical model, using separate episodes.

## Generate data

Run from the repository root with `dr_lqg` activated:

```sh
python -m drlqg.examples.pendulum.robust.study
```

Defaults use `config/pendulum/parameters_mean/ref_equal_physical_hard/`, 500 episodes, 450 timesteps, and up to 25 Frank–Wolfe iterations. All Cholesky-factor perturbation standard deviations are 0.01, and both ambiguity radii are sampled uniformly between 0.01 and 0.1. Results are saved under `out/figure3/raw/`, created automatically. Each setting can still be overridden with command-line arguments.

The generator runs continuously: stop it with Ctrl+C after collecting enough completed scenarios. Slurm can streamline collection with parallel workers using distinct `--task_id` values.

Each timestamped folder contains `params.yaml`, the physical model, disturbance distributions, the robust policy, HTML reports, and three trajectory files: `episodes_physical.npz` (ideal), `episodes_reference.npz` (nominal), and `episodes_robust.npz` (robust).

## Analyze saved runs

Point the analysis at the parent directory containing the timestamped folders:

```sh
python -c "from pathlib import Path; Path('out/figure3/analysis').mkdir(parents=True, exist_ok=True)"
python -m drlqg.examples.pendulum.robust.study_analysis --input_folder out/figure3/raw --output_folder out/figure3/analysis
```

It skips incomplete/unreadable scenarios and reports the number loaded. Keep horizons, timesteps, and episode counts consistent. For a preview, append `--max_n_episodes_to_load 100`; this limits **scenarios**, not episodes.

The output folder contains `analysis.html` for browsing aggregate results and `metrics.npz` with per-episode balancing times and cost rates. The summaries average over episodes within each scenario. Reusing the output folder overwrites these files.

These commands generate fresh data. Exact reproduction of the published samples requires the original run archive; the complete baseline selection and random seeds are not documented here.
