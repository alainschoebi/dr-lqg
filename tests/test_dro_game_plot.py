# Pytest
import pytest

# Python
import subprocess

@pytest.mark.slow
def test_dr_game_plot():
    subprocess.run(["python", "-m", "drlqg.game"])

@pytest.mark.slow
def test_experiment_ibr():
    subprocess.run(["python", "-m", "drlqg.examples.ibr.affine_gaussian_1d"])
    subprocess.run(["python", "-m",
                    "drlqg.examples.ibr.linear_zero_mean_gaussian"])

@pytest.mark.slow
def test_experiment_maxmin_no_nash():
    subprocess.run(["python", "-m", "drlqg.experiments.maxmin_no_nash"])
