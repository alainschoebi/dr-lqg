# Pytest
import pytest

# Python
import subprocess

@pytest.mark.slow
def test_experiments_ibr_linear_zero_mean_gaussian():
    subprocess.run(["python", "-m",
                    "drlqg.experiments.ibr.linear_zero_mean_gaussian"],
                   timeout=120, check=True)

@pytest.mark.slow
def test_experiments_ibr_affine_gaussian_1d():
    subprocess.run(["python", "-m",
                    "drlqg.experiments.ibr.affine_gaussian_1d"],
                    timeout=240, check=True)

@pytest.mark.slow
def test_experiments_frank_wolfe():
    subprocess.run(["python", "-m",
                    "drlqg.experiments.frank_wolfe", "--test"],
                    timeout=240, check=True)
