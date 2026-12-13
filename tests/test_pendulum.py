# Pytest
import pytest

# Python
import subprocess

def test_pendulum_visualization():
    subprocess.run(["python", "-m", "drlqg.examples.pendulum", "--test"],
                   timeout=10, check=True)

@pytest.mark.slow
def test_pendulum_plot():
    subprocess.run(["python", "-m", "drlqg.examples.pendulum.plot", "--test"],
                    timeout=120, check=True)
