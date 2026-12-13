# Typing
from typing import Optional, TYPE_CHECKING

# NumPy
import numpy as np

# Matplotlib
import matplotlib.pyplot as plt

# Python
from pathlib import Path

if TYPE_CHECKING:
    from drlqg.simulation import Simulation


def visualize_cost_histogram(
        simulation: "Simulation", n_episodes: int = 100,
        show: bool = False, savefig: Optional[Path | str] = None,
        n_bins: int = 30
    ) -> None:
    """
    Visualize the cost distribution for a given simulation. The function
    essentially produces `n_runs` Monte Carlo estimates of the cost and plots
    its distribution.
    """
    # Run the simulation n times
    episodes = simulation.run_n_episodes(n_episodes)

    # Create figure
    plt.figure()

    # Plot the histogram of costs
    plt.hist(episodes.total_costs, bins=n_bins, edgecolor='black')
    plt.xlabel("Cost")
    plt.ylabel("Count")
    plt.title(f"Cost distribution (mean={episodes.avg_total_cost:.2f})")

    # Show or save the figure
    if savefig: plt.savefig(savefig)
    if show: plt.show()
    else: plt.close()

    return
