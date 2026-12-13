from __future__ import annotations

# NumPy
import numpy as np
from numpy.typing import NDArray

# Utils
from alutils import Number

# Structures
Timestep = int
TimeHorizon = int | float # float to account for np.inf
InfiniteTimeHorizon = np.inf

# Linear algebra
Matrix = NDArray | Number
Vector = NDArray | Number
