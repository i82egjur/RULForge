"""Numerical calls shared by legacy and modern NumPy."""

import numpy as np


try:
    trapezoid = np.trapezoid
except AttributeError:
    trapezoid = np.trapz
