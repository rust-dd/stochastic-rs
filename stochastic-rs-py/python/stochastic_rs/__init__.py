"""Simulation, statistical inference and quantitative finance with NumPy arrays."""

from . import _native
from ._native import *
from ._native import __all__, __version__
from ._protocols import install as _install

_install(_native)
