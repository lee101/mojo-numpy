"""Alternate import for the same Mojo-backed NumPy subset."""

import sys

import mojonumpy as _impl

__all__ = _impl.__all__
__version__ = _impl.__version__
sys.modules[__name__ + ".linalg"] = _impl.linalg
sys.modules[__name__ + ".random"] = _impl.random


def __dir__() -> list[str]:
    return dir(_impl)


def __getattr__(name: str):
    return getattr(_impl, name)
