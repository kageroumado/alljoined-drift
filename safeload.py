"""Load Alljoined-1.6M `preprocessed_eeg_*_flat.npy` files without running arbitrary pickle code.

The files have the .npy extension but are plain pickles (protocol 5). Each holds a dict of numpy
arrays, rebuilt through `numpy._core.numeric._frombuffer`. The unpickler below allows only the globals
that rebuild a numpy array. It refuses all others.
"""
import pickle
import sys

import numpy as np

ALLOWED = {
    ("numpy._core.numeric", "_frombuffer"),
    ("numpy.core.numeric", "_frombuffer"),
    ("numpy", "dtype"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
}


class _ArrayOnly(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"refused global {module}.{name}")
        return getattr(sys.modules.get(module) or __import__(module, fromlist=[name]), name)


def load(path):
    with open(path, "rb") as f:
        obj = _ArrayOnly(f).load()
    if not isinstance(obj, dict):
        raise TypeError(f"expected a dict, got {type(obj).__name__}")
    return obj
