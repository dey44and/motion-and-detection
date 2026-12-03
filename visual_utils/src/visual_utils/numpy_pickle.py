"""Read experiment exports containing primitive metadata and NumPy arrays."""

from __future__ import annotations

import importlib
import pickle

import numpy as np


# NumPy 1.26 exposes a partial numpy._core compatibility package after Arrow
# imports it. NumPy's major version identifies the actual reconstruction module.
_NUMPY_CORE = "numpy._core" if np.lib.NumpyVersion(np.__version__).major >= 2 else "numpy.core"


class RestrictedNumpyUnpickler(pickle.Unpickler):
    """Limit pickle globals to NumPy array and scalar reconstruction."""

    error_type = pickle.UnpicklingError

    def find_class(self, module: str, name: str):
        if (module, name) in {("numpy", "ndarray"), ("numpy", "dtype")}:
            return getattr(np, name)
        if module in {"numpy.core.multiarray", "numpy._core.multiarray"} and name in {"_reconstruct", "scalar"}:
            return getattr(importlib.import_module(_NUMPY_CORE + ".multiarray"), name)
        if module in {"numpy.core.numeric", "numpy._core.numeric"} and name == "_frombuffer":
            return getattr(importlib.import_module(_NUMPY_CORE + ".numeric"), name)
        raise self.error_type(
            f"Unsupported pickle global {module}.{name}. Export NumPy arrays and primitive metadata; "
            "Torch tensors and model objects are not accepted."
        )
