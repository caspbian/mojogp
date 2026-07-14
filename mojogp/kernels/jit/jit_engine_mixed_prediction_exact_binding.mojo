"""Exact-variance mixed prediction Python binding."""

from std.python import PythonObject

from kernels.jit.jit_engine_mixed_prediction_bindings import _predict_mixed_python_for_method
from kernels.jit.jit_prediction import PREDICT_EXACT


def predict_mixed_exact_python(py_self: PythonObject, args: PythonObject) raises -> PythonObject:
    return _predict_mixed_python_for_method[PREDICT_EXACT](py_self, args)
