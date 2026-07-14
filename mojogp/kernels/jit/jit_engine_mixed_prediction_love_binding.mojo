"""LOVE mixed prediction Python binding."""

from std.python import PythonObject

from kernels.jit.jit_engine_mixed_prediction_bindings import _predict_mixed_python_for_method
from kernels.jit.jit_prediction import PREDICT_LOVE


def predict_mixed_love_python(py_self: PythonObject, args: PythonObject) raises -> PythonObject:
    return _predict_mixed_python_for_method[PREDICT_LOVE](py_self, args)
