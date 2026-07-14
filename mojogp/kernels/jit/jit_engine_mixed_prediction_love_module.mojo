"""LOVE mixed prediction JIT engine module."""

from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.os import abort

from kernels.jit.jit_engine_mixed_prediction_love_binding import predict_mixed_love_python


@export
def PyInit_mojogp_jit_engine_mixed_prediction_love() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mojogp_jit_engine_mixed_prediction_love")
        m.def_py_function[predict_mixed_love_python](
            "predict_mixed_love",
            docstring="Predict mixed continuous+categorical GP with LOVE variance",
        )
        return m.finalize()
    except e:
        abort("Failed to init mojogp_jit_engine_mixed_prediction_love: " + String(e))
