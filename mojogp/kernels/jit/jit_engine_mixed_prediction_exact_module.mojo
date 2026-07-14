"""Exact mixed prediction JIT engine module."""

from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.os import abort

from kernels.jit.jit_engine_mixed_prediction_exact_binding import predict_mixed_exact_python


@export
def PyInit_mojogp_jit_engine_mixed_prediction_exact() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mojogp_jit_engine_mixed_prediction_exact")
        m.def_py_function[predict_mixed_exact_python](
            "predict_mixed_exact",
            docstring="Predict mixed continuous+categorical GP with exact variance",
        )
        return m.finalize()
    except e:
        abort("Failed to init mojogp_jit_engine_mixed_prediction_exact: " + String(e))
