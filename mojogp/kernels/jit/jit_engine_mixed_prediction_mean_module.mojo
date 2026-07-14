"""Mean-only mixed prediction JIT engine module."""

from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.os import abort

from kernels.jit.jit_engine_mixed_prediction_mean_binding import predict_mixed_mean_only_python


@export
def PyInit_mojogp_jit_engine_mixed_prediction_mean() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mojogp_jit_engine_mixed_prediction_mean")
        m.def_py_function[predict_mixed_mean_only_python](
            "predict_mixed_mean_only",
            docstring="Predict mixed continuous+categorical GP means",
        )
        return m.finalize()
    except e:
        abort("Failed to init mojogp_jit_engine_mixed_prediction_mean: " + String(e))
