"""Single-output prediction JIT engine Python bindings."""

from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.os import abort

from kernels.jit.jit_engine_bindings import (
    benchmark_provider_ops_python,
    prepare_prediction_cache_python,
    predict_with_cache_python,
    destroy_prediction_cache_python,
)


@export
def PyInit_mojogp_jit_engine_prediction() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mojogp_jit_engine_prediction")
        m.def_py_function[benchmark_provider_ops_python]("benchmark_provider_ops", docstring="Benchmark generated provider matvec ops in isolation")
        m.def_py_function[prepare_prediction_cache_python]("prepare_prediction_cache", docstring="Prepare device-resident single-output prediction cache")
        m.def_py_function[predict_with_cache_python]("predict_with_cache", docstring="Predict with a device-resident single-output prediction cache")
        m.def_py_function[destroy_prediction_cache_python]("destroy_prediction_cache", docstring="Destroy a device-resident single-output prediction cache")
        return m.finalize()
    except e:
        abort("Failed to init mojogp_jit_engine_prediction: " + String(e))
