"""Core single-output JIT engine Python bindings."""

from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.os import abort

from kernels.jit.jit_engine_bindings import train_python, predict_python


@export
def PyInit_mojogp_jit_engine() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mojogp_jit_engine")
        m.def_py_function[train_python]("train", docstring="Train GP with JIT kernel fn ptrs")
        m.def_py_function[predict_python]("predict", docstring="Predict with JIT kernel fn ptrs")
        return m.finalize()
    except e:
        abort("Failed to init mojogp_jit_engine: " + String(e))
