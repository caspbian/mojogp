"""Single-output mixed-kernel JIT engine Python bindings."""

from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.os import abort

from kernels.jit.jit_engine_mixed_train_binding import train_mixed_python


@export
def PyInit_mojogp_jit_engine_mixed() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mojogp_jit_engine_mixed")
        m.def_function[train_mixed_python]("train_mixed", docstring="Train mixed continuous+categorical GP")
        return m.finalize()
    except e:
        abort("Failed to init mojogp_jit_engine_mixed: " + String(e))
