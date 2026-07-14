"""Multi-output JIT engine Python bindings.

This sibling extension keeps ICM-style multi-output wrappers out of the core
engine compile while preserving the same Python engine attributes through the
loader proxy.
"""

from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.os import abort

from kernels.jit.jit_engine_multi_output_bindings import (
    train_multi_output_python,
    predict_multi_output_python,
    sample_multi_output_pathwise_python,
    train_multi_output_mixed_python,
    sample_multi_output_mixed_pathwise_python,
    predict_multi_output_mixed_python,
)


@export
def PyInit_mojogp_jit_engine_multi_output() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mojogp_jit_engine_multi_output")
        m.def_py_function[train_multi_output_python]("train_multi_output", docstring="Train multi-output GP with Kronecker/ICM")
        m.def_py_function[predict_multi_output_python]("predict_multi_output", docstring="Predict mean for multi-output GP with Kronecker/ICM")
        m.def_py_function[sample_multi_output_pathwise_python]("sample_multi_output_pathwise", docstring="Compute one backend correction sample for MultiOutputGP pathwise sampling")
        m.def_py_function[train_multi_output_mixed_python]("train_multi_output_mixed", docstring="Train mixed multi-output GP with Kronecker/ICM")
        m.def_py_function[sample_multi_output_mixed_pathwise_python]("sample_multi_output_mixed_pathwise", docstring="Compute one backend correction sample for mixed MultiOutputGP pathwise sampling")
        m.def_py_function[predict_multi_output_mixed_python]("predict_multi_output_mixed", docstring="Predict with trained mixed multi-output GP")
        return m.finalize()
    except e:
        abort("Failed to init mojogp_jit_engine_multi_output: " + String(e))
