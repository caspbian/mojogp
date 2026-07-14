"""LMC JIT engine Python bindings.

This sibling extension keeps LMC wrappers out of the core engine compile while
preserving the same Python engine attributes through the loader proxy.
"""

from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.os import abort

from kernels.jit.jit_engine_lmc_bindings import (
    train_lmc_mixed_python,
    train_lmc_python,
    sample_lmc_pathwise_python,
    sample_lmc_mixed_pathwise_python,
    predict_lmc_python,
    predict_lmc_mixed_python,
)


@export
def PyInit_mojogp_jit_engine_lmc() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("mojogp_jit_engine_lmc")
        m.def_py_function[train_lmc_mixed_python]("train_lmc_mixed", docstring="Train mixed LMC multi-output GP with per-latent categorical state")
        m.def_py_function[train_lmc_python]("train_lmc", docstring="Train LMC multi-output GP with R latent kernels")
        m.def_py_function[sample_lmc_pathwise_python]("sample_lmc_pathwise", docstring="Compute one backend correction sample for MultiOutputLMCGP pathwise sampling")
        m.def_py_function[sample_lmc_mixed_pathwise_python]("sample_lmc_mixed_pathwise", docstring="Compute one backend correction sample for mixed MultiOutputLMCGP pathwise sampling")
        m.def_py_function[predict_lmc_python]("predict_lmc", docstring="Predict mean for LMC multi-output GP using GPU cross-matvec per latent")
        m.def_py_function[predict_lmc_mixed_python]("predict_lmc_mixed", docstring="Predict with trained mixed LMC multi-output GP using GPU mixed cross-matvec per latent")
        return m.finalize()
    except e:
        abort("Failed to init mojogp_jit_engine_lmc: " + String(e))
