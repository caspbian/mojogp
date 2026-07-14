"""Mixed training Python binding for split JIT engines."""

from std.gpu.host import DeviceContext
from std.python import PythonObject, Python

from kernels.categorical_state import CategoricalCorrelationState
from kernels.constants import (
    CAT_KERNEL_CR,
    CAT_KERNEL_EHH,
    CAT_KERNEL_FE,
    CAT_KERNEL_GD,
    CAT_KERNEL_HH,
    float_dtype,
)
from kernels.jit.jit_mixed import train_mixed_jit
from kernels.jit.jit_mixed_training_provider import (
    MixedTrainingProvider,
    _cvt_mixed_train_diag,
    _cvt_mixed_train_fused_grad,
    _cvt_mixed_train_fwd,
    _cvt_mixed_train_getf,
    _cvt_mixed_train_mat,
    _cvt_mixed_train_unoise,
    _cvt_mixed_train_upd,
    _cvt_mixed_train_xptr,
)
from kernels.py_conversion import bulk_copy_to_host_buffer


@no_inline
def train_mixed_python(args: PythonObject) raises -> PythonObject:
    """Train mixed continuous+categorical GP."""
    var np = Python.import_module("numpy")
    var num_args = len(args)
    if num_args < 19 or num_args > 21:
        raise Error("train_mixed expects 19 positional fields plus optional progress callback and interval")

    var info = args[0]
    var y_np = args[1]
    var cont_params_np = args[2]
    var init_noise = Float32(Float64(py=args[3]))
    var cat_data_np = args[4]
    var cat_specs_py = args[5]
    var cat_params_np = args[6]

    var max_iters = Int(py=args[7])
    var lr = Float32(Float64(py=args[8]))
    var num_probes = Int(py=args[9])
    var max_cg_iter = Int(py=args[10])
    var cg_tol = Float32(Float64(py=args[11]))
    var precond_rank = Int(py=args[12])
    var verbose = Bool(py=args[13])
    var method_int = Int(py=args[14])
    var precond_method = Int(py=args[15])
    var enable_early_stopping = Bool(py=args[16])
    var early_stop_patience = Int(py=args[17])
    var early_stop_tol = Float32(Float64(py=args[18]))
    var progress_callback: PythonObject = None
    var progress_interval = 1
    if num_args > 19:
        progress_callback = args[19]
    if num_args > 20:
        progress_interval = Int(py=args[20])
    var progress_enabled = not (progress_callback is None)

    if method_int == 2:
        raise Error("method int 2 is not a public MojoGP training route")
    var use_materialized = method_int == 1

    var n = Int(py=y_np.shape[0])
    var num_cat_vars = Int(py=cat_data_np.shape[1])
    var ctx = DeviceContext()

    var levels_list = List[Int]()
    var ktypes_list = List[Int]()
    for v in range(num_cat_vars):
        var spec = cat_specs_py[v]
        var levels = Int(py=spec["levels"])
        var ktype_str = String(spec["kernel_type"])
        var ktype = CAT_KERNEL_GD
        if ktype_str == "gd":
            ktype = CAT_KERNEL_GD
        elif ktype_str == "cr":
            ktype = CAT_KERNEL_CR
        elif ktype_str == "ehh":
            ktype = CAT_KERNEL_EHH
        elif ktype_str == "hh":
            ktype = CAT_KERNEL_HH
        elif ktype_str == "fe":
            ktype = CAT_KERNEL_FE
        levels_list.append(levels)
        ktypes_list.append(ktype)

    var cat_state = CategoricalCorrelationState(ctx, levels_list^, ktypes_list^, n)
    var total_cat_params = cat_state.total_cat_params

    var cat_data_c = np.ascontiguousarray(cat_data_np, dtype=np.int32)
    var cat_data_host = ctx.enqueue_create_host_buffer[DType.int32](n * num_cat_vars)
    ctx.synchronize()
    for v in range(num_cat_vars):
        for i in range(n):
            cat_data_host.unsafe_ptr()[v * n + i] = Int32(Int(py=cat_data_c[i][v]))
    cat_state.upload_categorical_data(cat_data_host)

    var cat_params_c = np.ascontiguousarray(cat_params_np, dtype=np.float32).flatten()
    var cat_params_host = ctx.enqueue_create_host_buffer[float_dtype](max(total_cat_params, 1))
    ctx.synchronize()
    for i in range(total_cat_params):
        cat_params_host.unsafe_ptr()[i] = Float32(Float64(py=cat_params_c[i]))
    cat_state.update_correlation_matrices(cat_params_host.unsafe_ptr())

    var provider_ptr = Int(py=info["provider_ptr"])
    var n_prov = Int(py=info["n"])
    var num_gp = Int(py=info["num_gradient_params"])
    var x_ptr_addr = Int(py=info["x_ptr"])

    var cont_params_c = np.ascontiguousarray(cont_params_np, dtype=np.float32).flatten()
    var provider = MixedTrainingProvider(
        provider_ptr=provider_ptr, ctx=ctx, n=n_prov,
        x_ptr=_cvt_mixed_train_xptr(x_ptr_addr),
        extract_diagonal=_cvt_mixed_train_diag(Int(py=info["extract_diagonal"])),
        update_params=_cvt_mixed_train_upd(Int(py=info["update_params"])),
        update_noise=_cvt_mixed_train_unoise(Int(py=info["update_noise"])),
        get_noise=_cvt_mixed_train_getf(Int(py=info["get_noise"])),
        get_diagonal_value=_cvt_mixed_train_getf(Int(py=info["get_diagonal_value"])),
        mixed_forward_matvec=_cvt_mixed_train_fwd(Int(py=info["mixed_forward_matvec"])),
        mixed_fused_gradient_matvec=_cvt_mixed_train_fused_grad(Int(py=info["mixed_fused_gradient_matvec"])),
        mixed_materialize=_cvt_mixed_train_mat(Int(py=info["mixed_materialize"])),
    )

    var cont_params_host = ctx.enqueue_create_host_buffer[float_dtype](max(num_gp, 1))
    ctx.synchronize()
    for i in range(num_gp):
        cont_params_host.unsafe_ptr()[i] = Float32(Float64(py=cont_params_c[i]))
    provider.update_params(cont_params_host.unsafe_ptr())
    provider.update_noise(init_noise)

    var y_c = np.ascontiguousarray(y_np, dtype=np.float32)
    var y_host = ctx.enqueue_create_host_buffer[float_dtype](n)
    ctx.synchronize()
    bulk_copy_to_host_buffer(y_c, y_host, n)

    var result = train_mixed_jit(
        provider^, cat_state, ctx,
        y_host.unsafe_ptr(), n,
        num_cont_params=num_gp,
        initial_cont_params_ptr=cont_params_host.unsafe_ptr(),
        initial_noise=init_noise,
        initial_cat_params_ptr=cat_params_host.unsafe_ptr(),
        total_cat_params=total_cat_params,
        max_iterations=max_iters,
        learning_rate=lr,
        num_probes=num_probes,
        max_cg_iter=max_cg_iter,
        cg_tol=cg_tol,
        precond_rank=precond_rank,
        precond_method=precond_method,
        verbose=verbose,
        use_materialized=use_materialized,
        enable_early_stopping=enable_early_stopping,
        early_stop_patience=early_stop_patience,
        early_stop_tol=early_stop_tol,
        progress_callback=progress_callback,
        progress_interval=progress_interval,
        progress_enabled=progress_enabled,
    )

    var out = Python.dict()
    out["status"] = "trained"
    out["num_cat_vars"] = num_cat_vars
    out["total_cat_params"] = total_cat_params
    out["num_cont_params"] = result.num_cont_params
    out["nll"] = Float64(result.final_nll)
    out["noise"] = Float64(result.noise)
    out["mean"] = Float64(result.mean)
    out["iterations"] = result.iterations
    out["converged"] = result.converged
    out["training_route"] = "materialized" if use_materialized else "matrix_free"
    out["materialization_mode"] = method_int
    out["precond_method"] = precond_method
    out["precond_rank"] = precond_rank
    out["enable_early_stopping"] = enable_early_stopping
    out["early_stop_patience"] = early_stop_patience
    out["early_stop_tol"] = Float64(early_stop_tol)

    var params_list = Python.list()
    for i in range(result.num_cont_params):
        params_list.append(Float64(result.final_params[i]))
    out["params"] = params_list

    var cat_out = np.zeros(total_cat_params, dtype=np.float32)
    for k in range(total_cat_params):
        cat_out[k] = Float64(result.cat_params[k])
    out["cat_params"] = cat_out

    var iter_times_list = Python.list()
    for i in range(len(result.iter_times_ns)):
        iter_times_list.append(Float64(result.iter_times_ns[i]) / 1e6)
    out["iter_times_ms"] = iter_times_list

    var iter_times_ns_list = Python.list()
    for i in range(len(result.iter_times_ns)):
        iter_times_ns_list.append(result.iter_times_ns[i])
    out["iter_times_ns"] = iter_times_ns_list

    var nll_hist_list = Python.list()
    for i in range(len(result.nll_history)):
        nll_hist_list.append(Float64(result.nll_history[i]))
    out["nll_history"] = nll_hist_list

    var cg_hist_list = Python.list()
    for i in range(len(result.cg_iterations_history)):
        cg_hist_list.append(result.cg_iterations_history[i])
    out["cg_iterations_history"] = cg_hist_list

    _ = cat_data_host
    _ = cat_params_host
    _ = cont_params_host
    _ = y_host

    return out
