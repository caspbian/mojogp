"""Mean-only mixed prediction Python binding for split JIT engines."""

from std.gpu.host import DeviceContext
from std.python import PythonObject, Python

from kernels.constants import float_dtype
from kernels.jit.jit_mixed_mean_prediction import (
    MixedMeanPredictionProvider,
    _cvt_mixed_mean_cross,
    _cvt_mixed_mean_diag,
    _cvt_mixed_mean_fwd,
    _cvt_mixed_mean_getf,
    _cvt_mixed_mean_mat,
    _cvt_mixed_mean_unoise,
    _cvt_mixed_mean_upd,
    _cvt_mixed_mean_xptr,
    predict_mixed_mean_jit,
)
from kernels.py_conversion import (
    bulk_copy_from_host_buffer,
    bulk_copy_int32_to_host_buffer,
    bulk_copy_to_host_buffer,
)


def predict_mixed_mean_only_python(py_self: PythonObject, args: PythonObject) raises -> PythonObject:
    """Predict mixed GP means using raw categorical buffers prepared by Python."""
    var np = Python.import_module("numpy")

    var info = args[0]
    var y_np = args[1]
    var x_test_np = args[2]
    var cat_train_var_major_np = args[3]
    var cat_test_var_major_np = args[4]
    var cont_params_np = args[5]
    var noise = Float32(Float64(py=args[6]))
    var mean = Float32(Float64(py=args[7]))
    var corr_flat_np = args[8]
    var offsets_np = args[9]
    var levels_np = args[10]
    var n_train = Int(py=args[11])
    var n_test = Int(py=args[12])
    var dim = Int(py=args[13])
    var num_cat_vars = Int(py=args[14])
    var max_cg_iter = Int(py=args[15])
    var cg_tol = Float32(Float64(py=args[16]))
    var method_int = Int(py=args[19])
    if method_int == 2:
        raise Error("method int 2 is not a public MojoGP training route")
    var use_materialized = method_int == 1

    var ctx = DeviceContext()

    var cat_train_c = np.ascontiguousarray(cat_train_var_major_np, dtype=np.int32).flatten()
    var cat_data_host = ctx.enqueue_create_host_buffer[DType.int32](n_train * num_cat_vars)
    ctx.synchronize()
    bulk_copy_int32_to_host_buffer(cat_train_c, cat_data_host, n_train * num_cat_vars)
    var cat_data_device = ctx.enqueue_create_buffer[DType.int32](n_train * num_cat_vars)
    ctx.enqueue_copy(cat_data_device, cat_data_host)

    var corr_flat_c = np.ascontiguousarray(corr_flat_np, dtype=np.float32).flatten()
    var corr_size = Int(py=corr_flat_c.shape[0])
    var corr_flat_host = ctx.enqueue_create_host_buffer[float_dtype](max(corr_size, 1))
    ctx.synchronize()
    bulk_copy_to_host_buffer(corr_flat_c, corr_flat_host, corr_size)
    var corr_flat_device = ctx.enqueue_create_buffer[float_dtype](max(corr_size, 1))
    ctx.enqueue_copy(corr_flat_device, corr_flat_host)

    var offsets_c = np.ascontiguousarray(offsets_np, dtype=np.int32).flatten()
    var offsets_host = ctx.enqueue_create_host_buffer[DType.int32](max(num_cat_vars, 1))
    ctx.synchronize()
    bulk_copy_int32_to_host_buffer(offsets_c, offsets_host, num_cat_vars)
    var offsets_device = ctx.enqueue_create_buffer[DType.int32](max(num_cat_vars, 1))
    ctx.enqueue_copy(offsets_device, offsets_host)

    var levels_c = np.ascontiguousarray(levels_np, dtype=np.int32).flatten()
    var levels_host = ctx.enqueue_create_host_buffer[DType.int32](max(num_cat_vars, 1))
    ctx.synchronize()
    bulk_copy_int32_to_host_buffer(levels_c, levels_host, num_cat_vars)
    var levels_device = ctx.enqueue_create_buffer[DType.int32](max(num_cat_vars, 1))
    ctx.enqueue_copy(levels_device, levels_host)

    var provider_ptr = Int(py=info["provider_ptr"])
    var n_prov = Int(py=info["n"])
    var num_gp = Int(py=info["num_gradient_params"])
    var x_ptr_addr = Int(py=info["x_ptr"])

    var provider = MixedMeanPredictionProvider(
        provider_ptr=provider_ptr,
        ctx=ctx,
        n=n_prov,
        x_ptr=_cvt_mixed_mean_xptr(x_ptr_addr),
        extract_diagonal=_cvt_mixed_mean_diag(Int(py=info["extract_diagonal"])),
        update_params=_cvt_mixed_mean_upd(Int(py=info["update_params"])),
        update_noise=_cvt_mixed_mean_unoise(Int(py=info["update_noise"])),
        get_noise=_cvt_mixed_mean_getf(Int(py=info["get_noise"])),
        get_diagonal_value=_cvt_mixed_mean_getf(Int(py=info["get_diagonal_value"])),
        mixed_forward_matvec=_cvt_mixed_mean_fwd(Int(py=info["mixed_forward_matvec"])),
        mixed_cross_matvec=_cvt_mixed_mean_cross(Int(py=info["mixed_cross_matvec"])),
        mixed_materialize=_cvt_mixed_mean_mat(Int(py=info["mixed_materialize"])),
    )

    var cont_params_c = np.ascontiguousarray(cont_params_np, dtype=np.float32).flatten()
    var params_host = ctx.enqueue_create_host_buffer[float_dtype](max(num_gp, 1))
    ctx.synchronize()
    bulk_copy_to_host_buffer(cont_params_c, params_host, num_gp)
    provider.update_params(params_host.unsafe_ptr())
    provider.update_noise(noise)

    var y_c = np.ascontiguousarray(y_np, dtype=np.float32).flatten()
    var y_host = ctx.enqueue_create_host_buffer[float_dtype](n_train)
    ctx.synchronize()
    bulk_copy_to_host_buffer(y_c, y_host, n_train)
    var y_device = ctx.enqueue_create_buffer[float_dtype](n_train)
    ctx.enqueue_copy(y_device, y_host)

    var x_test_c = np.ascontiguousarray(x_test_np, dtype=np.float32).flatten()
    var x_test_host = ctx.enqueue_create_host_buffer[float_dtype](n_test * dim)
    ctx.synchronize()
    bulk_copy_to_host_buffer(x_test_c, x_test_host, n_test * dim)
    var x_test_device = ctx.enqueue_create_buffer[float_dtype](n_test * dim)
    ctx.enqueue_copy(x_test_device, x_test_host)

    var cat_test_c = np.ascontiguousarray(cat_test_var_major_np, dtype=np.int32).flatten()
    var cat_test_host = ctx.enqueue_create_host_buffer[DType.int32](n_test * num_cat_vars)
    ctx.synchronize()
    bulk_copy_int32_to_host_buffer(cat_test_c, cat_test_host, n_test * num_cat_vars)
    var cat_test_device = ctx.enqueue_create_buffer[DType.int32](n_test * num_cat_vars)
    ctx.enqueue_copy(cat_test_device, cat_test_host)
    ctx.synchronize()

    var mean_host = predict_mixed_mean_jit(
        provider^,
        cat_data_device.unsafe_ptr(),
        corr_flat_device.unsafe_ptr(),
        offsets_device.unsafe_ptr(),
        levels_device.unsafe_ptr(),
        num_cat_vars,
        ctx,
        y_device.unsafe_ptr(),
        x_test_device.unsafe_ptr(),
        cat_test_device.unsafe_ptr(),
        n_train,
        n_test,
        noise,
        mean,
        max_cg_iter,
        cg_tol,
        use_materialized,
    )

    var out = Python.dict()
    out["mean"] = bulk_copy_from_host_buffer(mean_host, n_test)
    out["variance"] = np.zeros(n_test, dtype=np.float32)
    out["std"] = np.zeros(n_test, dtype=np.float32)
    out["lanczos_rank_used"] = 0

    _ = cat_data_host
    _ = cat_data_device
    _ = corr_flat_host
    _ = corr_flat_device
    _ = offsets_host
    _ = offsets_device
    _ = levels_host
    _ = levels_device
    _ = params_host
    _ = y_host
    _ = y_device
    _ = x_test_host
    _ = x_test_device
    _ = cat_test_host
    _ = cat_test_device
    _ = mean_host

    return out
