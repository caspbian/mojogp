"""Handwritten fn-ptr module emitter for the internal PFK route."""


def emit_pfk_fn_ptr_module(module_name: str) -> str:
    """Generate a PFK provider module that exports the standard JIT fn-ptr ABI."""

    return f'''"""Internal PFK kernel module: {module_name}."""
from std.python import PythonObject, Python
from std.python.bindings import PythonModuleBuilder
from std.gpu.host import DeviceContext, DeviceBuffer
from std.gpu import block_dim, block_idx, thread_idx
from std.memory import UnsafePointer, alloc
from std.math import ceildiv, exp, sqrt
from std.os import abort

alias NPARAMS = 2
alias BLOCK = 128
alias DESC_EPS = Float32(1.0e-12)


struct JITProvider(Movable):
    var ctx: DeviceContext
    var params_host: UnsafePointer[Float32, MutAnyOrigin]
    var params_gpu_owner: UnsafePointer[DeviceBuffer[DType.float32], MutAnyOrigin]
    var params_gpu: UnsafePointer[Float32, MutAnyOrigin]
    var noise: Float32
    var n: Int
    var dim: Int
    var x_owner: UnsafePointer[DeviceBuffer[DType.float32], MutAnyOrigin]
    var x_ptr: UnsafePointer[Float32, MutAnyOrigin]
    var k_matrix_owner: UnsafePointer[DeviceBuffer[DType.float32], MutAnyOrigin]
    var k_matrix_ptr: UnsafePointer[Float32, MutAnyOrigin]
    var is_materialized: Bool
    var materialization_mode: Int

    def __init__(
        out self,
        ctx: DeviceContext,
        params_host: UnsafePointer[Float32, MutAnyOrigin],
        params_gpu_owner: UnsafePointer[DeviceBuffer[DType.float32], MutAnyOrigin],
        params_gpu: UnsafePointer[Float32, MutAnyOrigin],
        noise: Float32,
        n: Int,
        dim: Int,
        x_owner: UnsafePointer[DeviceBuffer[DType.float32], MutAnyOrigin],
        x_ptr: UnsafePointer[Float32, MutAnyOrigin],
    ):
        self.ctx = ctx
        self.params_host = params_host
        self.params_gpu_owner = params_gpu_owner
        self.params_gpu = params_gpu
        self.noise = noise
        self.n = n
        self.dim = dim
        self.x_owner = x_owner
        self.x_ptr = x_ptr
        self.k_matrix_owner = UnsafePointer[DeviceBuffer[DType.float32], MutAnyOrigin].unsafe_dangling()
        self.k_matrix_ptr = UnsafePointer[Float32, MutAnyOrigin].unsafe_dangling()
        self.is_materialized = False
        self.materialization_mode = 0


@always_inline
def _get_prov(provider_ptr: Int) -> UnsafePointer[JITProvider, MutAnyOrigin]:
    var slot = alloc[Int](1)
    slot[] = provider_ptr
    var result = slot.bitcast[UnsafePointer[JITProvider, MutAnyOrigin]]()[]
    slot.free()
    return result


@always_inline
def _row_sum(x_ptr: UnsafePointer[Float32, MutAnyOrigin], row: Int, dim: Int) -> Float32:
    var s = Float32(0.0)
    var base = row * dim
    for k in range(dim):
        s += x_ptr[base + k]
    return s


@always_inline
def _pfk_bc(
    x_left: UnsafePointer[Float32, MutAnyOrigin],
    left_row: Int,
    x_right: UnsafePointer[Float32, MutAnyOrigin],
    right_row: Int,
    dim: Int,
) -> Float32:
    var s_left = _row_sum(x_left, left_row, dim)
    var s_right = _row_sum(x_right, right_row, dim)
    if s_left <= DESC_EPS and s_right <= DESC_EPS:
        return Float32(1.0)
    if s_left <= DESC_EPS or s_right <= DESC_EPS:
        return Float32(0.0)
    var acc = Float32(0.0)
    var left_base = left_row * dim
    var right_base = right_row * dim
    for k in range(dim):
        var a = x_left[left_base + k] / s_left
        var b = x_right[right_base + k] / s_right
        acc += sqrt(a * b)
    if acc < Float32(0.0):
        return Float32(0.0)
    if acc > Float32(1.0):
        return Float32(1.0)
    return acc


@always_inline
def _pfk_dist(
    x_left: UnsafePointer[Float32, MutAnyOrigin],
    left_row: Int,
    x_right: UnsafePointer[Float32, MutAnyOrigin],
    right_row: Int,
    dim: Int,
) -> Float32:
    var bc = _pfk_bc(x_left, left_row, x_right, right_row, dim)
    return Float32(1.0) - bc


@always_inline
def _pfk_base(dist: Float32, params_ptr: UnsafePointer[Float32, MutAnyOrigin]) -> Float32:
    return exp(-params_ptr[0] * dist)


@always_inline
def _pfk_value(dist: Float32, params_ptr: UnsafePointer[Float32, MutAnyOrigin]) -> Float32:
    return params_ptr[1] * _pfk_base(dist, params_ptr)


def kernel_fill_pfk_matrix(
    K_ptr: UnsafePointer[Float32, MutAnyOrigin],
    x_ptr: UnsafePointer[Float32, MutAnyOrigin],
    params_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n: Int,
    dim: Int,
) -> None:
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var j = Int(block_idx.y * block_dim.y + thread_idx.y)
    if i >= n or j >= n:
        return
    var dist = _pfk_dist(x_ptr, i, x_ptr, j, dim)
    K_ptr[i * n + j] = _pfk_value(dist, params_ptr)


def kernel_dense_matvec(
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    K_ptr: UnsafePointer[Float32, MutAnyOrigin],
    v_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n: Int,
    num_cols: Int,
    noise: Float32,
) -> None:
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var col = Int(block_idx.y * block_dim.y + thread_idx.y)
    if i >= n or col >= num_cols:
        return
    var acc = Float32(0.0)
    for j in range(n):
        acc += K_ptr[i * n + j] * v_ptr[col * n + j]
    out_ptr[col * n + i] = acc + noise * v_ptr[col * n + i]


def kernel_pfk_forward_matvec(
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    x_ptr: UnsafePointer[Float32, MutAnyOrigin],
    v_ptr: UnsafePointer[Float32, MutAnyOrigin],
    params_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n: Int,
    dim: Int,
    num_cols: Int,
    noise: Float32,
) -> None:
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var col = Int(block_idx.y * block_dim.y + thread_idx.y)
    if i >= n or col >= num_cols:
        return
    var acc = Float32(0.0)
    for j in range(n):
        var dist = _pfk_dist(x_ptr, i, x_ptr, j, dim)
        acc += _pfk_value(dist, params_ptr) * v_ptr[col * n + j]
    out_ptr[col * n + i] = acc + noise * v_ptr[col * n + i]


def kernel_pfk_gradient_matvec(
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    x_ptr: UnsafePointer[Float32, MutAnyOrigin],
    v_ptr: UnsafePointer[Float32, MutAnyOrigin],
    params_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n: Int,
    dim: Int,
    num_cols: Int,
    param_index: Int,
) -> None:
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var col = Int(block_idx.y * block_dim.y + thread_idx.y)
    if i >= n or col >= num_cols:
        return
    var acc = Float32(0.0)
    for j in range(n):
        var dist = _pfk_dist(x_ptr, i, x_ptr, j, dim)
        var base = _pfk_base(dist, params_ptr)
        var grad_val = base
        if param_index == 0:
            grad_val = -dist * params_ptr[1] * base
        acc += grad_val * v_ptr[col * n + j]
    out_ptr[col * n + i] = acc


def kernel_pfk_fused_gradient_matvec(
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    x_ptr: UnsafePointer[Float32, MutAnyOrigin],
    v_ptr: UnsafePointer[Float32, MutAnyOrigin],
    params_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n: Int,
    dim: Int,
    num_cols: Int,
) -> None:
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var packed = Int(block_idx.y * block_dim.y + thread_idx.y)
    var param_index = packed // num_cols
    var col = packed - param_index * num_cols
    if i >= n or param_index >= NPARAMS or col >= num_cols:
        return
    var acc = Float32(0.0)
    for j in range(n):
        var dist = _pfk_dist(x_ptr, i, x_ptr, j, dim)
        var base = _pfk_base(dist, params_ptr)
        var grad_val = base
        if param_index == 0:
            grad_val = -dist * params_ptr[1] * base
        acc += grad_val * v_ptr[col * n + j]
    out_ptr[param_index * n * num_cols + col * n + i] = acc


def kernel_pfk_cross_matvec(
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    x_test_ptr: UnsafePointer[Float32, MutAnyOrigin],
    x_train_ptr: UnsafePointer[Float32, MutAnyOrigin],
    v_ptr: UnsafePointer[Float32, MutAnyOrigin],
    params_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n_train: Int,
    n_test: Int,
    dim: Int,
    num_cols: Int,
) -> None:
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var col = Int(block_idx.y * block_dim.y + thread_idx.y)
    if i >= n_test or col >= num_cols:
        return
    var acc = Float32(0.0)
    for j in range(n_train):
        var dist = _pfk_dist(x_test_ptr, i, x_train_ptr, j, dim)
        acc += _pfk_value(dist, params_ptr) * v_ptr[col * n_train + j]
    out_ptr[col * n_test + i] = acc


def kernel_pfk_fill_cross_covariance(
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    x_test_ptr: UnsafePointer[Float32, MutAnyOrigin],
    x_train_ptr: UnsafePointer[Float32, MutAnyOrigin],
    params_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n_test: Int,
    n_train: Int,
    dim: Int,
) -> None:
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    var j = Int(block_idx.y * block_dim.y + thread_idx.y)
    if i >= n_test or j >= n_train:
        return
    var dist = _pfk_dist(x_test_ptr, i, x_train_ptr, j, dim)
    out_ptr[i * n_train + j] = _pfk_value(dist, params_ptr)


def _free_device_buffer_owner(owner: UnsafePointer[DeviceBuffer[DType.float32], MutAnyOrigin]):
    var dangling = UnsafePointer[DeviceBuffer[DType.float32], MutAnyOrigin].unsafe_dangling()
    if Int(owner) != Int(dangling):
        owner.destroy_pointee()
        owner.free()


def _destroy_provider(prov: UnsafePointer[JITProvider, MutAnyOrigin]):
    _free_device_buffer_owner(prov[].params_gpu_owner)
    _free_device_buffer_owner(prov[].x_owner)
    _free_device_buffer_owner(prov[].k_matrix_owner)
    prov[].params_host.free()
    prov.destroy_pointee()
    prov.free()


def _do_materialize(prov: UnsafePointer[JITProvider, MutAnyOrigin]) raises:
    var ctx = prov[].ctx
    var n = prov[].n
    if not prov[].is_materialized:
        var K_buf = ctx.enqueue_create_buffer[DType.float32](n * n)
        prov[].k_matrix_ptr = K_buf.unsafe_ptr()
        var K_heap = alloc[DeviceBuffer[DType.float32]](1)
        K_heap.init_pointee_move(K_buf^)
        prov[].k_matrix_owner = K_heap
        prov[].is_materialized = True
    prov[].materialization_mode = 1
    alias TILE = 16
    ctx.enqueue_function[kernel_fill_pfk_matrix](
        prov[].k_matrix_ptr, prov[].x_ptr, prov[].params_gpu, n, prov[].dim,
        grid_dim=(ceildiv(n, TILE), ceildiv(n, TILE)), block_dim=(TILE, TILE),
    )
    ctx.synchronize()


def impl_forward_matvec(
    provider_ptr: Int,
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    v_ptr: UnsafePointer[Float32, MutAnyOrigin],
    num_cols: Int,
) raises:
    var prov = _get_prov(provider_ptr)
    var ctx = prov[].ctx
    var n = prov[].n
    alias BX = 64
    alias BY = 4
    if prov[].is_materialized:
        ctx.enqueue_function[kernel_dense_matvec](
            out_ptr, prov[].k_matrix_ptr, v_ptr, n, num_cols, prov[].noise,
            grid_dim=(ceildiv(n, BX), ceildiv(num_cols, BY)), block_dim=(BX, BY),
        )
    else:
        ctx.enqueue_function[kernel_pfk_forward_matvec](
            out_ptr, prov[].x_ptr, v_ptr, prov[].params_gpu, n, prov[].dim, num_cols, prov[].noise,
            grid_dim=(ceildiv(n, BX), ceildiv(num_cols, BY)), block_dim=(BX, BY),
        )
    ctx.synchronize()


def impl_gradient_matvec(
    provider_ptr: Int,
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    v_ptr: UnsafePointer[Float32, MutAnyOrigin],
    num_cols: Int,
    param_index: Int,
    sync: Bool,
) raises:
    var prov = _get_prov(provider_ptr)
    alias BX = 64
    alias BY = 4
    prov[].ctx.enqueue_function[kernel_pfk_gradient_matvec](
        out_ptr, prov[].x_ptr, v_ptr, prov[].params_gpu, prov[].n, prov[].dim, num_cols, param_index,
        grid_dim=(ceildiv(prov[].n, BX), ceildiv(num_cols, BY)), block_dim=(BX, BY),
    )
    if sync:
        prov[].ctx.synchronize()


def impl_fused_gradient_matvec(
    provider_ptr: Int,
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    v_ptr: UnsafePointer[Float32, MutAnyOrigin],
    num_cols: Int,
) raises:
    var prov = _get_prov(provider_ptr)
    alias BX = 64
    alias BY = 4
    prov[].ctx.enqueue_function[kernel_pfk_fused_gradient_matvec](
        out_ptr, prov[].x_ptr, v_ptr, prov[].params_gpu, prov[].n, prov[].dim, num_cols,
        grid_dim=(ceildiv(prov[].n, BX), ceildiv(NPARAMS * num_cols, BY)), block_dim=(BX, BY),
    )
    prov[].ctx.synchronize()


def impl_fused_ls_os(
    provider_ptr: Int,
    t_out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    os_out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    v_ptr: UnsafePointer[Float32, MutAnyOrigin],
    num_cols: Int,
) raises:
    impl_gradient_matvec(provider_ptr, t_out_ptr, v_ptr, num_cols, 0, False)
    impl_gradient_matvec(provider_ptr, os_out_ptr, v_ptr, num_cols, 1, True)


def impl_fused_3p(
    provider_ptr: Int,
    p0_out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    p1_out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    p2_out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    v_ptr: UnsafePointer[Float32, MutAnyOrigin],
    num_cols: Int,
) raises:
    impl_fused_ls_os(provider_ptr, p0_out_ptr, p1_out_ptr, v_ptr, num_cols)


def impl_extract_diagonal(provider_ptr: Int, diag_ptr: UnsafePointer[Float32, MutAnyOrigin]) raises:
    var prov = _get_prov(provider_ptr)
    for i in range(prov[].n):
        diag_ptr[i] = prov[].params_host[1]


def impl_update_params(provider_ptr: Int, params_host_ptr: UnsafePointer[Float32, MutAnyOrigin]) raises:
    var prov = _get_prov(provider_ptr)
    for i in range(NPARAMS):
        prov[].params_host[i] = params_host_ptr[i]
    var h = prov[].ctx.enqueue_create_host_buffer[DType.float32](NPARAMS)
    for i in range(NPARAMS):
        h.unsafe_ptr()[i] = params_host_ptr[i]
    prov[].ctx.enqueue_copy(dst_buf=prov[].params_gpu_owner[], src_buf=h)
    prov[].ctx.synchronize()
    _ = h
    if prov[].is_materialized and prov[].materialization_mode == 1:
        _do_materialize(prov)


def impl_update_noise(provider_ptr: Int, noise: Float32):
    var prov = _get_prov(provider_ptr)
    prov[].noise = noise


def impl_get_noise(provider_ptr: Int) -> Float32:
    return _get_prov(provider_ptr)[].noise


def impl_get_noise_mode(provider_ptr: Int) -> Int:
    return 0


def impl_get_noise_vector_ptr(provider_ptr: Int) -> UnsafePointer[Float32, MutAnyOrigin]:
    return UnsafePointer[Float32, MutAnyOrigin].unsafe_dangling()


def impl_get_diagonal_value(provider_ptr: Int) -> Float32:
    return _get_prov(provider_ptr)[].params_host[1]


def impl_cross_matvec(
    provider_ptr: Int,
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    x_test_ptr: UnsafePointer[Float32, MutAnyOrigin],
    v_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n_test: Int,
    num_cols: Int,
) raises:
    var prov = _get_prov(provider_ptr)
    alias BX = 64
    alias BY = 4
    prov[].ctx.enqueue_function[kernel_pfk_cross_matvec](
        out_ptr, x_test_ptr, prov[].x_ptr, v_ptr, prov[].params_gpu,
        prov[].n, n_test, prov[].dim, num_cols,
        grid_dim=(ceildiv(n_test, BX), ceildiv(num_cols, BY)), block_dim=(BX, BY),
    )
    prov[].ctx.synchronize()


def impl_extract_diagonal_test(
    provider_ptr: Int,
    diag_ptr: UnsafePointer[Float32, MutAnyOrigin],
    x_test_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n_test: Int,
) raises:
    var outputscale = _get_prov(provider_ptr)[].params_host[1]
    for i in range(n_test):
        diag_ptr[i] = outputscale


def impl_fill_cross_covariance(
    provider_ptr: Int,
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    x_test_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n_test: Int,
) raises:
    var prov = _get_prov(provider_ptr)
    alias TILE = 16
    prov[].ctx.enqueue_function[kernel_pfk_fill_cross_covariance](
        out_ptr, x_test_ptr, prov[].x_ptr, prov[].params_gpu, n_test, prov[].n, prov[].dim,
        grid_dim=(ceildiv(n_test, TILE), ceildiv(prov[].n, TILE)), block_dim=(TILE, TILE),
    )
    prov[].ctx.synchronize()


def _noop_kron_fwd(provider_ptr: Int, out_ptr: UnsafePointer[Float32, MutAnyOrigin], v_ptr: UnsafePointer[Float32, MutAnyOrigin], B_ptr: UnsafePointer[Float32, MutAnyOrigin], noise_ptr: UnsafePointer[Float32, MutAnyOrigin], num_cols: Int, T: Int, outputscale: Float32) raises:
    pass


def _noop_kron_grad(provider_ptr: Int, out_ptr: UnsafePointer[Float32, MutAnyOrigin], v_ptr: UnsafePointer[Float32, MutAnyOrigin], B_ptr: UnsafePointer[Float32, MutAnyOrigin], num_cols: Int, T: Int, outputscale: Float32) raises:
    pass


def _noop_mixed_fwd(provider_ptr: Int, out_ptr: UnsafePointer[Float32, MutAnyOrigin], v_ptr: UnsafePointer[Float32, MutAnyOrigin], cat_indices: UnsafePointer[Int32, MutAnyOrigin], corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin], offsets_ptr: UnsafePointer[Int32, MutAnyOrigin], levels_ptr: UnsafePointer[Int32, MutAnyOrigin], num_cat_vars: Int, num_cols: Int, noise: Float32) raises:
    pass


def _noop_mixed_grad(provider_ptr: Int, out_ptr: UnsafePointer[Float32, MutAnyOrigin], v_ptr: UnsafePointer[Float32, MutAnyOrigin], cat_indices: UnsafePointer[Int32, MutAnyOrigin], corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin], offsets_ptr: UnsafePointer[Int32, MutAnyOrigin], levels_ptr: UnsafePointer[Int32, MutAnyOrigin], num_cat_vars: Int, num_cols: Int) raises:
    pass


def _noop_mixed_cross(provider_ptr: Int, out_ptr: UnsafePointer[Float32, MutAnyOrigin], x_test_ptr: UnsafePointer[Float32, MutAnyOrigin], v_ptr: UnsafePointer[Float32, MutAnyOrigin], cat_test: UnsafePointer[Int32, MutAnyOrigin], cat_train: UnsafePointer[Int32, MutAnyOrigin], corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin], offsets_ptr: UnsafePointer[Int32, MutAnyOrigin], levels_ptr: UnsafePointer[Int32, MutAnyOrigin], num_cat_vars: Int, n_test: Int, num_cols: Int) raises:
    pass


def _noop_mixed_diag(provider_ptr: Int, diag_ptr: UnsafePointer[Float32, MutAnyOrigin], cat_indices: UnsafePointer[Int32, MutAnyOrigin], corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin], offsets_ptr: UnsafePointer[Int32, MutAnyOrigin], levels_ptr: UnsafePointer[Int32, MutAnyOrigin], num_cat_vars: Int) raises:
    pass


def _noop_mixed_mat(provider_ptr: Int, cat_indices: UnsafePointer[Int32, MutAnyOrigin], corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin], offsets_ptr: UnsafePointer[Int32, MutAnyOrigin], levels_ptr: UnsafePointer[Int32, MutAnyOrigin], num_cat_vars: Int) raises:
    pass


alias FwdFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], Int) thin raises -> None
alias GradFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], Int, Int, Bool) thin raises -> None
alias FusedFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], Int) thin raises -> None
alias LsOsFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], Int) thin raises -> None
alias ThreePFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], Int) thin raises -> None
alias DiagFn = def(Int, UnsafePointer[Float32, MutAnyOrigin]) thin raises -> None
alias UpdPFn = def(Int, UnsafePointer[Float32, MutAnyOrigin]) thin raises -> None
alias UpdNFn = def(Int, Float32) thin -> None
alias GetFFn = def(Int) thin -> Float32
alias GetIntFn = def(Int) thin -> Int
alias GetPtrFn = def(Int) thin -> UnsafePointer[Float32, MutAnyOrigin]
alias CrossFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], Int, Int) thin raises -> None
alias DiagTestFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], Int) thin raises -> None
alias FillCrossFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], Int) thin raises -> None
alias KronFwdFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], Int, Int, Float32) thin raises -> None
alias KronGradFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], Int, Int, Float32) thin raises -> None
alias MixedFwdFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], Int, Int, Float32) thin raises -> None
alias MixedFusedGradFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], Int, Int) thin raises -> None
alias MixedCrossFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], Int, Int, Int) thin raises -> None
alias MixedDiagFn = def(Int, UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], Int) thin raises -> None
alias MixedMatFn = def(Int, UnsafePointer[Int32, MutAnyOrigin], UnsafePointer[Float32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], UnsafePointer[Int32, MutAnyOrigin], Int) thin raises -> None

def init_provider_python(py_self: PythonObject, args: PythonObject) raises -> PythonObject:
    if len(args) != 3:
        raise Error("PFK provider currently expects X, initial_params, and scalar initial_noise")
    var np = Python.import_module("numpy")
    var X_np = args[0].astype(np.float32)
    var params_np = args[1].astype(np.float32).flatten()
    var init_noise = Float32(Float64(py=args[2]))
    var n = Int(py=X_np.shape[0])
    var dim = Int(py=X_np.shape[1])
    if dim <= 0:
        raise Error("PFK descriptor_dim must be positive")
    if Int(py=params_np.shape[0]) != NPARAMS:
        raise Error("PFK provider expects exactly two parameters")

    var ctx = DeviceContext()
    var x_host = ctx.enqueue_create_host_buffer[DType.float32](n * dim)
    var X_flat = X_np.flatten()
    for i in range(n * dim):
        var val = Float32(Float64(py=X_flat[i]))
        if val < Float32(0.0):
            raise Error("PFK descriptors must be non-negative")
        x_host.unsafe_ptr()[i] = val
    var x_device = ctx.enqueue_create_buffer[DType.float32](n * dim)
    ctx.enqueue_copy(x_device, x_host)
    ctx.synchronize()

    var params_host = alloc[Float32](NPARAMS)
    var params_host_buf = ctx.enqueue_create_host_buffer[DType.float32](NPARAMS)
    for i in range(NPARAMS):
        var p = Float32(Float64(py=params_np[i]))
        if p <= Float32(0.0):
            raise Error("PFK parameters must be positive")
        params_host[i] = p
        params_host_buf.unsafe_ptr()[i] = p
    var params_gpu_buf = ctx.enqueue_create_buffer[DType.float32](NPARAMS)
    ctx.enqueue_copy(params_gpu_buf, params_host_buf)
    ctx.synchronize()

    var params_gpu_heap = alloc[DeviceBuffer[DType.float32]](1)
    params_gpu_heap.init_pointee_move(params_gpu_buf^)
    var x_heap = alloc[DeviceBuffer[DType.float32]](1)
    var x_ptr = x_device.unsafe_ptr()
    x_heap.init_pointee_move(x_device^)

    var prov_heap = alloc[JITProvider](1)
    prov_heap.init_pointee_move(JITProvider(
        ctx,
        params_host,
        params_gpu_heap,
        params_gpu_heap[].unsafe_ptr(),
        init_noise,
        n,
        dim,
        x_heap,
        x_ptr,
    ))
    var prov_addr = Int(prov_heap)

    var py = Python()
    var result = py.dict()
    result["provider_ptr"] = prov_addr
    result["n"] = n
    result["dim"] = dim
    result["num_gradient_params"] = NPARAMS
    result["supports_fused_gradient"] = True
    result["supports_fused_ls_os"] = False
    result["supports_fused_3param"] = False
    result["x_ptr"] = Int(x_ptr)
    result["is_ard"] = False
    result["materialization_mode"] = 0
    result["noise_mode"] = "scalar"
    result["has_observation_noise_vector"] = False
    result["pfk_route"] = "standalone_descriptor"
    result["pfk_formula"] = "exp(-t * (1 - BC))"

    var s1 = alloc[FwdFn](1); s1[] = impl_forward_matvec; result["forward_matvec"] = s1.bitcast[Int]()[]; s1.free()
    var s2 = alloc[GradFn](1); s2[] = impl_gradient_matvec; result["gradient_matvec"] = s2.bitcast[Int]()[]; s2.free()
    var s3 = alloc[FusedFn](1); s3[] = impl_fused_gradient_matvec; result["fused_gradient_matvec"] = s3.bitcast[Int]()[]; s3.free()
    var s4 = alloc[LsOsFn](1); s4[] = impl_fused_ls_os; result["fused_ls_os_gradient_matvec"] = s4.bitcast[Int]()[]; s4.free()
    var s5 = alloc[ThreePFn](1); s5[] = impl_fused_3p; result["fused_3param_gradient_matvec"] = s5.bitcast[Int]()[]; s5.free()
    var s6 = alloc[DiagFn](1); s6[] = impl_extract_diagonal; result["extract_diagonal"] = s6.bitcast[Int]()[]; s6.free()
    var s7 = alloc[UpdPFn](1); s7[] = impl_update_params; result["update_params"] = s7.bitcast[Int]()[]; s7.free()
    var s8 = alloc[UpdNFn](1); s8[] = impl_update_noise; result["update_noise"] = s8.bitcast[Int]()[]; s8.free()
    var s9 = alloc[GetFFn](1); s9[] = impl_get_noise; result["get_noise"] = s9.bitcast[Int]()[]; s9.free()
    var s9m = alloc[GetIntFn](1); s9m[] = impl_get_noise_mode; result["get_noise_mode"] = s9m.bitcast[Int]()[]; s9m.free()
    var s9v = alloc[GetPtrFn](1); s9v[] = impl_get_noise_vector_ptr; result["get_noise_vector_ptr"] = s9v.bitcast[Int]()[]; s9v.free()
    var s10 = alloc[GetFFn](1); s10[] = impl_get_diagonal_value; result["get_diagonal_value"] = s10.bitcast[Int]()[]; s10.free()
    var s11 = alloc[CrossFn](1); s11[] = impl_cross_matvec; result["cross_matvec"] = s11.bitcast[Int]()[]; s11.free()
    var s12 = alloc[DiagTestFn](1); s12[] = impl_extract_diagonal_test; result["extract_diagonal_test"] = s12.bitcast[Int]()[]; s12.free()
    var s13 = alloc[FillCrossFn](1); s13[] = impl_fill_cross_covariance; result["fill_cross_covariance"] = s13.bitcast[Int]()[]; s13.free()
    var s14 = alloc[KronFwdFn](1); s14[] = _noop_kron_fwd; result["kronecker_forward_matvec"] = s14.bitcast[Int]()[]; s14.free()
    var s15 = alloc[KronGradFn](1); s15[] = _noop_kron_grad; result["kronecker_gradient_matvec"] = s15.bitcast[Int]()[]; s15.free()
    var s16 = alloc[MixedFwdFn](1); s16[] = _noop_mixed_fwd; result["mixed_forward_matvec"] = s16.bitcast[Int]()[]; s16.free()
    var s17 = alloc[MixedFusedGradFn](1); s17[] = _noop_mixed_grad; result["mixed_fused_gradient_matvec"] = s17.bitcast[Int]()[]; s17.free()
    var s18 = alloc[MixedCrossFn](1); s18[] = _noop_mixed_cross; result["mixed_cross_matvec"] = s18.bitcast[Int]()[]; s18.free()
    var s19 = alloc[MixedDiagFn](1); s19[] = _noop_mixed_diag; result["mixed_extract_diagonal"] = s19.bitcast[Int]()[]; s19.free()
    var s20 = alloc[MixedMatFn](1); s20[] = _noop_mixed_mat; result["mixed_materialize"] = s20.bitcast[Int]()[]; s20.free()

    _ = x_host
    _ = params_host_buf
    return result


def materialize_python(py_self: PythonObject, args: PythonObject) raises -> PythonObject:
    var info = args[0]
    var prov = _get_prov(Int(py=info["provider_ptr"]))
    _do_materialize(prov)
    info["materialization_mode"] = 1
    return PythonObject(True)


def destroy_provider_python(py_self: PythonObject, args: PythonObject) raises -> PythonObject:
    var info = args[0]
    var provider_ptr = Int(py=info["provider_ptr"])
    if provider_ptr != 0:
        var prov = _get_prov(provider_ptr)
        prov[].ctx.synchronize()
        _destroy_provider(prov)
        info["provider_ptr"] = 0
        info["x_ptr"] = 0
        info["materialization_mode"] = 0
    return PythonObject(True)


@export
def PyInit_{module_name}() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("{module_name}")
        m.def_py_function[init_provider_python]("init_provider", docstring="Create an internal PFK provider")
        m.def_py_function[materialize_python]("materialize", docstring="Materialize the internal PFK train kernel")
        m.def_py_function[destroy_provider_python]("destroy_provider", docstring="Destroy an internal PFK provider")
        return m.finalize()
    except e:
        abort("Failed to init {module_name}: " + String(e))
'''
