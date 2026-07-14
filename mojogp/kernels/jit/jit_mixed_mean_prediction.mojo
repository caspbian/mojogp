"""Mean-only mixed prediction helpers for split JIT engines."""

from std.gpu import block_idx, thread_idx
from std.gpu.host import DeviceContext, HostBuffer
from std.math import ceildiv, sqrt
from std.memory import UnsafePointer, alloc

from kernels.constants import float_dtype


comptime ExtractDiagFn = def(Int, UnsafePointer[Float32, MutAnyOrigin]) thin raises -> None
comptime UpdateParamsFn = def(Int, UnsafePointer[Float32, MutAnyOrigin]) thin raises -> None
comptime UpdateNoiseFn = def(Int, Float32) thin -> None
comptime GetFloatFn = def(Int) thin -> Float32
comptime XPtrFn = UnsafePointer[Float32, MutAnyOrigin]
comptime MixedFwdMatvecFn = def(
    Int,
    UnsafePointer[Float32, MutAnyOrigin],
    UnsafePointer[Float32, MutAnyOrigin],
    UnsafePointer[Int32, MutAnyOrigin],
    UnsafePointer[Float32, MutAnyOrigin],
    UnsafePointer[Int32, MutAnyOrigin],
    UnsafePointer[Int32, MutAnyOrigin],
    Int,
    Int,
    Float32,
) thin raises -> None
comptime MixedCrossMatvecFn = def(
    Int,
    UnsafePointer[Float32, MutAnyOrigin],
    UnsafePointer[Float32, MutAnyOrigin],
    UnsafePointer[Float32, MutAnyOrigin],
    UnsafePointer[Int32, MutAnyOrigin],
    UnsafePointer[Int32, MutAnyOrigin],
    UnsafePointer[Float32, MutAnyOrigin],
    UnsafePointer[Int32, MutAnyOrigin],
    UnsafePointer[Int32, MutAnyOrigin],
    Int,
    Int,
    Int,
) thin raises -> None
comptime MixedMaterializeFn = def(
    Int,
    UnsafePointer[Int32, MutAnyOrigin],
    UnsafePointer[Float32, MutAnyOrigin],
    UnsafePointer[Int32, MutAnyOrigin],
    UnsafePointer[Int32, MutAnyOrigin],
    Int,
) thin raises -> None


@always_inline
def _cvt_mixed_mean_diag(addr: Int) -> ExtractDiagFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[ExtractDiagFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_mean_upd(addr: Int) -> UpdateParamsFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[UpdateParamsFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_mean_unoise(addr: Int) -> UpdateNoiseFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[UpdateNoiseFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_mean_getf(addr: Int) -> GetFloatFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[GetFloatFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_mean_xptr(addr: Int) -> XPtrFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[XPtrFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_mean_fwd(addr: Int) -> MixedFwdMatvecFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[MixedFwdMatvecFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_mean_cross(addr: Int) -> MixedCrossMatvecFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[MixedCrossMatvecFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_mean_mat(addr: Int) -> MixedMaterializeFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[MixedMaterializeFn]()[]
    s.free()
    return r


def _mixed_mean_sub_scalar[BLOCK: Int](
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    in_ptr: UnsafePointer[Float32, MutAnyOrigin],
    scalar: Float32,
    n: Int,
) -> None:
    var i = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    if i >= n:
        return
    out_ptr[i] = in_ptr[i] - scalar


def _mixed_mean_add_scalar[BLOCK: Int](
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    in_ptr: UnsafePointer[Float32, MutAnyOrigin],
    scalar: Float32,
    n: Int,
) -> None:
    var i = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    if i >= n:
        return
    out_ptr[i] = in_ptr[i] + scalar


struct MixedMeanPredictionProvider(Copyable, Movable):
    """Narrow fn-ptr provider for mean-only mixed prediction."""

    var provider_ptr: Int
    var _ctx: DeviceContext
    var _n: Int
    var _x_ptr: UnsafePointer[Float32, MutAnyOrigin]
    var _extract_diagonal: ExtractDiagFn
    var _update_params: UpdateParamsFn
    var _update_noise: UpdateNoiseFn
    var _get_noise: GetFloatFn
    var _get_diagonal_value: GetFloatFn
    var _mixed_forward_matvec: MixedFwdMatvecFn
    var _mixed_cross_matvec: MixedCrossMatvecFn
    var _mixed_materialize: MixedMaterializeFn

    def __init__(
        out self,
        provider_ptr: Int,
        ctx: DeviceContext,
        n: Int,
        x_ptr: UnsafePointer[Float32, MutAnyOrigin],
        extract_diagonal: ExtractDiagFn,
        update_params: UpdateParamsFn,
        update_noise: UpdateNoiseFn,
        get_noise: GetFloatFn,
        get_diagonal_value: GetFloatFn,
        mixed_forward_matvec: MixedFwdMatvecFn,
        mixed_cross_matvec: MixedCrossMatvecFn,
        mixed_materialize: MixedMaterializeFn,
    ):
        self.provider_ptr = provider_ptr
        self._ctx = ctx
        self._n = n
        self._x_ptr = x_ptr
        self._extract_diagonal = extract_diagonal
        self._update_params = update_params
        self._update_noise = update_noise
        self._get_noise = get_noise
        self._get_diagonal_value = get_diagonal_value
        self._mixed_forward_matvec = mixed_forward_matvec
        self._mixed_cross_matvec = mixed_cross_matvec
        self._mixed_materialize = mixed_materialize

    def __init__(out self, *, copy: Self):
        self.provider_ptr = copy.provider_ptr
        self._ctx = copy._ctx
        self._n = copy._n
        self._x_ptr = copy._x_ptr
        self._extract_diagonal = copy._extract_diagonal
        self._update_params = copy._update_params
        self._update_noise = copy._update_noise
        self._get_noise = copy._get_noise
        self._get_diagonal_value = copy._get_diagonal_value
        self._mixed_forward_matvec = copy._mixed_forward_matvec
        self._mixed_cross_matvec = copy._mixed_cross_matvec
        self._mixed_materialize = copy._mixed_materialize

    def __init__(out self, *, deinit move: Self):
        self.provider_ptr = move.provider_ptr
        self._ctx = move._ctx
        self._n = move._n
        self._x_ptr = move._x_ptr
        self._extract_diagonal = move._extract_diagonal
        self._update_params = move._update_params
        self._update_noise = move._update_noise
        self._get_noise = move._get_noise
        self._get_diagonal_value = move._get_diagonal_value
        self._mixed_forward_matvec = move._mixed_forward_matvec
        self._mixed_cross_matvec = move._mixed_cross_matvec
        self._mixed_materialize = move._mixed_materialize

    def update_params(mut self, params_host_ptr: UnsafePointer[Float32, MutAnyOrigin]) raises:
        self._update_params(self.provider_ptr, params_host_ptr)

    def update_noise(mut self, noise: Float32):
        self._update_noise(self.provider_ptr, noise)

    def get_n(self) -> Int:
        return self._n

    def get_ctx(self) -> DeviceContext:
        return self._ctx

    def get_noise(self) -> Float32:
        return self._get_noise(self.provider_ptr)

    def get_diagonal_value(self) -> Float32:
        return self._get_diagonal_value(self.provider_ptr)

    def get_x_ptr(self) -> UnsafePointer[Float32, MutAnyOrigin]:
        return self._x_ptr

    def mixed_forward_matvec(
        self,
        out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        v_ptr: UnsafePointer[Float32, MutAnyOrigin],
        cat_indices: UnsafePointer[Int32, MutAnyOrigin],
        corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin],
        offsets_ptr: UnsafePointer[Int32, MutAnyOrigin],
        levels_ptr: UnsafePointer[Int32, MutAnyOrigin],
        num_cat_vars: Int,
        num_cols: Int,
        noise: Float32,
    ) raises:
        self._ctx.synchronize()
        self._mixed_forward_matvec(
            self.provider_ptr,
            out_ptr,
            v_ptr,
            cat_indices,
            corr_flat_ptr,
            offsets_ptr,
            levels_ptr,
            num_cat_vars,
            num_cols,
            noise,
        )

    def mixed_cross_matvec(
        self,
        out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        x_test_ptr: UnsafePointer[Float32, MutAnyOrigin],
        v_ptr: UnsafePointer[Float32, MutAnyOrigin],
        cat_test: UnsafePointer[Int32, MutAnyOrigin],
        cat_indices: UnsafePointer[Int32, MutAnyOrigin],
        corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin],
        offsets_ptr: UnsafePointer[Int32, MutAnyOrigin],
        levels_ptr: UnsafePointer[Int32, MutAnyOrigin],
        num_cat_vars: Int,
        n_test: Int,
        num_cols: Int,
    ) raises:
        self._ctx.synchronize()
        self._mixed_cross_matvec(
            self.provider_ptr,
            out_ptr,
            x_test_ptr,
            v_ptr,
            cat_test,
            cat_indices,
            corr_flat_ptr,
            offsets_ptr,
            levels_ptr,
            num_cat_vars,
            n_test,
            num_cols,
        )

    def mixed_materialize(
        self,
        cat_indices: UnsafePointer[Int32, MutAnyOrigin],
        corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin],
        offsets_ptr: UnsafePointer[Int32, MutAnyOrigin],
        levels_ptr: UnsafePointer[Int32, MutAnyOrigin],
        num_cat_vars: Int,
    ) raises:
        self._ctx.synchronize()
        self._mixed_materialize(
            self.provider_ptr,
            cat_indices,
            corr_flat_ptr,
            offsets_ptr,
            levels_ptr,
            num_cat_vars,
        )


struct MixedMeanPredictionAdapter(Movable):
    """Owns categorical buffers while forwarding mixed prediction matvecs."""

    var provider: MixedMeanPredictionProvider
    var cat_indices_ptr: UnsafePointer[Int32, MutAnyOrigin]
    var corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin]
    var offsets_ptr: UnsafePointer[Int32, MutAnyOrigin]
    var levels_ptr: UnsafePointer[Int32, MutAnyOrigin]
    var num_cat_vars: Int

    def __init__(
        out self,
        var provider: MixedMeanPredictionProvider,
        cat_indices_ptr: UnsafePointer[Int32, MutAnyOrigin],
        corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin],
        offsets_ptr: UnsafePointer[Int32, MutAnyOrigin],
        levels_ptr: UnsafePointer[Int32, MutAnyOrigin],
        num_cat_vars: Int,
    ):
        self.provider = provider^
        self.cat_indices_ptr = cat_indices_ptr
        self.corr_flat_ptr = corr_flat_ptr
        self.offsets_ptr = offsets_ptr
        self.levels_ptr = levels_ptr
        self.num_cat_vars = num_cat_vars

    def __init__(out self, *, deinit move: Self):
        self.provider = move.provider^
        self.cat_indices_ptr = move.cat_indices_ptr
        self.corr_flat_ptr = move.corr_flat_ptr
        self.offsets_ptr = move.offsets_ptr
        self.levels_ptr = move.levels_ptr
        self.num_cat_vars = move.num_cat_vars

    def forward_matvec(
        self,
        out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        v_ptr: UnsafePointer[Float32, MutAnyOrigin],
        num_cols: Int,
    ) raises:
        self.provider.mixed_forward_matvec(
            out_ptr,
            v_ptr,
            self.cat_indices_ptr,
            self.corr_flat_ptr,
            self.offsets_ptr,
            self.levels_ptr,
            self.num_cat_vars,
            num_cols,
            self.provider.get_noise(),
        )

    def refresh_materialization(mut self) raises:
        self.provider.mixed_materialize(
            self.cat_indices_ptr,
            self.corr_flat_ptr,
            self.offsets_ptr,
            self.levels_ptr,
            self.num_cat_vars,
        )

    def mixed_cross_matvec(
        self,
        out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        x_test_ptr: UnsafePointer[Float32, MutAnyOrigin],
        v_ptr: UnsafePointer[Float32, MutAnyOrigin],
        cat_test_ptr: UnsafePointer[Int32, MutAnyOrigin],
        n_test: Int,
        num_cols: Int,
    ) raises:
        self.provider.mixed_cross_matvec(
            out_ptr,
            x_test_ptr,
            v_ptr,
            cat_test_ptr,
            self.cat_indices_ptr,
            self.corr_flat_ptr,
            self.offsets_ptr,
            self.levels_ptr,
            self.num_cat_vars,
            n_test,
            num_cols,
        )


@no_inline
def solve_mixed_mean_single_rhs_host_jit(
    adapter: MixedMeanPredictionAdapter,
    ctx: DeviceContext,
    rhs_host_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n: Int,
    max_cg_iter: Int,
    cg_tol: Float32,
) raises -> HostBuffer[float_dtype]:
    """Solve the mean prediction system with deterministic host reductions."""
    var x_host = ctx.enqueue_create_host_buffer[float_dtype](n)
    var r_host = ctx.enqueue_create_host_buffer[float_dtype](n)
    var p_host = ctx.enqueue_create_host_buffer[float_dtype](n)
    var ap_host = ctx.enqueue_create_host_buffer[float_dtype](n)
    var p_device = ctx.enqueue_create_buffer[float_dtype](n)
    var ap_device = ctx.enqueue_create_buffer[float_dtype](n)

    var rr_old = Float32(0.0)
    for i in range(n):
        var rhs_i = rhs_host_ptr[i]
        x_host[i] = Float32(0.0)
        r_host[i] = rhs_i
        p_host[i] = rhs_i
        rr_old += rhs_i * rhs_i

    var initial_residual_norm = sqrt(rr_old)
    if initial_residual_norm < Float32(1e-20):
        initial_residual_norm = Float32(1.0)

    for _iter in range(max_cg_iter):
        ctx.enqueue_copy(p_device, p_host)
        adapter.forward_matvec(ap_device.unsafe_ptr(), p_device.unsafe_ptr(), 1)
        ctx.enqueue_copy(ap_host, ap_device)
        ctx.synchronize()

        var pAp = Float32(0.0)
        for i in range(n):
            pAp += p_host[i] * ap_host[i]

        if pAp != pAp or pAp < Float32(1e-10):
            break

        var alpha = rr_old / pAp
        if alpha != alpha:
            break

        var rr_new = Float32(0.0)
        for i in range(n):
            x_host[i] += alpha * p_host[i]
            r_host[i] -= alpha * ap_host[i]
            rr_new += r_host[i] * r_host[i]

        var residual_norm = sqrt(rr_new)
        if residual_norm / initial_residual_norm < cg_tol:
            break

        var beta = Float32(0.0)
        if rr_old >= Float32(1e-20):
            beta = rr_new / (rr_old + Float32(1e-20))
            if beta < Float32(0.0) or beta != beta:
                beta = Float32(0.0)

        for i in range(n):
            p_host[i] = r_host[i] + beta * p_host[i]
        rr_old = rr_new

    _ = r_host
    _ = p_host
    _ = ap_host
    _ = p_device
    _ = ap_device
    return x_host^


@no_inline
def predict_mixed_mean_jit(
    var provider: MixedMeanPredictionProvider,
    cat_indices_ptr: UnsafePointer[Int32, MutAnyOrigin],
    corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin],
    offsets_ptr: UnsafePointer[Int32, MutAnyOrigin],
    levels_ptr: UnsafePointer[Int32, MutAnyOrigin],
    num_cat_vars: Int,
    ctx: DeviceContext,
    y_device_ptr: UnsafePointer[Float32, MutAnyOrigin],
    x_test_device_ptr: UnsafePointer[Float32, MutAnyOrigin],
    cat_test_device_ptr: UnsafePointer[Int32, MutAnyOrigin],
    n_train: Int,
    n_test: Int,
    noise: Float32,
    mean: Float32,
    max_cg_iter: Int,
    cg_tol: Float32,
    use_materialized: Bool,
) raises -> HostBuffer[float_dtype]:
    """Predict only the mean for a trained mixed GP."""
    var adapter = MixedMeanPredictionAdapter(
        provider^,
        cat_indices_ptr,
        corr_flat_ptr,
        offsets_ptr,
        levels_ptr,
        num_cat_vars,
    )
    if use_materialized:
        adapter.refresh_materialization()

    comptime BLK = 256
    var y_centered = ctx.enqueue_create_buffer[float_dtype](n_train)
    ctx.enqueue_function[_mixed_mean_sub_scalar[BLK]](
        y_centered.unsafe_ptr(),
        y_device_ptr,
        mean,
        n_train,
        grid_dim=ceildiv(n_train, BLK),
        block_dim=BLK,
    )
    ctx.synchronize()

    var y_centered_host = ctx.enqueue_create_host_buffer[float_dtype](n_train)
    ctx.enqueue_copy(dst_buf=y_centered_host, src_buf=y_centered)
    ctx.synchronize()
    var alpha_h = solve_mixed_mean_single_rhs_host_jit(
        adapter,
        ctx,
        y_centered_host.unsafe_ptr(),
        n_train,
        max_cg_iter,
        cg_tol,
    )
    var alpha_device = ctx.enqueue_create_buffer[float_dtype](n_train)
    ctx.enqueue_copy(dst_buf=alpha_device, src_buf=alpha_h)
    ctx.synchronize()

    var cross_alpha = ctx.enqueue_create_buffer[float_dtype](n_test)
    adapter.mixed_cross_matvec(
        cross_alpha.unsafe_ptr(),
        x_test_device_ptr,
        alpha_device.unsafe_ptr(),
        cat_test_device_ptr,
        n_test,
        1,
    )

    var mean_device = ctx.enqueue_create_buffer[float_dtype](n_test)
    ctx.enqueue_function[_mixed_mean_add_scalar[BLK]](
        mean_device.unsafe_ptr(),
        cross_alpha.unsafe_ptr(),
        mean,
        n_test,
        grid_dim=ceildiv(n_test, BLK),
        block_dim=BLK,
    )
    ctx.synchronize()

    var mean_host = ctx.enqueue_create_host_buffer[float_dtype](n_test)
    ctx.enqueue_copy(dst_buf=mean_host, src_buf=mean_device)
    ctx.synchronize()

    _ = y_centered
    _ = y_centered_host
    _ = alpha_h
    _ = alpha_device
    _ = cross_alpha
    _ = mean_device
    _ = noise
    return mean_host^
