"""Mixed single-output prediction helpers for the JIT engine."""

from std.gpu.host import DeviceContext, HostBuffer
from std.gpu import block_idx, thread_idx
from std.math import ceildiv, sqrt
from std.memory import UnsafePointer

from kernels.constants import float_dtype
from kernels.gradient_provider import ForwardProvider
from kernels.jit.erased_provider import (
    ExtractDiagFn,
    GetFloatFn,
    MixedCrossMatvecFn,
    MixedFwdMatvecFn,
    MixedMaterializeFn,
    UpdateNoiseFn,
    UpdateParamsFn,
)
from kernels.jit.jit_prediction import (
    PredictionResultJIT,
    PREDICT_EXACT,
    PREDICT_LOVE,
    PREDICT_MEAN_ONLY,
    choose_exact_prediction_block_cols,
    compute_lanczos_inv_root_jit,
    kernel_compute_mean_from_cross,
    kernel_love_variance,
)


def _mixed_prediction_sub_scalar[BLOCK: Int](
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    in_ptr: UnsafePointer[Float32, MutAnyOrigin],
    scalar: Float32,
    n: Int,
) -> None:
    var i = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    if i >= n:
        return
    out_ptr[i] = in_ptr[i] - scalar


def _mixed_prediction_fill_scalar[BLOCK: Int](
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    val: Float32,
    n: Int,
) -> None:
    var i = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    if i >= n:
        return
    out_ptr[i] = val


def _copy_cat_test_block_variable_major[BLOCK: Int](
    out_ptr: UnsafePointer[Int32, MutAnyOrigin],
    in_ptr: UnsafePointer[Int32, MutAnyOrigin],
    num_cat_vars: Int,
    full_n_test: Int,
    block_start: Int,
    block_cols: Int,
) -> None:
    var idx = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    var total = num_cat_vars * block_cols
    if idx >= total:
        return
    var var_idx = idx // block_cols
    var local_col = idx - var_idx * block_cols
    out_ptr[idx] = in_ptr[var_idx * full_n_test + block_start + local_col]


struct MixedJITPredictionAdapter(ForwardProvider, Copyable, Movable):
    """Forward-only mixed provider view for prediction-time solves."""

    var provider: MixedPredictionProvider
    var cat_indices_ptr: UnsafePointer[Int32, MutAnyOrigin]
    var corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin]
    var offsets_ptr: UnsafePointer[Int32, MutAnyOrigin]
    var levels_ptr: UnsafePointer[Int32, MutAnyOrigin]
    var num_cat_vars: Int

    def __init__(
        out self,
        var provider: MixedPredictionProvider,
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

    def __init__(out self, *, copy: Self):
        self.provider = copy.provider.copy()
        self.cat_indices_ptr = copy.cat_indices_ptr
        self.corr_flat_ptr = copy.corr_flat_ptr
        self.offsets_ptr = copy.offsets_ptr
        self.levels_ptr = copy.levels_ptr
        self.num_cat_vars = copy.num_cat_vars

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

    def get_n(self) -> Int:
        return self.provider.get_n()

    def get_ctx(self) -> DeviceContext:
        return self.provider.get_ctx()

    def get_noise(self) -> Float32:
        return self.provider.get_noise()

    def get_diagonal_value(self) -> Float32:
        return self.provider.get_diagonal_value()

    def extract_diagonal(
        self,
        diag_ptr: UnsafePointer[Float32, MutAnyOrigin],
    ) raises:
        self.provider.extract_diagonal(diag_ptr)

    def get_x_ptr(self) -> UnsafePointer[Float32, MutAnyOrigin]:
        return self.provider.get_x_ptr()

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


struct MixedPredictionProvider(Copyable, Movable):
    """Narrow fn-ptr provider for single-output mixed prediction."""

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

    def extract_diagonal(self, diag_ptr: UnsafePointer[Float32, MutAnyOrigin]) raises:
        self._ctx.synchronize()
        self._extract_diagonal(self.provider_ptr, diag_ptr)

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
            self.provider_ptr, out_ptr, v_ptr,
            cat_indices, corr_flat_ptr, offsets_ptr, levels_ptr,
            num_cat_vars, num_cols, noise,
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
            self.provider_ptr, out_ptr, x_test_ptr, v_ptr,
            cat_test, cat_indices, corr_flat_ptr, offsets_ptr, levels_ptr,
            num_cat_vars, n_test, num_cols,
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
            self.provider_ptr, cat_indices, corr_flat_ptr, offsets_ptr, levels_ptr, num_cat_vars,
        )


def build_mixed_cross_covariance_host_jit(
    adapter: MixedJITPredictionAdapter,
    ctx: DeviceContext,
    x_test_device_ptr: UnsafePointer[Float32, MutAnyOrigin],
    cat_test_device_ptr: UnsafePointer[Int32, MutAnyOrigin],
    n_train: Int,
    n_test: Int,
) raises -> HostBuffer[float_dtype]:
    """Build `K(X_train, X_test)` on host for exact mixed prediction."""
    var max_basis_cols = 16
    var basis_host = ctx.enqueue_create_host_buffer[float_dtype](
        max(n_train * max_basis_cols, 1)
    )
    var basis_device = ctx.enqueue_create_buffer[float_dtype](
        max(n_train * max_basis_cols, 1)
    )
    var cross_chunk_device = ctx.enqueue_create_buffer[float_dtype](
        max(n_test * max_basis_cols, 1)
    )
    var cross_chunk_host = ctx.enqueue_create_host_buffer[float_dtype](
        max(n_test * max_basis_cols, 1)
    )
    var K_cross_host = ctx.enqueue_create_host_buffer[float_dtype](
        max(n_train * n_test, 1)
    )

    var train_start = 0
    while train_start < n_train:
        var remaining = n_train - train_start
        var chunk_cols = 1
        if remaining >= 16:
            chunk_cols = 16
        elif remaining >= 11:
            chunk_cols = 11
        elif remaining >= 6:
            chunk_cols = 6

        var used = n_train * chunk_cols
        for i in range(used):
            basis_host.unsafe_ptr()[i] = Float32(0.0)
        for local_col in range(chunk_cols):
            basis_host.unsafe_ptr()[local_col * n_train + train_start + local_col] = Float32(1.0)

        ctx.enqueue_copy(dst_buf=basis_device, src_buf=basis_host)
        adapter.mixed_cross_matvec(
            cross_chunk_device.unsafe_ptr(),
            x_test_device_ptr,
            basis_device.unsafe_ptr(),
            cat_test_device_ptr,
            n_test,
            chunk_cols,
        )
        ctx.enqueue_copy(dst_buf=cross_chunk_host, src_buf=cross_chunk_device)
        ctx.synchronize()

        for local_col in range(chunk_cols):
            var train_idx = train_start + local_col
            for test_idx in range(n_test):
                K_cross_host.unsafe_ptr()[test_idx * n_train + train_idx] = cross_chunk_host.unsafe_ptr()[local_col * n_test + test_idx]

        train_start += chunk_cols

    _ = basis_host
    _ = basis_device
    _ = cross_chunk_device
    _ = cross_chunk_host
    return K_cross_host^


def solve_mixed_single_rhs_deterministic_host_jit(
    provider: MixedJITPredictionAdapter,
    ctx: DeviceContext,
    rhs_host_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n: Int,
    max_cg_iter: Int,
    cg_tol: Float32,
) raises -> HostBuffer[float_dtype]:
    """Solve the mixed prediction system with deterministic host reductions."""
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
        provider.forward_matvec(ap_device.unsafe_ptr(), p_device.unsafe_ptr(), 1)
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


def predict_mixed_jit_for_method[METHOD: Int](
    var provider: MixedPredictionProvider,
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
    x_test_dim: Int,
    noise: Float32,
    mean: Float32,
    max_cg_iter: Int = 100,
    cg_tol: Float32 = 1e-2,
    precond_rank: Int = 10,
    lanczos_rank: Int = 20,
    use_preconditioner: Bool = True,
    use_materialized: Bool = False,
) raises -> PredictionResultJIT:
    """Predict with a trained mixed GP."""
    var adapter = MixedJITPredictionAdapter(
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
    ctx.enqueue_function[_mixed_prediction_sub_scalar[BLK]](
        y_centered.unsafe_ptr(), y_device_ptr, mean, n_train,
        grid_dim=ceildiv(n_train, BLK), block_dim=BLK,
    )
    ctx.synchronize()

    var y_centered_host = ctx.enqueue_create_host_buffer[float_dtype](n_train)
    ctx.enqueue_copy(dst_buf=y_centered_host, src_buf=y_centered)
    ctx.synchronize()
    var alpha_h = solve_mixed_single_rhs_deterministic_host_jit(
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
    _ = y_centered_host

    var cross_alpha = ctx.enqueue_create_buffer[float_dtype](n_test)
    ctx.synchronize()
    adapter.mixed_cross_matvec(
        cross_alpha.unsafe_ptr(),
        x_test_device_ptr,
        alpha_device.unsafe_ptr(),
        cat_test_device_ptr,
        n_test,
        1,
    )
    var mean_device = ctx.enqueue_create_buffer[float_dtype](n_test)
    ctx.enqueue_function[kernel_compute_mean_from_cross[BLK]](
        mean_device.unsafe_ptr(), cross_alpha.unsafe_ptr(), mean, n_test,
        grid_dim=ceildiv(n_test, BLK), block_dim=BLK,
    )
    ctx.synchronize()
    _ = cross_alpha

    var has_variance = METHOD != PREDICT_MEAN_ONLY
    var var_device = ctx.enqueue_create_buffer[float_dtype](n_test)

    @parameter
    if METHOD == PREDICT_LOVE:
        var rank = lanczos_rank
        var inv_root_host = compute_lanczos_inv_root_jit(adapter, rank)
        var inv_root_device = ctx.enqueue_create_buffer[float_dtype](n_train * rank)
        ctx.enqueue_copy(dst_buf=inv_root_device, src_buf=inv_root_host)
        ctx.synchronize()

        var V = ctx.enqueue_create_buffer[float_dtype](rank * n_test)
        ctx.synchronize()
        adapter.mixed_cross_matvec(
            V.unsafe_ptr(),
            x_test_device_ptr,
            inv_root_device.unsafe_ptr(),
            cat_test_device_ptr,
            n_test,
            rank,
        )

        var diag_test = ctx.enqueue_create_buffer[float_dtype](n_test)
        ctx.synchronize()
        ctx.enqueue_function[_mixed_prediction_fill_scalar[BLK]](
            diag_test.unsafe_ptr(), adapter.provider.get_diagonal_value(), n_test,
            grid_dim=ceildiv(n_test, BLK), block_dim=BLK,
        )

        ctx.enqueue_function[kernel_love_variance[BLK]](
            var_device.unsafe_ptr(), V.unsafe_ptr(), diag_test.unsafe_ptr(),
            n_test, rank,
            grid_dim=ceildiv(n_test, BLK), block_dim=BLK,
        )
        ctx.synchronize()
        _ = inv_root_host
        _ = inv_root_device
        _ = V
        _ = diag_test

    elif METHOD == PREDICT_EXACT:
        var var_exact_host = ctx.enqueue_create_host_buffer[float_dtype](n_test)
        var diag_value = adapter.provider.get_diagonal_value()
        var block_cols = choose_exact_prediction_block_cols(n_test)
        var cat_block_device = ctx.enqueue_create_buffer[DType.int32](
            max(adapter.num_cat_vars * block_cols, 1)
        )
        var test_start = 0
        while test_start < n_test:
            var active_cols = block_cols
            if n_test - test_start < active_cols:
                active_cols = n_test - test_start

            ctx.enqueue_function[_copy_cat_test_block_variable_major[BLK]](
                cat_block_device.unsafe_ptr(),
                cat_test_device_ptr,
                adapter.num_cat_vars,
                n_test,
                test_start,
                active_cols,
                grid_dim=ceildiv(adapter.num_cat_vars * active_cols, BLK),
                block_dim=BLK,
            )
            ctx.synchronize()

            var Kch = build_mixed_cross_covariance_host_jit(
                adapter,
                ctx,
                ((x_test_device_ptr) + (test_start * x_test_dim)),
                cat_block_device.unsafe_ptr(),
                n_train,
                active_cols,
            )
            for j in range(active_cols):
                var solve_host = solve_mixed_single_rhs_deterministic_host_jit(
                    adapter,
                    ctx,
                    ((Kch.unsafe_ptr()) + (j * n_train)),
                    n_train,
                    max_cg_iter,
                    cg_tol,
                )
                var dot = Float32(0.0)
                for i in range(n_train):
                    dot += Kch.unsafe_ptr()[j * n_train + i] * solve_host.unsafe_ptr()[i]
                var variance = diag_value - dot
                if variance < Float32(1e-10):
                    variance = Float32(1e-10)
                var_exact_host.unsafe_ptr()[test_start + j] = variance
                _ = solve_host
            _ = Kch
            test_start += active_cols

        ctx.enqueue_copy(dst_buf=var_device, src_buf=var_exact_host)
        ctx.synchronize()
        _ = cat_block_device
        _ = var_exact_host

    var mean_host = ctx.enqueue_create_host_buffer[float_dtype](n_test)
    var var_host = ctx.enqueue_create_host_buffer[float_dtype](n_test)
    ctx.enqueue_copy(dst_buf=mean_host, src_buf=mean_device)
    if has_variance:
        ctx.enqueue_copy(dst_buf=var_host, src_buf=var_device)
    ctx.synchronize()

    _ = y_centered
    _ = alpha_device
    _ = alpha_h
    _ = mean_device
    _ = var_device

    return PredictionResultJIT(
        mean_host^,
        var_host^,
        n_test,
        has_variance,
        choose_exact_prediction_block_cols(n_test) if METHOD == PREDICT_EXACT else 0,
        2 if METHOD == PREDICT_EXACT else 0,
        0,
        False,
        0,
        0,
        0,
    )
