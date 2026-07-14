"""Mixed (continuous x categorical) GP training.

JIT path implementation following the JIT Path Isolation Policy:
- New code only; no modifications to AOT traits or functions.
- MixedJITGradientAdapter implements JITGradientProvider by routing
  forward/gradient matvecs through the mixed GPU kernels.
- Cat params updated via split Adam outside BBMM using post-BBMM probes.

Architecture:
    forward_matvec     -> provider.mixed_forward_matvec (GPU kernel)
    fused_gradient     -> provider.mixed_fused_gradient_matvec (cont grads)
    cat grad (inline)  -> mixed_forward_matvec with gradient correlations,
                         dot(probe_solutions_s, dK_k @ Z_s) computed on host

Cat gradient formula (NLL):
    dNLL/dtheta_k = -0.5 * alpha^T dK_k alpha + (0.5/S) sum_s (K^-1 Z_s)^T dK_k Z_s
"""

from std.gpu.host import DeviceContext, DeviceBuffer, HostBuffer
from std.memory import UnsafePointer
from std.math import sqrt, ceildiv
from std.time import perf_counter_ns
from std.python import PythonObject
from std.gpu import block_dim, block_idx, thread_idx

from kernels.bbmm_types import UnifiedBBMMResult
from kernels.combined_inv_quad_logdet import CGBufferPool, bbmm_with_precond
from kernels.pivoted_cholesky import build_pivoted_cholesky_precond_unified
from kernels.training_types import AdamStateGeneric
from kernels.training_utils import (
    adam_update_state_inplace,
    adam_update_state_inplace_custom,
    adam_update_params,
    compute_cosine_lr,
    clip_gradient,
    pow_float32,
)
from kernels.utils import softplus, inv_softplus
from kernels.cg_solver import kernel_sum_reduce
from kernels.constants import float_dtype
from kernels.categorical_state import CategoricalCorrelationState
from kernels.jit.jit_training import JITGradientProvider
from kernels.jit.jit_categorical_params import (
    cat_chain_derivative_for_param,
    write_constrained_cat_params,
)
from kernels.jit.jit_progress import emit_progress_event, progress_interval_should_emit
from kernels.jit.jit_mixed_training_provider import MixedTrainingProvider


# =============================================================================
# GPU helper: subtract scalar (private to this module)
# =============================================================================

def _mixed_sub_scalar[BLOCK: Int](
    out_ptr: UnsafePointer[Float32, MutAnyOrigin],
    in_ptr: UnsafePointer[Float32, MutAnyOrigin],
    scalar: Float32,
    n: Int,
) -> None:
    var i = Int(block_idx.x) * BLOCK + Int(thread_idx.x)
    if i >= n:
        return
    out_ptr[i] = in_ptr[i] - scalar


# =============================================================================
# MixedTrainingResult
# =============================================================================

struct MixedTrainingResult(Movable):
    """Training result for mixed continuous x categorical GP."""

    var final_params: List[Float32]   # Trained continuous kernel params (constrained)
    var noise: Float32
    var mean: Float32
    var final_nll: Float32
    var iterations: Int
    var converged: Bool
    var num_cont_params: Int
    var cat_params: List[Float32]     # Trained categorical params (unconstrained)
    var total_cat_params: Int
    var iter_times_ns: List[Int]
    var nll_history: List[Float32]  # NLL value at each iteration
    var cg_iterations_history: List[Int]  # Realized CG iterations per optimizer step

    def __init__(
        out self,
        var final_params: List[Float32],
        noise: Float32,
        mean: Float32,
        final_nll: Float32,
        iterations: Int,
        converged: Bool,
        num_cont_params: Int,
        var cat_params: List[Float32],
        total_cat_params: Int,
        var iter_times_ns: List[Int],
        var nll_history: List[Float32] = List[Float32](),
        var cg_iterations_history: List[Int] = List[Int](),
    ):
        self.final_params = final_params^
        self.noise = noise
        self.mean = mean
        self.final_nll = final_nll
        self.iterations = iterations
        self.converged = converged
        self.num_cont_params = num_cont_params
        self.cat_params = cat_params^
        self.total_cat_params = total_cat_params
        self.iter_times_ns = iter_times_ns^
        self.nll_history = nll_history^
        self.cg_iterations_history = cg_iterations_history^

    def __init__(out self, *, deinit move: Self):
        self.final_params = move.final_params^
        self.noise = move.noise
        self.mean = move.mean
        self.final_nll = move.final_nll
        self.iterations = move.iterations
        self.converged = move.converged
        self.num_cont_params = move.num_cont_params
        self.cat_params = move.cat_params^
        self.total_cat_params = move.total_cat_params
        self.iter_times_ns = move.iter_times_ns^
        self.nll_history = move.nll_history^
        self.cg_iterations_history = move.cg_iterations_history^


# =============================================================================
# MixedJITGradientAdapter
# =============================================================================

struct MixedJITGradientAdapter(JITGradientProvider, Movable):
    """JITGradientProvider for mixed continuous x categorical kernels.

    Owns MixedTrainingProvider (continuous fn ptrs) and stores raw categorical
    GPU buffer pointers owned by the training loop's CategoricalCorrelationState.

    num_gradient_params() returns num_cont_params only. Categorical params are
    updated separately outside BBMM via inline cat gradient computation in
    train_mixed_jit.

    forward_matvec   -> mixed_forward_matvec  (K_cont x prod R_cv + noise*I) @ v
    fused_gradient   -> mixed_fused_gradient  (dK_cont/dtheta_k x prod R_cv) @ v
    extract_diagonal -> provider.extract_diagonal (K_cont diag + noise; valid
                        for stationary kernels since R_cv(c_i, c_i) = 1)
    """

    var provider: MixedTrainingProvider
    var cat_indices_ptr: UnsafePointer[Int32, MutAnyOrigin]
    var corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin]
    var offsets_ptr: UnsafePointer[Int32, MutAnyOrigin]
    var levels_ptr: UnsafePointer[Int32, MutAnyOrigin]
    var num_cat_vars: Int
    var num_cont_params: Int

    def __init__(
        out self,
        var provider: MixedTrainingProvider,
        cat_state: CategoricalCorrelationState,
        num_cont_params: Int,
    ):
        self.provider = provider^
        self.cat_indices_ptr = cat_state.get_c_device_ptr()
        self.corr_flat_ptr = cat_state.get_corr_flat_device_ptr()
        self.offsets_ptr = cat_state.get_offsets_device_ptr()
        self.levels_ptr = cat_state.get_levels_device_ptr()
        self.num_cat_vars = cat_state.num_cat_vars
        self.num_cont_params = num_cont_params

    def __init__(out self, *, deinit move: Self):
        self.provider = move.provider^
        self.cat_indices_ptr = move.cat_indices_ptr
        self.corr_flat_ptr = move.corr_flat_ptr
        self.offsets_ptr = move.offsets_ptr
        self.levels_ptr = move.levels_ptr
        self.num_cat_vars = move.num_cat_vars
        self.num_cont_params = move.num_cont_params

    # --- ForwardProvider ---

    def forward_matvec(
        self,
        out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        v_ptr: UnsafePointer[Float32, MutAnyOrigin],
        num_cols: Int,
    ) raises:
        self.provider.mixed_forward_matvec(
            out_ptr, v_ptr,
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
        # R_cv(c_i, c_i) = 1 for all correlation matrices, so
        # K_mixed(x_i, x_i) = K_cont(x_i, x_i). Delegate to cont provider.
        self.provider.extract_diagonal(diag_ptr)

    def get_x_ptr(self) -> UnsafePointer[Float32, MutAnyOrigin]:
        return self.provider.get_x_ptr()

    # --- GradientProvider ---

    def gradient_matvec(
        self,
        out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        v_ptr: UnsafePointer[Float32, MutAnyOrigin],
        num_cols: Int,
        param_index: Int,
        sync: Bool = True,
    ) raises:
        pass  # Not used: supports_fused_gradient() = True

    def num_gradient_params(self) -> Int:
        return self.num_cont_params

    def supports_fused_gradient(self) -> Bool:
        return True

    def fused_gradient_matvec(
        self,
        out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        v_ptr: UnsafePointer[Float32, MutAnyOrigin],
        num_cols: Int,
    ) raises:
        self.provider.mixed_fused_gradient_matvec(
            out_ptr, v_ptr,
            self.cat_indices_ptr,
            self.corr_flat_ptr,
            self.offsets_ptr,
            self.levels_ptr,
            self.num_cat_vars,
            num_cols,
        )

    def supports_fused_ls_os(self) -> Bool:
        return False

    def supports_fused_3param(self) -> Bool:
        return False

    def fused_ls_os_gradient_matvec(
        self,
        ls_out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        os_out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        v_ptr: UnsafePointer[Float32, MutAnyOrigin],
        num_cols: Int,
    ) raises:
        pass

    def fused_3param_gradient_matvec(
        self,
        ls_out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        p1_out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        os_out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        v_ptr: UnsafePointer[Float32, MutAnyOrigin],
        num_cols: Int,
    ) raises:
        pass

    # --- JITGradientProvider ---

    def update_params(
        mut self,
        params_host_ptr: UnsafePointer[Float32, MutAnyOrigin],
    ) raises:
        self.provider.update_params(params_host_ptr)

    def update_noise(mut self, noise: Float32):
        self.provider.update_noise(noise)

    def get_noise_mode(self) -> Int:
        return self.provider.get_noise_mode()

    def get_noise_vector_ptr(self) -> UnsafePointer[Float32, MutAnyOrigin]:
        return self.provider.get_noise_vector_ptr()

    def refresh_materialization(mut self) raises:
        self.provider.mixed_materialize(
            self.cat_indices_ptr,
            self.corr_flat_ptr,
            self.offsets_ptr,
            self.levels_ptr,
            self.num_cat_vars,
        )


# =============================================================================
# train_mixed_jit
# =============================================================================


@no_inline
def _update_mixed_categorical_params(
    adapter: MixedJITGradientAdapter,
    mut cat_state: CategoricalCorrelationState,
    mut adam_cat: AdamStateGeneric,
    mut raw_cat: List[Float32],
    cat_params_host: HostBuffer[float_dtype],
    all_grad_corr_host: HostBuffer[float_dtype],
    all_grad_corr_device: DeviceBuffer[float_dtype],
    out_alpha_device: DeviceBuffer[float_dtype],
    out_probes_device: DeviceBuffer[float_dtype],
    out_alpha_host: HostBuffer[float_dtype],
    out_probes_host: HostBuffer[float_dtype],
    alpha_host_buf: HostBuffer[float_dtype],
    probe_sol_host_buf: HostBuffer[float_dtype],
    probes_host_buf: HostBuffer[float_dtype],
    result: UnifiedBBMMResult,
    probes_device: DeviceBuffer[float_dtype],
    total_cat_params: Int,
    corr_stride: Int,
    n: Int,
    num_probes: Int,
    effective_lr: Float32,
) raises:
    var ctx = adapter.get_ctx()

    cat_state.compute_all_gradient_correlations(
        all_grad_corr_host, cat_params_host.unsafe_ptr()
    )
    ctx.enqueue_copy(dst_buf=all_grad_corr_device, src_buf=all_grad_corr_host)
    ctx.synchronize()

    # Copy alpha and probes to host once per iteration for categorical dots.
    ctx.enqueue_copy(dst_buf=alpha_host_buf, src_buf=result.solution)
    ctx.enqueue_copy(dst_buf=probe_sol_host_buf, src_buf=result.probe_solutions)
    ctx.enqueue_copy(dst_buf=probes_host_buf, src_buf=probes_device)
    ctx.synchronize()

    var inv_S = Float32(1.0) / Float32(num_probes)
    var cat_grads = List[Float32]()

    for k in range(total_cat_params):
        var dR_k = all_grad_corr_device.unsafe_ptr() + k * corr_stride

        adapter.provider.mixed_forward_matvec(
            out_alpha_device.unsafe_ptr(),
            result.solution.unsafe_ptr(),
            cat_state.get_c_device_ptr(),
            dR_k,
            cat_state.get_offsets_device_ptr(),
            cat_state.get_levels_device_ptr(),
            cat_state.num_cat_vars,
            1,
            Float32(0.0),
        )
        ctx.enqueue_copy(dst_buf=out_alpha_host, src_buf=out_alpha_device)
        ctx.synchronize()

        var dot_alpha = Float32(0.0)
        for i in range(n):
            dot_alpha += alpha_host_buf[i] * out_alpha_host[i]

        adapter.provider.mixed_forward_matvec(
            out_probes_device.unsafe_ptr(),
            probes_device.unsafe_ptr(),
            cat_state.get_c_device_ptr(),
            dR_k,
            cat_state.get_offsets_device_ptr(),
            cat_state.get_levels_device_ptr(),
            cat_state.num_cat_vars,
            num_probes,
            Float32(0.0),
        )
        ctx.enqueue_copy(dst_buf=out_probes_host, src_buf=out_probes_device)
        ctx.synchronize()

        var trace_term = Float32(0.0)
        for s in range(num_probes):
            var ds = Float32(0.0)
            for i in range(n):
                ds += probe_sol_host_buf[s * n + i] * out_probes_host[s * n + i]
            trace_term += ds

        cat_grads.append(clip_gradient(
            Float32(-0.5) * dot_alpha + Float32(0.5) * inv_S * trace_term
        ))

    var chain_derivs = List[Float32]()
    for k in range(total_cat_params):
        chain_derivs.append(cat_chain_derivative_for_param(cat_state, raw_cat, k))
    adam_cat = adam_update_state_inplace_custom(
        adam_cat^, cat_grads, raw_cat, chain_derivs, effective_lr
    )
    raw_cat = adam_update_params(adam_cat, cat_grads, raw_cat, effective_lr)

    _ = probes_host_buf


@no_inline
def train_mixed_jit(
    var provider: MixedTrainingProvider,
    mut cat_state: CategoricalCorrelationState,
    ctx: DeviceContext,
    y_host_ptr: UnsafePointer[Float32, MutAnyOrigin],
    n: Int,
    num_cont_params: Int,
    initial_cont_params_ptr: UnsafePointer[Float32, MutAnyOrigin],
    initial_noise: Float32,
    initial_cat_params_ptr: UnsafePointer[Float32, MutAnyOrigin],
    total_cat_params: Int,
    max_iterations: Int = 100,
    learning_rate: Float32 = 0.01,
    num_probes: Int = 10,
    max_cg_iter: Int = 100,
    cg_tol: Float32 = 1e-2,
    precond_rank: Int = 10,
    precond_method: Int = 0,
    enable_early_stopping: Bool = False,
    early_stop_patience: Int = 10,
    early_stop_tol: Float32 = 1e-4,
    verbose: Bool = False,
    init_mean: Float32 = 0.0,
    max_tridiag_iter: Int = 30,
    precond_rebuild_threshold: Float32 = 0.5,
    use_cosine_lr: Bool = True,
    use_preconditioner: Bool = True,
    use_materialized: Bool = False,
    progress_callback: PythonObject = None,
    progress_interval: Int = 1,
    progress_enabled: Bool = False,
) raises -> MixedTrainingResult:
    """Train a mixed continuous x categorical GP with split Adam.

    Continuous params (+ noise + mean) are optimised via BBMM gradients.
    Categorical params are optimised via post-BBMM gradient computation using
    pool.probes_device (Z) and result.probe_solutions (K^{-1}Z).

    Cat gradient:
        dNLL/dtheta_k = -0.5 * alpha^T dK_k alpha
                       + (0.5/S) * sum_s (K^{-1}Z_s)^T dK_k Z_s

    where dK_k uses gradient correlation matrices from
    CategoricalCorrelationState.compute_all_gradient_correlations().
    """
    var adapter = MixedJITGradientAdapter(provider^, cat_state, num_cont_params)

    # Copy y to device
    var y_host = ctx.enqueue_create_host_buffer[float_dtype](n)
    for i in range(n):
        y_host[i] = y_host_ptr[i]
    var y_device = ctx.enqueue_create_buffer[float_dtype](n)
    ctx.enqueue_copy(dst_buf=y_device, src_buf=y_host)
    ctx.synchronize()

    var raw_mean = init_mean
    var y_centered_device = ctx.enqueue_create_buffer[float_dtype](n)

    # Continuous raw params (inv_softplus, noise appended)
    var raw_cont = List[Float32]()
    for p in range(num_cont_params):
        raw_cont.append(inv_softplus(initial_cont_params_ptr[p]))
    raw_cont.append(inv_softplus(initial_noise))

    # Categorical raw params (unconstrained; no softplus)
    var raw_cat = List[Float32]()
    for k in range(total_cat_params):
        raw_cat.append(initial_cat_params_ptr[k])

    # Adam states
    var adam_cont = AdamStateGeneric(num_cont_params)
    var adam_cat = AdamStateGeneric(total_cat_params)
    adam_cat.num_params = total_cat_params

    # Buffer pool and params host buffers
    var pool = CGBufferPool(ctx, n, 1 + num_probes, num_probes, max_tridiag_iter)
    var cont_params_host = ctx.enqueue_create_host_buffer[float_dtype](num_cont_params)
    for p in range(num_cont_params):
        cont_params_host[p] = initial_cont_params_ptr[p]

    var cat_params_host = ctx.enqueue_create_host_buffer[float_dtype](max(total_cat_params, 1))
    if total_cat_params > 0:
        write_constrained_cat_params(cat_state, raw_cat, cat_params_host.unsafe_ptr())
        cat_state.update_correlation_matrices(cat_params_host.unsafe_ptr())
    if use_materialized:
        adapter.refresh_materialization()

    # Best-param tracking
    var best_nll = Float32(1e30)
    var no_improve_count = 0
    var actual_iterations = 0
    var converged = False
    var last_nll = Float32(0.0)
    var lr = learning_rate

    var last_rebuild_cont = List[Float32]()
    for p in range(num_cont_params):
        last_rebuild_cont.append(initial_cont_params_ptr[p])
    var last_rebuild_noise = initial_noise

    var precond_error_tol = Float32(1e-3)
    if precond_method == 0:
        precond_error_tol = Float32(0.0)

    var best_raw_cont = List[Float32]()
    for p in range(num_cont_params + 1):
        best_raw_cont.append(raw_cont[p])
    var best_raw_cat = List[Float32]()
    for k in range(total_cat_params):
        best_raw_cat.append(raw_cat[k])
    var best_raw_mean = raw_mean
    var best_nll_seen = Float32(1e30)

    # Initial preconditioner
    var num_cols = 1 + num_probes
    pool.ensure_capacity(ctx, n, num_cols, num_probes, max_tridiag_iter,
                         precond_rank, num_kernel_params=num_cont_params)
    var precond = build_pivoted_cholesky_precond_unified(
        adapter,
        rank=precond_rank,
        error_tol=precond_error_tol,
        max_num_cols=num_cols,
        precond_method=precond_method,
    )

    # Cat gradient buffers (allocated once, reused every iteration)
    var corr_stride = cat_state.total_corr_size
    var grad_buf_size = max(total_cat_params * corr_stride, 1)
    var all_grad_corr_host = HostBuffer[float_dtype](ctx, grad_buf_size)
    var all_grad_corr_device = ctx.enqueue_create_buffer[float_dtype](grad_buf_size)
    var out_alpha_device = ctx.enqueue_create_buffer[float_dtype](n)
    var out_probes_device = ctx.enqueue_create_buffer[float_dtype](max(n * num_probes, 1))
    var out_alpha_host = ctx.enqueue_create_host_buffer[float_dtype](n)
    var out_probes_host = ctx.enqueue_create_host_buffer[float_dtype](max(n * num_probes, 1))
    var alpha_host_buf = ctx.enqueue_create_host_buffer[float_dtype](n)
    var probe_sol_host_buf = ctx.enqueue_create_host_buffer[float_dtype](max(n * num_probes, 1))
    var probes_host_buf = ctx.enqueue_create_host_buffer[float_dtype](max(n * num_probes, 1))

    var iter_times_ns = List[Int]()
    var nll_history = List[Float32]()
    var cg_iterations_history = List[Int]()

    if progress_enabled:
        emit_progress_event(
            progress_callback,
            "train",
            "single_output",
            "materialized" if use_materialized else "matrix_free",
            "start",
            0,
            max_iterations,
            precond_rank=precond.rank,
            precond_rebuild_count=0,
        )

    # =========================================================================
    # Training loop
    # =========================================================================
    for iteration in range(max_iterations):
        var iter_start = perf_counter_ns()
        actual_iterations = iteration + 1

        # Constrained cont params + noise
        var cont_c = List[Float32]()
        for p in range(num_cont_params):
            cont_c.append(softplus(raw_cont[p]))
        var noise = softplus(raw_cont[num_cont_params])

        for p in range(num_cont_params):
            cont_params_host[p] = cont_c[p]
        adapter.update_params(cont_params_host.unsafe_ptr())
        adapter.update_noise(noise)

        # Update correlation matrices from current cat params
        if total_cat_params > 0:
            write_constrained_cat_params(cat_state, raw_cat, cat_params_host.unsafe_ptr())
            cat_state.update_correlation_matrices(cat_params_host.unsafe_ptr())
        if use_materialized:
            adapter.refresh_materialization()

        # Adaptive preconditioner rebuild
        if iteration > 0:
            var max_rel = Float32(0.0)
            for p in range(num_cont_params):
                var d = abs(cont_c[p] - last_rebuild_cont[p])
                var rel = d / max(abs(last_rebuild_cont[p]), Float32(1e-8))
                if rel > max_rel:
                    max_rel = rel
            var rel_noise = abs(noise - last_rebuild_noise) / max(abs(last_rebuild_noise), Float32(1e-8))
            if rel_noise > max_rel:
                max_rel = rel_noise
            if max_rel > precond_rebuild_threshold:
                precond = build_pivoted_cholesky_precond_unified(
                    adapter,
                    rank=precond_rank,
                    error_tol=precond_error_tol,
                    max_num_cols=num_cols,
                    precond_method=precond_method,
                )
                for p in range(num_cont_params):
                    last_rebuild_cont[p] = cont_c[p]
                last_rebuild_noise = noise

        # Center y
        alias BLK = 256
        ctx.enqueue_function[_mixed_sub_scalar[BLK]](
            y_centered_device.unsafe_ptr(), y_device.unsafe_ptr(), raw_mean, n,
            grid_dim=ceildiv(n, BLK), block_dim=BLK,
        )

        # BBMM: NLL + cont gradients
        var result = bbmm_with_precond(
            adapter, precond, y_centered_device.unsafe_ptr(), n, pool,
            num_probes, max_cg_iter, max_tridiag_iter, cg_tol,
            iteration=iteration,
            recycle_alpha=iteration > 0,
            use_preconditioner=use_preconditioner,
        )

        last_nll = result.nll
        cg_iterations_history.append(result.num_iterations)

        if last_nll != last_nll:  # NaN
            lr = lr * Float32(0.5)
            if verbose:
                print("  NaN NLL at iter", iteration, "- halving LR")
            if progress_enabled:
                emit_progress_event(
                    progress_callback,
                    "train",
                    "single_output",
                    "materialized" if use_materialized else "matrix_free",
                    "nan",
                    actual_iterations,
                    max_iterations,
                    nll=last_nll,
                    best_nll=best_nll_seen,
                    cg_iter=result.num_iterations,
                    iter_time_ns=Int(perf_counter_ns() - iter_start),
                    noise=noise,
                    mean=raw_mean,
                    precond_rank=precond.rank,
                )
            continue

        if last_nll < best_nll_seen:
            best_nll_seen = last_nll
            for p in range(num_cont_params + 1):
                best_raw_cont[p] = raw_cont[p]
            for k in range(total_cat_params):
                best_raw_cat[k] = raw_cat[k]
            best_raw_mean = raw_mean

        var effective_lr = lr
        if use_cosine_lr:
            effective_lr = compute_cosine_lr(learning_rate, iteration, max_iterations)

        # ------------------------------------------------------------------
        # Cont + noise Adam update
        # ------------------------------------------------------------------
        var cont_grads = List[Float32]()
        for p in range(num_cont_params):
            cont_grads.append(result.gradients[p])
        cont_grads.append(result.gradients[num_cont_params])

        adam_cont = adam_update_state_inplace(adam_cont^, cont_grads, raw_cont, effective_lr)
        raw_cont = adam_update_params(adam_cont, cont_grads, raw_cont, effective_lr)

        # ------------------------------------------------------------------
        # Constant mean update
        # ------------------------------------------------------------------
        var mean_sum_dev = ctx.enqueue_create_buffer[DType.float32](1)
        var mean_sum_host = ctx.enqueue_create_host_buffer[DType.float32](1)
        ctx.enqueue_function[kernel_sum_reduce](
            mean_sum_dev.unsafe_ptr(), result.solution.unsafe_ptr(), n,
            grid_dim=1, block_dim=256, shared_mem_bytes=8 * 4,
        )
        ctx.enqueue_copy(dst_buf=mean_sum_host, src_buf=mean_sum_dev)
        ctx.synchronize()
        var mean_grad = clip_gradient(-mean_sum_host.unsafe_ptr()[0] / Float32(n))

        var b1 = Float32(0.9)
        var b2 = Float32(0.999)
        var eps = Float32(1e-8)
        var tm = Float32(adam_cont.t)
        adam_cont.m_mean = b1 * adam_cont.m_mean + (Float32(1.0) - b1) * mean_grad
        adam_cont.v_mean = b2 * adam_cont.v_mean + (Float32(1.0) - b2) * mean_grad * mean_grad
        var mh = adam_cont.m_mean / (Float32(1.0) - pow_float32(b1, Int(tm)))
        var vh = adam_cont.v_mean / (Float32(1.0) - pow_float32(b2, Int(tm)))
        raw_mean -= effective_lr * mh / (sqrt(vh) + eps)
        if raw_mean != raw_mean or raw_mean > Float32(1000.0) or raw_mean < Float32(-1000.0):
            raw_mean = init_mean

        # ------------------------------------------------------------------
        # Categorical Adam update (post-BBMM using probe vectors)
        # ------------------------------------------------------------------
        if total_cat_params > 0:
            _update_mixed_categorical_params(
                adapter,
                cat_state,
                adam_cat,
                raw_cat,
                cat_params_host,
                all_grad_corr_host,
                all_grad_corr_device,
                out_alpha_device,
                out_probes_device,
                out_alpha_host,
                out_probes_host,
                alpha_host_buf,
                probe_sol_host_buf,
                probes_host_buf,
                result,
                pool.probes_device,
                total_cat_params,
                corr_stride,
                n,
                num_probes,
                effective_lr,
            )

        if verbose and (iteration % 10 == 0 or iteration == max_iterations - 1):
            print("Iter", iteration, ": NLL =", last_nll, ", noise =", noise)

        var iter_time_ns = Int(perf_counter_ns() - iter_start)
        iter_times_ns.append(iter_time_ns)
        nll_history.append(last_nll)
        if progress_enabled and progress_interval_should_emit(iteration, max_iterations, progress_interval):
            emit_progress_event(
                progress_callback,
                "train",
                "single_output",
                "materialized" if use_materialized else "matrix_free",
                "iteration",
                actual_iterations,
                max_iterations,
                nll=last_nll,
                best_nll=best_nll_seen,
                cg_iter=result.num_iterations,
                iter_time_ns=iter_time_ns,
                noise=noise,
                mean=raw_mean,
                precond_rank=precond.rank,
            )

        if enable_early_stopping:
            if last_nll < best_nll - early_stop_tol:
                best_nll = last_nll
                no_improve_count = 0
            else:
                no_improve_count += 1
                if no_improve_count >= early_stop_patience:
                    converged = True
                    if verbose:
                        print("Early stopping after", actual_iterations, "iters")
                    if progress_enabled:
                        emit_progress_event(
                            progress_callback,
                            "train",
                            "single_output",
                            "materialized" if use_materialized else "matrix_free",
                            "early_stop",
                            actual_iterations,
                            max_iterations,
                            nll=last_nll,
                            best_nll=best_nll_seen,
                            cg_iter=result.num_iterations,
                            iter_time_ns=iter_time_ns,
                            noise=noise,
                            mean=raw_mean,
                            precond_rank=precond.rank,
                            converged=converged,
                        )
                    break

    _ = precond

    # Restore best-seen params
    for p in range(num_cont_params + 1):
        raw_cont[p] = best_raw_cont[p]
    for k in range(total_cat_params):
        raw_cat[k] = best_raw_cat[k]
    raw_mean = best_raw_mean

    var final_cont = List[Float32]()
    for p in range(num_cont_params):
        final_cont.append(softplus(raw_cont[p]))
    var final_noise = softplus(raw_cont[num_cont_params])

    var final_cat = List[Float32]()
    for k in range(total_cat_params):
        final_cat.append(raw_cat[k])

    if verbose:
        print("Mixed GP done: NLL =", best_nll_seen, ", noise =", final_noise)

    if progress_enabled:
        emit_progress_event(
            progress_callback,
            "train",
            "single_output",
            "materialized" if use_materialized else "matrix_free",
            "complete",
            actual_iterations,
            max_iterations,
            nll=best_nll_seen,
            best_nll=best_nll_seen,
            noise=final_noise,
            mean=raw_mean,
            precond_rank=precond.rank,
            converged=converged,
        )

    _ = y_device
    _ = y_centered_device
    _ = all_grad_corr_device
    _ = out_alpha_device
    _ = out_probes_device
    _ = cont_params_host
    _ = cat_params_host
    _ = cat_state

    return MixedTrainingResult(
        final_cont^, final_noise, raw_mean, best_nll_seen,
        actual_iterations, converged, num_cont_params,
        final_cat^, total_cat_params, iter_times_ns^, nll_history^,
        cg_iterations_history^,
    )
