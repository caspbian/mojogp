"""Narrow fn-ptr provider for mixed single-output training."""

from std.gpu.host import DeviceContext
from std.memory import UnsafePointer, alloc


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
comptime MixedFusedGradMatvecFn = def(
    Int,
    UnsafePointer[Float32, MutAnyOrigin],
    UnsafePointer[Float32, MutAnyOrigin],
    UnsafePointer[Int32, MutAnyOrigin],
    UnsafePointer[Float32, MutAnyOrigin],
    UnsafePointer[Int32, MutAnyOrigin],
    UnsafePointer[Int32, MutAnyOrigin],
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
def _cvt_mixed_train_diag(addr: Int) -> ExtractDiagFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[ExtractDiagFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_train_upd(addr: Int) -> UpdateParamsFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[UpdateParamsFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_train_unoise(addr: Int) -> UpdateNoiseFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[UpdateNoiseFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_train_getf(addr: Int) -> GetFloatFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[GetFloatFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_train_xptr(addr: Int) -> XPtrFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[XPtrFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_train_fwd(addr: Int) -> MixedFwdMatvecFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[MixedFwdMatvecFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_train_fused_grad(addr: Int) -> MixedFusedGradMatvecFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[MixedFusedGradMatvecFn]()[]
    s.free()
    return r


@always_inline
def _cvt_mixed_train_mat(addr: Int) -> MixedMaterializeFn:
    var s = alloc[Int](1)
    s[] = addr
    var r = s.bitcast[MixedMaterializeFn]()[]
    s.free()
    return r


struct MixedTrainingProvider(Copyable, Movable):
    """Narrow provider for mixed training matvecs and parameter updates."""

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
    var _mixed_fused_gradient_matvec: MixedFusedGradMatvecFn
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
        mixed_fused_gradient_matvec: MixedFusedGradMatvecFn,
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
        self._mixed_fused_gradient_matvec = mixed_fused_gradient_matvec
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
        self._mixed_fused_gradient_matvec = copy._mixed_fused_gradient_matvec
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
        self._mixed_fused_gradient_matvec = move._mixed_fused_gradient_matvec
        self._mixed_materialize = move._mixed_materialize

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

    def update_params(mut self, params_host_ptr: UnsafePointer[Float32, MutAnyOrigin]) raises:
        self._update_params(self.provider_ptr, params_host_ptr)

    def update_noise(mut self, noise: Float32):
        self._update_noise(self.provider_ptr, noise)

    def get_noise_mode(self) -> Int:
        return 0

    def get_noise_vector_ptr(self) -> UnsafePointer[Float32, MutAnyOrigin]:
        return UnsafePointer[Float32, MutAnyOrigin].unsafe_dangling()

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

    def mixed_fused_gradient_matvec(
        self,
        out_ptr: UnsafePointer[Float32, MutAnyOrigin],
        v_ptr: UnsafePointer[Float32, MutAnyOrigin],
        cat_indices: UnsafePointer[Int32, MutAnyOrigin],
        corr_flat_ptr: UnsafePointer[Float32, MutAnyOrigin],
        offsets_ptr: UnsafePointer[Int32, MutAnyOrigin],
        levels_ptr: UnsafePointer[Int32, MutAnyOrigin],
        num_cat_vars: Int,
        num_cols: Int,
    ) raises:
        self._ctx.synchronize()
        self._mixed_fused_gradient_matvec(
            self.provider_ptr,
            out_ptr,
            v_ptr,
            cat_indices,
            corr_flat_ptr,
            offsets_ptr,
            levels_ptr,
            num_cat_vars,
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
