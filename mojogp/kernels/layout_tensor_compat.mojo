"""Compatibility helpers for runtime-shaped rank-2 matmul tensors."""

from std.memory import UnsafePointer, Span
from std.utils.index import IndexList
from layout.layout import Layout
from layout.layout_tensor import LayoutTensor
from layout.runtime_layout import RuntimeLayout


comptime ROW_MAJOR_2D = Layout.row_major[2]()


def make_f32_2d_tensor[origin: Origin[mut=True]](
    ptr: UnsafePointer[Float32, origin], rows: Int, cols: Int
) -> LayoutTensor[DType.float32, ROW_MAJOR_2D, origin]:
    var shape = IndexList[2](rows, cols)
    var runtime_layout = RuntimeLayout[ROW_MAJOR_2D].row_major(shape)
    return LayoutTensor[DType.float32, ROW_MAJOR_2D](
        Span[Float32, origin](ptr=ptr, length=rows * cols), runtime_layout
    )
