"""Runtime-independent profiling block used by normal builds."""


struct ProfileBlock[enabled: Bool]:
    """No-op context manager matching `std.gpu.profiler.ProfileBlock` call sites."""

    var name: String

    def __init__(out self, name: String):
        self.name = name

    def __enter__(mut self):
        pass

    def __exit__(mut self):
        pass
