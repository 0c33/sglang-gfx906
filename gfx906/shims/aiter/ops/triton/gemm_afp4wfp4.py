"""gfx906 shim: aiter.ops.triton.gemm_afp4wfp4 — stub fp4 gemm."""
from aiter._shim import _AiterStub

_stub = _AiterStub("gemm_afp4wfp4")


def gemm_afp4wfp4(*args, **kwargs):
    return _stub(*args, **kwargs)
