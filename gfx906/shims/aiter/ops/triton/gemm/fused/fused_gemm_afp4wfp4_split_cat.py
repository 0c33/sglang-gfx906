"""gfx906 shim: aiter.ops.triton.gemm.fused — stub fused fp4 gemm kernels.

The quark W4A4-MXFP4 path imports these at module load time on ROCm;
on gfx906 the quark path is never taken (weights are GGUF W4A16), so the
kernels are stubs that raise loudly if actually called.
"""
from aiter._shim import _AiterStub

_stub = _AiterStub("fused_gemm_afp4wfp4_split_cat")


def fused_gemm_afp4wfp4_split_cat(*args, **kwargs):
    return _stub(*args, **kwargs)