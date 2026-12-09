"""gfx906 shim: aiter.ops.triton.quant — stub mxfp4 quantization."""
from aiter._shim import _AiterStub

_stub = _AiterStub("dynamic_mxfp4_quant")


def dynamic_mxfp4_quant(*args, **kwargs):
    return _stub(*args, **kwargs)
