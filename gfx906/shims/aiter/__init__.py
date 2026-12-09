import importlib.util, os, sys
_spec_path = os.path.join(os.path.dirname(__file__), "..", "..", "_shim.py")
from aiter._shim import _AiterStub
def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _AiterStub(name)
