from aiter._shim import _AiterStub
def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _AiterStub(name)
