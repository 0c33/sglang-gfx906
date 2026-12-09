from sgl_kernel import _stub
def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _stub
