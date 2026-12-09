class _AiterStub:
    """Universal stub: callable, indexable, attribute-yielding."""
    def __init__(self, name="__stub__"):
        self.__name__ = name
    def __call__(self, *a, **k):
        raise NotImplementedError(f"aiter stub '{self.__name__}' called: unsupported on gfx906")
    def __getattr__(self, item):
        if item.startswith("__"):
            raise AttributeError(item)
        return _AiterStub(item)
    def __iter__(self):
        return iter([])
    def __getitem__(self, k):
        return _AiterStub()
    def __eq__(self, other):
        return isinstance(other, _AiterStub)
    def __hash__(self):
        return 0
