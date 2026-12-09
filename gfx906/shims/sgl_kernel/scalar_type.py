class _ScalarType:
    def __init__(self, name):
        self.__name__ = name
    def __repr__(self):
        return self.__name__
    def __hash__(self):
        return hash(self.__name__)
    def __eq__(self, other):
        return isinstance(other, _ScalarType) and other.__name__ == self.__name__

uint4 = _ScalarType("uint4")
uint4b8 = _ScalarType("uint4b8")
uint8 = _ScalarType("uint8")
uint8b128 = _ScalarType("uint8b128")
float8 = _ScalarType("float8")
float4 = _ScalarType("float4")
float8_e4m3 = float8
float8_e5m2 = _ScalarType("float8_e5m2")
int8 = _ScalarType("int8")
fp8_e4m3 = float8
fp8_e5m2 = float8_e5m2
