"""EXPERIMENTAL PyTorch-style educational subset backed by Ryū Rust/WASM.
This is not PyTorch. CPU f64 only; scalar/vector/matrix, no full broadcasting,
in-place updates, dtype/device, indexing, nn.Module, optimizers or native wheels.
"""
import json
import math
from _ryu_native import create, binary, unary, shape, values, gradient, requires_grad, backward

MAX_ELEMENTS = 262_144


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Ryū tensors require real Python numbers")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Ryū tensors require finite numbers")
    return value


def _flatten(data):
    if isinstance(data, (list, tuple)):
        if not data:
            raise ValueError("Empty tensors are not supported")
        if isinstance(data[0], (list, tuple)):
            cols = len(data[0])
            if not cols or len(data) * cols > MAX_ELEMENTS:
                raise ValueError("Tensor shape exceeds the budget")
            if not all(isinstance(row, (list, tuple)) and len(row) == cols for row in data):
                raise ValueError("Ragged matrices are not supported")
            return 2, len(data), cols, [_number(x) for row in data for x in row]
        if len(data) > MAX_ELEMENTS:
            raise ValueError("Tensor shape exceeds the budget")
        return 1, len(data), 1, [_number(x) for x in data]
    return 0, 1, 1, [_number(data)]


def _reshape(flat, dims):
    if not dims:
        return flat[0]
    if len(dims) == 1:
        return flat
    rows, cols = dims
    return [flat[i * cols:(i + 1) * cols] for i in range(rows)]


class Tensor:
    __slots__ = ("_handle",)

    def __init__(self, data, requires_grad=False):
        r, d0, d1, flat = _flatten(data)
        self._handle = create(r, d0, d1, bool(requires_grad), json.dumps(flat, allow_nan=False))

    @classmethod
    def _from_handle(cls, handle):
        obj = object.__new__(cls)
        obj._handle = handle
        return obj

    @property
    def shape(self):
        return tuple(json.loads(shape(self._handle)))

    @property
    def requires_grad(self):
        return requires_grad(self._handle)

    @property
    def grad(self):
        g = json.loads(gradient(self._handle))
        return None if g is None else Tensor(_reshape(g, self.shape))

    def tolist(self):
        return _reshape([float(x) for x in json.loads(values(self._handle))], self.shape)

    def item(self):
        flat = json.loads(values(self._handle))
        if len(flat) != 1:
            raise ValueError("item() requires one element")
        return float(flat[0])

    def _binary(self, code, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        return Tensor._from_handle(binary(code, self._handle, other._handle))

    def _unary(self, code):
        return Tensor._from_handle(unary(code, self._handle))

    def __add__(self, other): return self._binary(1, other)
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self._binary(2, other)
    def __rsub__(self, other): return Tensor(other) - self
    def __mul__(self, other): return self._binary(3, other)
    def __rmul__(self, other): return self * other
    def __neg__(self): return self * -1
    def __matmul__(self, other): return self._binary(4, other)
    def matmul(self, other): return self @ other
    def sum(self): return self._unary(1)
    def mean(self): return self._unary(2)
    def relu(self): return self._unary(3)
    def sigmoid(self): return self._unary(4)

    def backward(self):
        backward(self._handle)

    def __repr__(self):
        return f"ryu_tensor({self.tolist()!r}, requires_grad={self.requires_grad})"


def tensor(data, requires_grad=False):
    return Tensor(data, requires_grad)


def matmul(a, b): return a @ b
def relu(a): return a.relu()
def sigmoid(a): return a.sigmoid()
def sum(a): return a.sum()
def mean(a): return a.mean()
