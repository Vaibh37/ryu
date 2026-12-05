"""EXPERIMENTAL PyTorch-style educational subset backed by Ryū Rust/WASM.
This is not PyTorch. CPU f64 only; scalar/vector/matrix, no full broadcasting,
in-place updates, dtype/device, indexing, nn.Module, optimizers or native wheels.
"""
import numpy as np
from _ryu_native import create, binary, unary, shape, copy_values, item, gradient, requires_grad, backward

MAX_ELEMENTS = 262_144


def _check_types(types):
    # A set of distinct types is cheap to collect in C. Preserve the strict
    # real-number-only list/scalar contract without a Python callback per value.
    if any(not issubclass(t, (int, float)) or issubclass(t, bool) for t in types):
        raise TypeError("Ryū tensors require real Python numbers")


def _pack(data):
    if isinstance(data, np.ndarray):
        if data.ndim > 2 or not data.size or data.size > MAX_ELEMENTS:
            raise ValueError("Tensor shape exceeds the budget")
        if data.dtype.kind not in "iuf":
            raise TypeError("Ryū tensors require real numbers")
        dims = data.shape
    elif isinstance(data, (list, tuple)):
        if not data:
            raise ValueError("Empty tensors are not supported")
        if isinstance(data[0], (list, tuple)):
            cols = len(data[0])
            if not cols or len(data) * cols > MAX_ELEMENTS:
                raise ValueError("Tensor shape exceeds the budget")
            types = set()
            for row in data:
                if not isinstance(row, (list, tuple)) or len(row) != cols:
                    raise ValueError("Ragged matrices are not supported")
                types.update(map(type, row))
            _check_types(types)
            dims = (len(data), cols)
        else:
            if len(data) > MAX_ELEMENTS:
                raise ValueError("Tensor shape exceeds the budget")
            _check_types(set(map(type, data)))
            dims = (len(data),)
    else:
        _check_types({type(data)})
        dims = ()
    # Explicit little-endian/native f64 on wasm32. Core validates finite values
    # for all inputs, including ndarray views. A contiguous float64 ndarray
    # already in Pyodide memory does not need Python-side repacking.
    flat = np.ascontiguousarray(data, dtype=np.float64).reshape(-1)
    if flat.size != (dims[0] if dims else 1) * (dims[1] if len(dims) == 2 else 1):
        raise ValueError("Unsupported tensor shape")
    return dims, flat


class Tensor:
    __slots__ = ("_handle", "_shape")

    def __init__(self, data, requires_grad=False):
        dims, flat = _pack(data)
        self._handle = create(len(dims), dims[0] if dims else 1,
                              dims[1] if len(dims) == 2 else 1, bool(requires_grad), flat)
        self._shape = dims

    @classmethod
    def _from_handle(cls, handle):
        obj = object.__new__(cls)
        obj._handle = handle
        obj._shape = None
        return obj

    @property
    def shape(self):
        if self._shape is None:
            self._shape = tuple(shape(self._handle).to_py())
        return self._shape

    @property
    def requires_grad(self):
        return requires_grad(self._handle)

    @property
    def grad(self):
        handle = gradient(self._handle)
        return Tensor._from_handle(handle) if handle else None

    def numpy(self):
        """Return an independent float64 ndarray snapshot, never a mutable Rust view."""
        out = np.empty(self.shape, dtype=np.float64)
        copy_values(self._handle, out.reshape(-1))
        return out

    def tolist(self):
        return self.numpy().tolist()

    def item(self):
        return float(item(self._handle))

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
