"""EXPERIMENTAL PyTorch-style educational subset backed by Ryū Rust/WASM.
This is not PyTorch. CPU f64 only; scalar/vector/matrix, no full broadcasting,
dtype/device, indexing, nn.Module, torch.optim or native wheels.
Scoped educational SGD is provided; general in-place updates are not.
"""
from array import array
from itertools import chain
from contextlib import contextmanager
from _ryu_native import (create, binary, unary, shape, copy_values, item,
                         gradient, requires_grad, backward, begin_scope, end_scope,
                         sgd_step as _sgd_step, fit as _fit, live_nodes, live_values)

MAX_ELEMENTS = 262_144


def _check_types(types):
    # A set of distinct types is cheap to collect in C. Preserve the strict
    # real-number-only list/scalar contract without a Python callback per value.
    if any(not issubclass(t, (int, float)) or issubclass(t, bool) for t in types):
        raise TypeError("Ryū tensors require real Python numbers")


def _pack(data):
    if isinstance(data, (list, tuple)):
        if not data:
            raise ValueError("Empty tensors are not supported")
        if isinstance(data[0], (list, tuple)):
            cols = len(data[0])
            if not cols or len(data) * cols > MAX_ELEMENTS:
                raise ValueError("Tensor shape exceeds the budget")
            if not all(isinstance(row, (list, tuple)) and len(row) == cols for row in data):
                raise ValueError("Ragged matrices are not supported")
            dims = (len(data), cols)
            data = list(chain.from_iterable(data))
        else:
            if len(data) > MAX_ELEMENTS:
                raise ValueError("Tensor shape exceeds the budget")
            dims = (len(data),)
        _check_types(set(map(type, data)))
        # Standard-library C buffer packing: no NumPy import for lists.
        return dims, array("d", data)
    if isinstance(data, (int, float)):
        _check_types({type(data)})
        return (), array("d", [data])

    # NumPy ndarray input is an optional fast path, not a startup dependency.
    import numpy as np
    if not isinstance(data, np.ndarray) or data.dtype.kind not in "iuf":
        raise TypeError("Ryū tensors require real numbers")
    if data.ndim > 2 or not data.size or data.size > MAX_ELEMENTS:
        raise ValueError("Tensor shape exceeds the budget")
    return data.shape, np.ascontiguousarray(data, dtype=np.float64).reshape(-1)


class Tensor:
    __slots__ = ("_handle", "_shape")

    def __init__(self, data, requires_grad=False):
        dims, flat = _pack(data)
        self._handle = create(len(dims), dims[0] if dims else 1,
                              dims[1] if len(dims) == 2 else 1, bool(requires_grad), flat)
        self._shape = dims

    @classmethod
    def _from_handle(cls, handle, dims=None):
        obj = object.__new__(cls)
        obj._handle = handle
        obj._shape = dims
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
        return Tensor._from_handle(handle, self.shape) if handle else None

    def numpy(self):
        """Return an independent float64 ndarray snapshot, never a mutable Rust view."""
        import numpy as np
        out = np.empty(self.shape, dtype=np.float64)
        copy_values(self._handle, out.reshape(-1))
        return out

    def tolist(self):
        dims = self.shape
        size = (dims[0] if dims else 1) * (dims[1] if len(dims) == 2 else 1)
        buf = array("d", [0.0]) * size
        copy_values(self._handle, buf)
        if not dims:
            return buf[0]
        flat = buf.tolist()
        if len(dims) == 1:
            return flat
        rows, cols = dims
        return [flat[i*cols:(i+1)*cols] for i in range(rows)]

    def item(self):
        return float(item(self._handle))

    def _binary(self, code, other):
        other = other if isinstance(other, Tensor) else Tensor(other)
        handle = binary(code, self._handle, other._handle)
        a, b = self._shape, other._shape
        dims = () if code in (5, 6) else None
        if dims is None and a is not None and b is not None:
            dims = (a[0], b[1]) if code == 4 else (b if len(b) > len(a) else a)
        return Tensor._from_handle(handle, dims)

    def _unary(self, code):
        handle = unary(code, self._handle)
        return Tensor._from_handle(handle, () if code in (1, 2) else self._shape)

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
    def mse_loss(self, other): return self._binary(5, other)
    def sigmoid_mse_loss(self, other): return self._binary(6, other)

    def backward(self):
        backward(self._handle)

    def fit(self, steps, lr, *, chunk_size=None):
        """Replay captured scalar loss graph in Rust; atomic full-batch SGD.

        Requires a single graph_scope, persistent parameters created outside,
        no pending gradients, and this loss as the last graph operation.
        Returns the loss after the final update. Maximum 10,000 steps, with
        an additional graph-work budget; the worker deadline still applies.
        By default, large tapes use 8-epoch batches; tiny tapes use one
        call. Set chunk_size=0 for monolithic or 1..64 for explicit batches.
        Chunking commits only at the end, does not yield to Python, and
        does not change the worker deadline.
        """
        if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 10000:
            raise ValueError("steps must be an integer from 1 to 10000")
        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise TypeError("learning rate must be a real number")
        if chunk_size is None:
            chunk_size = -1
        elif isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or not 0 <= chunk_size <= 64:
            raise ValueError("chunk_size must be None or an integer from 0 to 64")
        return float(_fit(self._handle, steps, float(lr), chunk_size))

    def __repr__(self):
        return f"ryu_tensor({self.tolist()!r}, requires_grad={self.requires_grad})"


def tensor(data, requires_grad=False):
    return Tensor(data, requires_grad)


def matmul(a, b): return a @ b
def relu(a): return a.relu()
def sigmoid(a): return a.sigmoid()
def mse_loss(a, b):
    """Fused mean squared error for identically shaped tensors."""
    return a.mse_loss(b)
def sigmoid_mse_loss(a, b):
    """Fused sigmoid followed by mean squared error, identical shapes."""
    return a.sigmoid_mse_loss(b)
def sum(a): return a.sum()
def mean(a): return a.mean()

@contextmanager
def graph_scope():
    """Release tensors created in this scope on exit; persistent leaves survive."""
    token = begin_scope()
    try:
        yield
    finally:
        end_scope(token)


def sgd_step(lr):
    """Atomically update all surviving leaves with gradients, then clear gradients."""
    if isinstance(lr, bool) or not isinstance(lr, (int, float)):
        raise TypeError("learning rate must be a real number")
    return _sgd_step(float(lr))


def graph_stats():
    """Live tensor and value counts (not total browser memory)."""
    return {"nodes": live_nodes(), "values": live_values()}
