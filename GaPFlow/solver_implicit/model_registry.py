#
# Copyright 2026 Christoph Huber
#
# ### MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
"""Model functions, linked to the solver fields by their argument names.

A model is a scalar, JAX-traceable function of field values at one point, e.g. `epsilon(p, h)`. The argument
names are field keys: DOFs, fields, their gradients (`d_dx_p`) and values of the previous time step (`h_prev`),
but no other models. Every evaluation fetches the current values, so changing a field needs no recompilation.
Values captured by the function itself are frozen when it is compiled, see `recompile_custom_function`.

The derivative with respect to an argument `x` is stored as `d{key}_d{x}`, if an active term needs it.
"""
import inspect
from typing import Callable, Dict, Iterable, List, Set, TYPE_CHECKING

import jax
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from .quad_fields import QuadFieldManager

NDArray = npt.NDArray[np.floating]


class LinkedModel:
    """One model function and its options, see `ModelRegistry.set_custom_function`."""

    def __init__(self,
                 key: str,
                 fn: Callable,
                 differentiate: bool,
                 differentiation_type: str,
                 fd_eps: float,
                 relaxation_factor: float,
                 apply_relaxation_to_gradient: bool) -> None:
        if differentiation_type not in ('AD', 'FD'):
            raise ValueError(f"model '{key}': differentiation_type must be 'AD' or 'FD', got {differentiation_type!r}")
        self.key = key
        self.fn = fn
        self.args = list(inspect.signature(fn).parameters)
        self.differentiate = differentiate
        self.differentiation_type = differentiation_type
        self.fd_eps = fd_eps
        self.relaxation_factor = relaxation_factor
        self.apply_relaxation_to_gradient = apply_relaxation_to_gradient
        self.diff_vars: List[str] = []

    @property
    def relaxed(self) -> bool:
        return self.relaxation_factor < 1.0

    @property
    def output_keys(self) -> List[str]:
        return [self.key] + [f'd{self.key}_d{var}' for var in self.diff_vars]

    def compile(self) -> None:
        """(Re)build the compiled functions; the compilation itself happens at the next evaluation."""
        idx = tuple(self.args.index(var) for var in self.diff_vars)
        self._value = jax.jit(jax.vmap(self.fn))
        self._value_and_grad = jax.jit(jax.vmap(jax.value_and_grad(self.fn, argnums=idx))) if idx else None

    def evaluate(self, arrays: List[NDArray]) -> Dict[str, NDArray]:
        """Value and derivatives for argument arrays of the same shape."""
        shape = arrays[0].shape
        flat = [np.ravel(a) for a in arrays]
        if not self.diff_vars:
            out = [self._value(*flat)]
        elif self.differentiation_type == 'AD':
            value, grads = self._value_and_grad(*flat)
            out = [value, *grads]
        else:
            out = [self._value(*flat), *(self._central_difference(flat, var) for var in self.diff_vars)]
        return {key: np.asarray(o).reshape(shape) for key, o in zip(self.output_keys, out)}

    def _central_difference(self, flat: List[NDArray], var: str) -> NDArray:
        i = self.args.index(var)
        step = self.fd_eps * (np.max(np.abs(flat[i])) or 1.0)
        upper, lower = list(flat), list(flat)
        upper[i] = flat[i] + step
        lower[i] = flat[i] - step
        return (self._value(*upper) - self._value(*lower)) / (2 * step)


class ModelRegistry:
    """All models of a solver. Writes their outputs into the fields of the `QuadFieldManager`."""

    def __init__(self) -> None:
        self.models: Dict[str, LinkedModel] = {}
        self._evaluated = set()

    def set_custom_function(self,
                            key: str,
                            fn: Callable,
                            differentiate: bool = True,
                            differentiation_type: str = 'AD',
                            fd_eps: float = 1e-7,
                            relaxation_factor: float = 1.0,
                            apply_relaxation_to_gradient: bool = False) -> None:
        """Set the model function for `key`, before the first time step. Replaces an existing one.

        Parameters
        ----------
        key : str
            Name of the model output, as used by the terms.
        fn : Callable
            Scalar function, argument names are field keys.
        differentiate : bool, optional
            False: the derivatives are zero (frozen in the Jacobian).
        differentiation_type : {'AD', 'FD'}, optional
            Automatic differentiation or central finite differences.
        fd_eps : float, optional
            FD step relative to the maximum absolute value of the argument.
        relaxation_factor : float, optional
            Factor a < 1: every evaluation returns (1 - a) * last value + a * fn.
        apply_relaxation_to_gradient : bool, optional
            Multiply the derivatives with the relaxation factor as well.
        """
        self.models[key] = LinkedModel(key, fn, differentiate, differentiation_type, fd_eps,
                                       relaxation_factor, apply_relaxation_to_gradient)

    def recompile_custom_function(self, key: str) -> None:
        """Needed after a change of values that the function captures (globals, GP state)."""
        self.models[key].compile()

    @property
    def args(self) -> Set[str]:
        """Field keys needed by all models."""
        return {arg for model in self.models.values() for arg in model.args}

    def link(self, store: "QuadFieldManager", required_keys: Iterable[str]) -> None:
        """Connect the models with the fields.

        Parameters
        ----------
        store : QuadFieldManager
            Field storage.
        required_keys : iterable of str
            Field keys needed by the active terms.
        """
        self.store = store
        required = set(required_keys)

        for key, model in self.models.items():
            if store.is_field(key):
                raise ValueError(f"model '{key}': the key is already used by a field")
            nested = [arg for arg in model.args if arg in self.models]
            if nested:
                raise ValueError(f"model '{key}': arguments {nested} are models, only fields are possible")
            unknown = [arg for arg in model.args if not store.is_field(arg)]
            if unknown:
                raise ValueError(f"model '{key}': unknown arguments {unknown}")

            derivatives = {name: name[len(f'd{key}_d'):] for name in required if name.startswith(f'd{key}_d')}
            model.diff_vars = [arg for arg in model.args if model.differentiate and arg in derivatives.values()]
            model.compile()

            for name in model.output_keys:
                store.add_model_output(name, node=model.relaxed)
            for name in set(derivatives) - set(model.output_keys):
                store.add_model_output(name)
                store.qf(name)[:] = 0.
            required -= {key, *derivatives}

        missing = sorted(name for name in required if not store.is_field(name))
        if missing:
            raise ValueError(f"keys {missing} are needed by the active terms, but there is no field or model")

    def update(self, loc: str) -> None:
        """Evaluate and store the models: 'quad' all, 'node' only the relaxed ones."""
        for key, model in self.models.items():
            if loc == 'node' and not model.relaxed:
                continue
            out = self.evaluate(key, loc)
            if model.relaxed and (key, loc) in self._evaluated:
                a = model.relaxation_factor
                out[key] = (1 - a) * self.store.get(key, loc) + a * out[key]
                if model.apply_relaxation_to_gradient:
                    for name in model.output_keys[1:]:
                        out[name] = a * out[name]
            for name, values in out.items():
                self.store.set(name, loc, values)
            self._evaluated.add((key, loc))

    def evaluate(self, key: str, loc: str) -> Dict[str, NDArray]:
        """Value and derivatives from the current fields (not relaxed, not stored)."""
        model = self.models[key]
        return model.evaluate([self.store.get(arg, loc) for arg in model.args])

    def node_values(self, name: str) -> 'NDArray | None':
        """Output `name` evaluated at the Q1 nodes, None if no model provides it."""
        for key, model in self.models.items():
            if name in model.output_keys:
                return self.evaluate(key, 'node')[name]
        return None
