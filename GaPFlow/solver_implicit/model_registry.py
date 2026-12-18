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
but no outputs of other pointwise models, unless the model has no derivatives (`differentiate=False`). Every evaluation
fetches the current values, so changing a field needs no recompilation.
Models that are not needed by a term or another model are evaluated on request only.
Values captured by the function itself are frozen when it is compiled, see `recompile_custom_function`.

The derivative with respect to an argument `x` is stored as `d{key}_d{x}`, if an active term needs it.

Non-pointwise models (`pointwise=False`, e.g. the gap height `h` with elastic deformation) work on whole nodal
arrays. Their output is stored at the Q1 nodes and used like a field.
"""
import inspect
import textwrap
from typing import Callable, Dict, Iterable, List, Optional, Set, TYPE_CHECKING

import jax
import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from .callbacks import CallbackList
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
                 apply_relaxation_to_gradient: bool,
                 pointwise: bool,
                 layout: str,
                 update: str) -> None:
        for name, value, allowed in (('differentiation_type', differentiation_type, ('AD', 'FD')),
                                     ('layout', layout, ('local', 'rank0')),
                                     ('update', update, ('iteration', 'step'))):
            if value not in allowed:
                raise ValueError(f"model '{key}': {name} must be one of {allowed}, got {value!r}")
        self.key = key
        self.fn = fn
        self.args = list(inspect.signature(fn).parameters)
        self.differentiate = differentiate
        self.differentiation_type = differentiation_type
        self.fd_eps = fd_eps
        self.relaxation_factor = relaxation_factor
        self.apply_relaxation_to_gradient = apply_relaxation_to_gradient
        self.pointwise = pointwise
        self.layout = layout
        self.update = update
        self.diff_vars: List[str] = []
        self.connected = False  # needed by a term or another model
        self.at_quad = False  # values needed at the quad points
        self.is_node_arg = False  # argument of a non-pointwise model

    @property
    def relaxed(self) -> bool:
        return self.relaxation_factor < 1.0

    @property
    def has_state(self) -> bool:
        """The stored output is not just a function of the current fields, so it is also stored at the nodes."""
        return not self.pointwise or self.relaxed or self.update == 'step'

    def in_stage(self, stage: str) -> bool:
        """See `ModelRegistry.update`."""
        if not self.connected or not self.pointwise:
            return self.connected and stage == 'non_pointwise'
        return {'node_args': self.has_state and self.is_node_arg,
                'non_pointwise': False,
                'node': self.has_state and not self.is_node_arg,
                'quad': self.at_quad}[stage]

    def provides(self, name: str) -> bool:
        return name == self.key or name.startswith(f'd{self.key}_d')

    @property
    def output_keys(self) -> List[str]:
        return [self.key] + [f'd{self.key}_d{var}' for var in self.diff_vars]

    def compile(self) -> None:
        """(Re)build the compiled functions; the compilation itself happens at the next evaluation."""
        if not self.pointwise:
            return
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
        self.store: Optional["QuadFieldManager"] = None  # set by the QuadFieldManager
        self.callbacks: Optional["CallbackList"] = None  # for `describe`
        self.elastic_jacobian: Optional[str] = None  # for `describe`
        self._linked = False
        self._evaluated = set()

    def set_custom_function(self,
                            key: str,
                            fn: Callable,
                            differentiate: bool = True,
                            differentiation_type: str = 'AD',
                            fd_eps: float = 1e-7,
                            relaxation_factor: float = 1.0,
                            apply_relaxation_to_gradient: bool = False,
                            pointwise: bool = True,
                            layout: str = 'local',
                            update: str = 'iteration') -> None:
        """Set the model function for `key`, before the first time step. Replaces an existing one.

        Parameters
        ----------
        key : str
            Name of the model output, as used by the terms.
        fn : Callable
            Scalar function, argument names are field keys. With `pointwise=False` a function of whole nodal
            arrays (Q1 nodes); pointwise models and the own key (last stored value) are possible arguments as well.
        differentiate : bool, optional
            False: the derivatives are zero (frozen in the Jacobian). Then outputs of other models (`rho`, `drho_dp`)
            are possible arguments as well, and the model is evaluated after them.
        differentiation_type : {'AD', 'FD'}, optional
            Automatic differentiation or central finite differences.
        fd_eps : float, optional
            FD step relative to the maximum absolute value of the argument.
        relaxation_factor : float, optional
            Factor a < 1: every evaluation returns (1 - a) * last value + a * fn.
        apply_relaxation_to_gradient : bool, optional
            Multiply the derivatives with the relaxation factor as well.
        pointwise : bool, optional
            False: evaluated on whole nodal arrays without compilation and derivatives. Several of these models
            are evaluated in the order in which they were set.
        layout : {'local', 'rank0'}, optional
            Only for `pointwise=False`.
            'local': `fn` is called on all ranks with the local arrays incl. ghost nodes and returns such an array
            (its ghost values are not used).
            'rank0': `fn` is called on rank 0 only, with the global arrays without ghosts, and returns such an array.
        update : {'iteration', 'step'}, optional
            'step': evaluated once at the beginning of every time step, then frozen.
        """
        if not pointwise:
            self.store.add_nodal_output(key)
        self.models.pop(key, None)  # the order of evaluation follows the order of the calls
        self.models[key] = LinkedModel(key, fn, differentiate, differentiation_type, fd_eps, relaxation_factor,
                                       apply_relaxation_to_gradient, pointwise, layout, update)

    def recompile_custom_function(self, key: str) -> None:
        """Needed after a change of values that the function captures (globals, GP state)."""
        self.models[key].compile()

    def args(self, required_keys: Iterable[str]) -> Set[str]:
        """Field keys needed by the pointwise models that provide any of the required keys."""
        return {arg for model in self.models.values()
                if model.pointwise and any(model.provides(key) for key in required_keys)
                for arg in model.args}

    def node_args(self) -> Set[str]:
        """Keys needed at the nodes by the non-pointwise models."""
        return {arg for model in self.models.values() if not model.pointwise for arg in model.args}

    def link(self, required_keys: Iterable[str]) -> None:
        """Connect the models with the fields.

        Parameters
        ----------
        required_keys : iterable of str
            Field keys needed at the quad points by the active terms and by the models themselves.
        """
        store = self.store
        required = set(required_keys)
        node_args = self.node_args()

        for key, model in self.models.items():
            if model.pointwise and store.is_field(key):
                raise ValueError(f"model '{key}': the key is already used by a field")
            nested = self._model_args(model)
            if model.pointwise and nested:
                if model.differentiate:
                    raise ValueError(f"model '{key}': arguments {nested} are models, only fields are possible "
                                     "(or differentiate=False)")
                if any(self._model_args(other) for other in self.models.values()
                       if other.pointwise and any(other.provides(arg) for arg in nested)):
                    raise ValueError(f"model '{key}': arguments {nested} are models that depend on other models")
            model.at_quad = any(model.provides(name) for name in required)
            model.is_node_arg = key in node_args
            model.connected = model.at_quad or model.is_node_arg or not model.pointwise
            if not model.connected:
                model.compile()
                continue
            unknown = [arg for arg in model.args if arg not in nested and not store.is_field(arg)]
            if unknown:
                raise ValueError(f"model '{key}': unknown arguments {unknown}")
            if not model.pointwise:
                continue

            derivatives = {name: name[len(f'd{key}_d'):] for name in required if name.startswith(f'd{key}_d')}
            model.diff_vars = [arg for arg in model.args if model.differentiate and arg in derivatives.values()]
            model.compile()

            for name in model.output_keys:
                store.add_model_output(name, node=model.has_state, quad=model.at_quad)
            for name in set(derivatives) - set(model.output_keys):
                store.add_model_output(name)
                store.qf(name)[:] = 0.
            required -= {key, *derivatives}

        missing = sorted(name for name in required if not store.is_field(name))
        if missing:
            raise ValueError(f"keys {missing} are needed by the active terms, but there is no field or model")
        # models that use outputs of other models are evaluated last
        self.models = dict(sorted(self.models.items(),
                                  key=lambda item: item[1].pointwise and bool(self._model_args(item[1]))))
        self._linked = True

    def _model_args(self, model: LinkedModel) -> List[str]:
        """Arguments that are pointwise models, for a pointwise model also their derivatives."""
        return [arg for arg in model.args
                if any(other.pointwise and (other.provides(arg) if model.pointwise else other.key == arg)
                       for other in self.models.values())]

    def has_step_models(self) -> bool:
        return any(model.connected and model.update == 'step' for model in self.models.values())

    def update(self, stage: str, when: Optional[str] = None) -> None:
        """Evaluate and store the connected models.

        Parameters
        ----------
        stage : {'node_args', 'non_pointwise', 'node', 'quad'}
            In this order. 'node_args', 'node': pointwise models with a stored nodal value, arguments of
            non-pointwise models first. 'quad': pointwise models at the quad points.
        when : {'iteration', 'step'}, optional
            Only models with this `update` option, by default all.
        """
        for key, model in self.models.items():
            if not model.in_stage(stage) or when not in (None, model.update):
                continue
            if stage == 'non_pointwise':
                self._update_non_pointwise(key, model)
            else:
                self._update_pointwise(key, model, 'quad' if stage == 'quad' else 'node')

    def _update_pointwise(self, key: str, model: LinkedModel, loc: str) -> None:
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

    def _update_non_pointwise(self, key: str, model: LinkedModel) -> None:
        store = self.store
        rank0 = model.layout == 'rank0'
        args = [store._get_field(arg, gather=rank0, grid='Q1', padded=not rank0) for arg in model.args]
        values = model.fn(*args) if not rank0 or store.decomp.rank == 0 else None
        a = model.relaxation_factor
        old = store.nf(key).copy()
        store._set_field(key, values, scatter=rank0, padded=not rank0)
        if model.relaxed and (key, 'node') in self._evaluated:
            store.nf(key)[:] = (1 - a) * old + a * store.nf(key)
        self._evaluated.add((key, 'node'))

    def evaluate(self, key: str, loc: str) -> Dict[str, NDArray]:
        """Value and derivatives of a pointwise model from the current fields (not relaxed, not stored)."""
        model = self.models[key]
        return model.evaluate([self.store.get(arg, loc) for arg in model.args])

    def provider(self, name: str) -> Optional[LinkedModel]:
        """Pointwise model with the output `name`, None if there is none."""
        for model in self.models.values():
            if model.pointwise and name in model.output_keys:
                return model
        return None

    # =========================================================================
    # Overview
    # =========================================================================

    def describe(self) -> None:
        """Print fields, models and the order of execution (complete after the solver was initialized)."""
        if self.store.decomp.rank == 0:
            print('\n'.join([80 * '─'] + self._describe_fields() + [''] + self._describe_models() + ['']
                            + self._describe_execution() + ['']))

    def _describe_fields(self) -> List[str]:
        store = self.store
        rows = [('DOFs:', store.variables), ('fields:', store.added_fields), ('previous values:', store.prev_keys),
                ('gradients:', sorted(key for key in store.quad_fields if key.startswith('d_d')))]
        lines = ['Fields' + ('' if self._linked else ' (not linked yet)')]
        for name, keys in rows:
            lines += _wrap_row([name, _names(keys)], [17, 80])
        return lines

    def _describe_models(self) -> List[str]:
        rows = [('key', 'args', 'derivatives', 'relax', 'evaluated')]
        on_request = []
        for key, model in self.models.items():
            if not model.pointwise:
                where = f'whole field ({model.layout}), {model.update}'
            elif not self._linked:
                where = '-'
            elif not model.connected:
                on_request.append(key)
                continue
            else:
                places = ['nodes'] * (model.has_state or not model.at_quad) + ['quad points'] * model.at_quad
                where = f"{' and '.join(places)}, {model.update}"
            diff = f'{model.differentiation_type}: {_names(model.diff_vars)}' if model.diff_vars else '-'
            rows.append((key, _names(model.args), diff, f'{model.relaxation_factor:g}', where))
        caps = [max(len(row[0]) for row in rows), 24, 22, 5, 30]
        widths = [min(cap, max(len(row[i]) for row in rows)) for i, cap in enumerate(caps)]
        lines = ['Models (outputs: key and d<key>_d<arg> for the derivatives)']
        lines += _wrap_row(rows[0], widths)
        lines.append('  ' + '  '.join('-' * w for w in widths))
        for row in rows[1:]:
            lines += _wrap_row(row, widths)
        if on_request:
            lines += _wrap_row(['on request (no term needs them):', _names(on_request)], [32, 66])
        if self.elastic_jacobian is not None:
            lines.append(f'  elastic Jacobian (EINM): dh/dp = {self.elastic_jacobian}')
        return lines

    def _describe_execution(self) -> List[str]:
        def models(stage, when):
            return _names([key for key, model in self.models.items() if model.in_stage(stage) and model.update == when])

        def stages(when):
            return [('arguments of whole-field models', models('node_args', when)),
                    ('whole-field models', models('non_pointwise', when)),
                    ('models at nodes', models('node', when)),
                    ('models at quad points', models('quad', when))]

        def callbacks(stage):
            return (f"callbacks '{stage}'", _names(self.callbacks.names(stage)))

        blocks = {'initialization': [callbacks('pre_run')],
                  'step start': [('store previous values', ''), callbacks('step_start'), *stages('step')],
                  'iteration': [callbacks('iteration_start'), *stages('iteration'), ('assembly, solve', ''),
                                callbacks('iteration_end')],
                  'step end': [callbacks('step_end')]}
        lines = ['Order of execution']
        for block, entries in blocks.items():
            lines.append(f'  {block}')
            lines += [f'    {i}. {name:<33}{value}'.rstrip() for i, (name, value) in enumerate(entries, 1)]
        return lines


def _names(names: Iterable[str]) -> str:
    return ', '.join(names) or '-'


def _wrap_row(cells: Iterable[str], widths: List[int]) -> List[str]:
    """One table row, every cell wrapped within its column."""
    columns = [textwrap.wrap(cell, w, break_long_words=False, break_on_hyphens=False) or [''] for cell, w in
               zip(cells, widths)]
    lines = []
    for i in range(max(len(c) for c in columns)):
        parts = [(c[i] if i < len(c) else '').ljust(w) for c, w in zip(columns, widths)]
        lines.append(('  ' + '  '.join(parts)).rstrip())
    return lines
