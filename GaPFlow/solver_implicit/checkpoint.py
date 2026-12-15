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
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
"""Checkpoints of the implicit solver: data only, in one `.npz` file.

For a restart, set up the same problem again and load the file. The number of processes may differ.

Keys of the file:
    dofs.<name>             nodal values of the DOFs
    fields.<name>           all added fields
    prev.<name>             nodal values of the previous time step
    models.<name>           nodal outputs of models with a stored value (non-pointwise, relaxed, once per step)
    quad.<name>             values at the quad points that the next time step starts from
    callbacks.<name>.<...>  `get_state()` of the callbacks
    counters.<name>         time `t` and number of time steps `step`
    problem.<name>          state of the `Problem` (residuals)
    manifest                callbacks, models and their source code (hash), to warn about changes

Nodal arrays are global and include the ghost nodes. A key that is missing in the file or in the solver gives a
warning only.
"""

import hashlib
import inspect
import json
import os
import warnings
from typing import Dict, Optional, TYPE_CHECKING

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from .model_registry import ModelRegistry
    from .quad_fields import QuadFieldManager
    from .solver import FEMSolver

NDArray = npt.NDArray[np.floating]


def _local_arrays(fields: "QuadFieldManager") -> Dict[str, NDArray]:
    """File key -> array of this rank (view)."""
    stored = [model for model in fields.models.models.values()
              if model.pointwise and model.connected and model.has_state]
    stored_outputs = [name for model in stored for name in model.output_keys]
    nodal = {'dofs': fields.variables, 'fields': fields.added_fields, 'prev': fields.prev_keys,
             'models': fields.nodal_outputs + stored_outputs}
    arrays = {f'{group}.{name}': fields.nf(name) for group, names in nodal.items() for name in names}

    start_values = {name[:-5] for name in fields.prev_keys} | set(stored_outputs)
    arrays |= {f'quad.{name}': fields.qf(name) for name in sorted(start_values) if name in fields.quad_fields}
    return arrays


def _source_hashes(models: "ModelRegistry") -> Dict[str, Optional[str]]:
    def source_hash(fn):
        try:
            return hashlib.sha1(inspect.getsource(fn).encode()).hexdigest()
        except (OSError, TypeError):  # source not available
            return None
    return {key: source_hash(model.fn) for key, model in models.models.items()}


def _flatten(prefix: str, state: dict) -> dict:
    out = {}
    for name, value in state.items():
        key = f'{prefix}.{name}'
        if isinstance(value, dict):
            out |= _flatten(key, value)
            continue
        out[key] = np.asarray(value)
        if out[key].dtype == object:
            raise TypeError(f"checkpoint: '{key}' has type {type(value).__name__}, "
                            "possible are numbers, strings, arrays and lists of numbers")
    return out


def _unflatten(data: dict, prefix: str) -> dict:
    """Nested dict of all entries below `prefix`, scalars as Python objects."""
    out = {}
    for key, value in data.items():
        if not key.startswith(f'{prefix}.'):
            continue
        *path, name = key[len(prefix) + 1:].split('.')
        level = out
        for part in path:
            level = level.setdefault(part, {})
        level[name] = value.item() if value.ndim == 0 else value
    return out


def save_state(solver: "FEMSolver", path: str, problem_state: Optional[dict] = None) -> None:
    """Write a checkpoint (collective).

    Parameters
    ----------
    solver : FEMSolver
        Initialized solver.
    path : str
        File name (`.npz`).
    problem_state : dict, optional
        Further values, returned by `load_state`.
    """
    decomp = solver.domain
    data = {}
    for key, a in _local_arrays(solver.fields).items():
        if key.startswith('quad.'):
            parts = [decomp.gather_global_padded(a_q) for a_q in a]
            data[key] = np.stack(parts) if decomp.rank == 0 else None
        else:
            data[key] = decomp.gather_global_padded(a, solver.fields._is_q2(key.split('.')[1]))

    if decomp.rank == 0:
        for name, callback in solver.callbacks.stateful.items():
            data |= _flatten(f'callbacks.{name}', callback.get_state())
        data |= _flatten('counters', {'t': solver.t, 'step': solver.step})
        data |= _flatten('problem', problem_state or {})
        data['manifest'] = json.dumps({'models': _source_hashes(solver.models),
                                       'callbacks': list(solver.callbacks.stateful)})
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        np.savez(path, **data)


def load_state(solver: "FEMSolver", path: str) -> dict:
    """Restore a checkpoint into an initialized solver (collective). Returns `problem_state`."""
    decomp = solver.domain
    comm = decomp.comm
    fields = solver.fields
    arrays = _local_arrays(fields)
    array_groups = ('dofs', 'fields', 'prev', 'models', 'quad')

    data = {}
    if decomp.rank == 0:
        with np.load(path) as npz:
            data = {key: npz[key] for key in npz.files}
    array_keys = comm.bcast([key for key in data if key.split('.')[0] in array_groups], root=0)
    other = comm.bcast({key: value for key, value in data.items() if key not in array_keys}, root=0)

    callbacks = solver.callbacks.stateful
    manifest = json.loads(other['manifest'].item())
    if decomp.rank == 0:
        saved = set(array_keys) | {f'callbacks.{name}' for name in manifest['callbacks']}
        current = set(arrays) | {f'callbacks.{name}' for name in callbacks}
        _warn_differences(saved, current, manifest['models'], _source_hashes(solver.models))

    def restore(keys):
        for key in keys:
            if key not in array_keys:
                continue
            if key.startswith('quad.'):
                for q, a_q in enumerate(arrays[key]):
                    a_q[:] = decomp.scatter_global_padded(data[key][q] if decomp.rank == 0 else None)
            else:
                arrays[key][:] = decomp.scatter_global_padded(data.get(key), fields._is_q2(key.split('.')[1]))

    restore(key for key in arrays if not key.startswith('quad.'))
    fields.update_quad_values()
    restore(key for key in arrays if key.startswith('quad.'))

    for name, callback in callbacks.items():
        if name in manifest['callbacks']:
            callback.set_state(_unflatten(other, f'callbacks.{name}'))
    counters = _unflatten(other, 'counters')
    solver.t, solver.step = counters['t'], counters['step']
    fields.set_field('t', solver.t)
    return _unflatten(other, 'problem')


def _warn_differences(saved: set, current: set, saved_models: dict, models: dict) -> None:
    only_saved = sorted(key for key in saved - current if not key.startswith('quad.'))
    only_current = sorted(key for key in current - saved if not key.startswith('quad.'))
    changed = sorted(key for key in saved_models.keys() & models.keys() if saved_models[key] != models[key])
    if only_saved:
        warnings.warn(f"checkpoint: {only_saved} are not used by this solver")
    if only_current:
        warnings.warn(f"checkpoint: {only_current} are not in the file and keep their initial values")
    if changed:
        warnings.warn(f"checkpoint: the functions of the models {changed} have changed")
