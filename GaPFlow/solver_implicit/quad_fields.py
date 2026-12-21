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

# flake8: noqa: W503

import re
from typing import Dict, Iterable, List, Optional, Set, TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from muGrid import Field

from .elements import TaylorHoodQ2Q1
from .model_registry import ModelRegistry

if TYPE_CHECKING:
    from ..parallel import DomainDecomposition

NDArray = npt.NDArray[np.floating]

GRADIENT_KEY = re.compile(r'd_d([xy])_(.+)')


class QuadFieldManager:
    """Manages nodal and quadrature fields for Taylor-Hood Q2Q1 assembly.

    Coordinates (`COORDINATES`) and the time `t` are always available, as arguments of models, terms and boundary
    conditions.

    Parameters
    ----------
    elements : TaylorHoodQ2Q1
        Element instance carrying P1 and P2 operators.
    decomp : DomainDecomposition
        Decomposition holding both coarse (_p) and fine (_P2) grid info.
    models : ModelRegistry
        Models of the solver.
    """

    COORDINATES = ('x_physical', 'y_physical', 'x_norm', 'y_norm')

    def __init__(self, elements: TaylorHoodQ2Q1,
                 decomp: "DomainDecomposition",
                 models: ModelRegistry) -> None:

        self.elements = elements
        self.decomp = decomp
        self.models = models
        models.store = self

        self.dx = decomp.dx
        self.dy = decomp.dy

        self.nodal_fields: Dict[str, Field] = {}
        self.quad_fields: Dict[str, Field] = {}

        self.nf = lambda name: self.nodal_fields[name].pg[0]
        self.qf = lambda name: self.quad_fields[name].pg

        self.variables: List[str] = []
        self.added_fields: List[str] = []
        self.nodal_outputs: List[str] = []
        self.prev_keys: List[str] = []
        self._q2_names: Set[str] = set()
        self._removed_dofs: Dict[tuple, Field] = {}

        self.decomp.fc.set_nb_sub_pts('quad', self.elements.Quadrature.nb_points)
        self._deriv_placeholder = self.decomp.fc.real_field('deriv_placeholder', 1, 'quad')

        provided = dict(zip(self.COORDINATES, (decomp.xx, decomp.yy, decomp.xx_norm, decomp.yy_norm))) | {'t': 0.}
        for name, value in provided.items():
            self.nodal_fields[name] = self.decomp.fc.real_field(f'{name}_nodal', 1, 'pixel')
            self.nf(name)[:] = value

    # =========================================================================
    # Initialisation
    # =========================================================================

    def add_dof(self, name: str, grid: str) -> None:
        """Allocate the nodal values of a DOF, see `Equations.add_dof`."""
        if name in self.nodal_fields:
            raise ValueError(f"DOF '{name}': the key is already used by a field")
        field = self._removed_dofs.pop((name, grid), None)
        if field is None:
            collection = self.decomp.fc_P2 if grid == 'Q2' else self.decomp.fc
            field = collection.real_field(f'{name}_nodal', 1, 'pixel')
        self.nodal_fields[name] = field
        self.variables.append(name)
        if grid == 'Q2':
            self._q2_names.add(name)

    def remove_dof(self, name: str) -> None:
        """Remove a DOF, its values are kept for the case that it is added again."""
        grid = 'Q2' if name in self._q2_names else 'Q1'
        self._removed_dofs[name, grid] = self.nodal_fields.pop(name)
        self.variables.remove(name)
        self._q2_names.discard(name)

    def init_quad_fields(self, keys: Iterable[str], node_keys: Iterable[str] = ()) -> None:
        """Allocate everything that the active terms and the models need, after all fields are added.

        Parameters
        ----------
        keys : iterable of str
            Keys needed at the quad points by the active terms.
        node_keys : iterable of str, optional
            Keys needed at the nodes by the boundary conditions.
        """

        fc, fc_P2 = self.decomp.fc, self.decomp.fc_P2
        self.quad_field_keys = self._required_keys(set(keys))
        node_keys = self._required_keys(self.models.node_args() | set(node_keys))

        # ---- Values of the previous time step ----
        self.prev_keys = sorted(name for name in self.quad_field_keys | node_keys if name.endswith('_prev'))
        for name in self.prev_keys:
            collection = fc_P2 if self._is_q2(name) else fc
            self.nodal_fields[name] = collection.real_field(f'{name}_nodal', 1, 'pixel')

        # ---- Quadrature fields ----
        for name in self.quad_field_keys | set(self.variables):
            self.quad_fields[name] = fc.real_field(f'{name}_q', 1, 'quad')

    def _required_keys(self, keys: Set[str]) -> Set[str]:
        """`keys`, the arguments of the models that provide them, and the fields behind gradients and
        previous values."""

        while True:
            new = keys | self.models.args(keys)
            new |= {GRADIENT_KEY.fullmatch(name)[2] for name in new if GRADIENT_KEY.fullmatch(name)}
            new |= {name[:-5] for name in new if name.endswith('_prev')}
            if new == keys:
                return keys
            keys = new

    # =========================================================================
    # Field access  (assembly calls these)
    # transpose from (nb_quad_sq, sq_per_row, sq_per_col) to (nb_sq, nb_quad_sq)
    # =========================================================================

    def _element_for(self, name: str):
        if self._is_q2(name):
            return self.elements.Q2
        return self.elements.Q1

    def _deriv_pg(self, name: str, axis: str) -> NDArray:
        """Derivative of nodal field `name` along `axis` ('x' or 'y') at quad points.
        Returns raw pg shape (nb_quad_sq, Nx-1, Ny-1), trimmed to inner squares."""
        el = self._element_for(name)
        getattr(el, f'd{axis}_operator').apply(self.nodal_fields[name], self._deriv_placeholder)
        return self._deriv_placeholder.pg[..., :-1, :-1] / getattr(self, f'd{axis}')

    def get_quad_sq(self, name: str) -> NDArray:
        """Quadrature values for all squares.
        Returns shape (nb_sq, nb_quad_sq): squares x-major, quad innermost.
        """
        sq = self.quad_fields[name].pg[:, :-1, :-1]
        return sq.transpose(2, 1, 0).reshape(-1, sq.shape[0])

    def get_quad_dx_sq(self, name: str) -> NDArray:
        """d(field)/dx at quad points, shape (nb_sq, nb_quad_sq)."""
        sq = self._deriv_pg(name, 'x')
        return sq.transpose(2, 1, 0).reshape(-1, sq.shape[0])

    def get_quad_dy_sq(self, name: str) -> NDArray:
        """d(field)/dy at quad points, shape (nb_sq, nb_quad_sq)."""
        sq = self._deriv_pg(name, 'y')
        return sq.transpose(2, 1, 0).reshape(-1, sq.shape[0])

    def interpolate_nodal_to_quad(self, name: str) -> None:
        """Interpolate a single nodal field to its quad output field.
        No return, but updates self.quad_fields[name] in-place."""
        el = self._element_for(name)
        el.interpolation_operator.apply(self.nodal_fields[name], self.quad_fields[name])

    # =========================================================================
    # Storage interface of the model layer
    # =========================================================================

    def add_nodal_output(self, name: str) -> None:
        """Allocate the output of a non-pointwise model, stored at the Q1 nodes and used like a field."""
        if name in self.nodal_outputs:
            return
        if name in self.nodal_fields:
            raise ValueError(f"model '{name}': the key is already used by a field")
        self.nodal_fields[name] = self.decomp.fc.real_field(f'{name}_nodal', 1, 'pixel')
        self.nodal_outputs.append(name)

    def add_model_output(self, name: str, node: bool = False, quad: bool = True) -> None:
        """Allocate the fields of a model output, written with `set`.

        Parameters
        ----------
        name : str
            Output key, e.g. 'epsilon' or 'depsilon_dp'.
        node, quad : bool, optional
            Where values are stored, by default only at the quad points.
        """
        fc = self.decomp.fc
        if quad and name not in self.quad_fields:
            self.quad_fields[name] = fc.real_field(f'{name}_q', 1, 'quad')
        if node and name not in self.nodal_fields:
            self.nodal_fields[name] = fc.real_field(f'{name}_nodal', 1, 'pixel')

    def is_field(self, name: str) -> bool:
        """True if `name` is a DOF, a field, or the gradient or previous value of one (or of a model)."""
        gradient = GRADIENT_KEY.fullmatch(name)
        if gradient:
            return gradient[2] in self.nodal_fields
        if name.endswith('_prev'):
            return name[:-5] in self.models.models or self.is_field(name[:-5])
        return name in self.nodal_fields

    def get(self, name: str, loc: str) -> NDArray:
        """Values on this rank: 'node' = Q1 nodes incl. ghosts, 'quad' = (nb_sq, nb_quad_sq)."""
        if loc == 'quad':
            return self._quad_values(name)
        a = self._node_values(name)
        return a[::2, ::2] if self._is_q2(name) else a

    def set(self, name: str, loc: str, values: NDArray) -> None:
        """Write values in the layout of `get`."""
        if loc == 'quad':
            pg = self.quad_fields[name].pg
            nb_quad, nx, ny = pg.shape
            pg[:, :-1, :-1] = values.reshape(ny - 1, nx - 1, nb_quad).transpose(2, 1, 0)
        else:
            self.nf(name)[...] = values

    def _is_q2(self, name: str) -> bool:
        gradient = GRADIENT_KEY.fullmatch(name)
        return (gradient[2] if gradient else name).removesuffix('_prev') in self._q2_names

    def _quad_values(self, name: str) -> NDArray:
        """Stored quad values, else computed from the nodal values or by the model."""
        if name in self.quad_fields:
            return self.get_quad_sq(name)
        if name in self.nodal_fields:
            self._element_for(name).interpolation_operator.apply(self.nodal_fields[name], self._deriv_placeholder)
            sq = self._deriv_placeholder.pg[:, :-1, :-1]
            return sq.transpose(2, 1, 0).reshape(-1, sq.shape[0])
        gradient = GRADIENT_KEY.fullmatch(name)
        if gradient and gradient[2] in self.nodal_fields:
            return getattr(self, f'get_quad_d{gradient[1]}_sq')(gradient[2])
        model = self.models.provider(name)
        if model is not None:
            return self.models.evaluate(model.key, 'quad')[name]
        raise KeyError(f"no quad values of '{name}', stored: {sorted(self.quad_fields)}")

    def _node_values(self, name: str) -> NDArray:
        """Nodal values on the own grid of `name` incl. ghosts; gradients as central differences, one-sided at the
        non-periodic sides (Q2: second order, the gradient of the boundary element)."""
        if name in self.nodal_fields:
            return self.nf(name)
        gradient = GRADIENT_KEY.fullmatch(name)
        if gradient and gradient[2] in self.nodal_fields:
            axis, base = gradient.groups()
            q2 = self._is_q2(base)
            g, i, d = 2 if q2 else 1, 'xy'.index(axis), self.decomp
            low, high = (d.bc_at_W, d.bc_at_E) if axis == 'x' else (d.bc_at_S, d.bc_at_N)
            a = self.nf(base)
            inner = [slice(None)] * 2
            inner[i] = slice(g if low else 0, a.shape[i] - g if high else None)
            spacing = getattr(self, f'd{axis}') / (2 if q2 else 1)
            gradient = np.gradient(a[tuple(inner)], spacing, axis=i, edge_order=2 if q2 else 1)
            width = [(0, 0)] * 2
            width[i] = (g if low else 0, g if high else 0)
            return np.pad(gradient, width, mode='edge')
        model = self.models.provider(name)
        if model is not None:
            return self.models.evaluate(model.key, 'node')[name]
        if name in self.quad_fields:  # derivative that is zero
            return np.zeros(self.decomp.local_shape_padded)
        raise KeyError(f"no nodal values of '{name}', stored: {sorted(self.nodal_fields)}")

    # =========================================================================
    # User access to nodal fields
    # =========================================================================

    def get_field(self, name: str, gather: bool = False, grid: Optional[str] = None) -> Optional[NDArray]:
        """Copy of the nodal values of a field, of its gradient ('d_dx_p') or of a model.

        Parameters
        ----------
        name : str
            Field key.
        gather : bool, optional
            False: values of this rank. True: global array on rank 0, None on the others (collective).
        grid : str, optional
            'Q1': values at the Q1 nodes. 'Q2': values at the Q2 nodes; Q1 fields interpolated with the Q1 shape
            functions, pointwise models evaluated there from their arguments. By default the own grid of the field
            (`jx`, `jy`: Q2).
        """
        return self._get_field(name, gather, grid, padded=False)

    def _get_field(self, name: str, gather: bool, grid: Optional[str], padded: bool) -> Optional[NDArray]:
        """`get_field`, with `padded`: incl. the ghost nodes."""
        if grid not in (None, 'Q1', 'Q2'):
            raise ValueError(f"grid must be 'Q1' or 'Q2', not {grid!r}")
        q2 = grid == 'Q2' or (self._is_q2(name) and grid != 'Q1')
        a = self._q2_values(name) if q2 else self.get(name, 'node')
        if not padded:
            g = 2 if q2 else 1
            n = self.decomp.nb_subdomain_grid_pts_P2 if q2 else self.decomp.nb_subdomain_grid_pts
            a = a[g:g + n[0], g:g + n[1]]
        if not gather:
            return a.copy()
        return self.decomp.gather_global_padded(a, q2) if padded else self.decomp.gather_global(a, q2)

    def _q2_values(self, name: str) -> NDArray:
        """Values at the Q2 nodes incl. ghosts: Q2 fields as stored, Q1 fields interpolated, pointwise models
        evaluated from their arguments at the Q2 nodes. Interpolated: without the outer Q2 ghost layer at the upper
        sides."""
        if self._is_q2(name):
            return self._node_values(name)
        model = None if self.is_field(name) else self.models.provider(name)
        if model is not None:
            return model.evaluate([self._q2_values(arg) for arg in model.args])[name]
        return self._interpolate_to_q2(self.get(name, 'node'))

    def _interpolate_to_q2(self, a: NDArray) -> NDArray:
        """Q1 nodal values (padded) at the Q2 nodes of the squares between them, with the Q1 shape functions."""
        q1, q2 = self.elements.Q1, self.elements.Q2
        N = np.array([[f(x, y) for f in q1._N_funcs] for x, y in q2.square_node_offsets / 2])  # (Q2 node, Q1 node)
        nx, ny = a.shape
        nodes = np.stack([a[ox:nx - 1 + ox, oy:ny - 1 + oy] for ox, oy in q1.square_node_offsets])
        values = np.einsum('pk,kij->pij', N, nodes)
        out = np.empty((2 * nx - 1, 2 * ny - 1))
        for (ox, oy), v in zip(q2.square_node_offsets, values):
            out[ox:ox + 2 * (nx - 1):2, oy:oy + 2 * (ny - 1):2] = v
        return out

    def add_field(self, name: str, value, scatter: bool = False) -> None:
        """Add a field at the Q1 nodes, as argument of terms and models. Parameters as in `set_field`."""
        if name in self.nodal_fields:
            raise ValueError(f"field '{name}' already exists")
        self.nodal_fields[name] = self.decomp.fc.real_field(f'{name}_nodal', 1, 'pixel')
        self.added_fields.append(name)
        self.set_field(name, value, scatter=scatter)

    def set_field(self, name: str, value, scatter: bool = False) -> None:
        """Set a nodal field on its own grid (`jx`, `jy`: Q2).

        Parameters
        ----------
        name : str
            Field key.
        value : float or NDArray
            Number or array.
        scatter : bool, optional
            False: `value` is the local array of this rank.
            True: `value` is the global array, taken from rank 0 and ignored on the others (collective).
        """
        self._set_field(name, value, scatter, padded=False)

    def _set_field(self, name: str, value, scatter: bool, padded: bool) -> None:
        """`set_field`, with `padded`: `value` includes the ghost nodes; those at the non-periodic sides get the value of
        the boundary node."""
        d = self.decomp
        comm = d.comm
        q2 = self._is_q2(name)
        a = self.nf(name)

        shape = comm.bcast(np.shape(value), root=0) if scatter else np.shape(value)
        if shape == ():
            a[...] = comm.bcast(value, root=0) if scatter else value
            return

        g = 2 if q2 else 1
        if scatter:
            expected = d.nb_domain_grid_pts_P2 if q2 else d.nb_domain_grid_pts
        else:
            expected = d.nb_subdomain_grid_pts_P2 if q2 else d.nb_subdomain_grid_pts
        if padded:
            expected = tuple(n + 2 * g for n in expected)
        if shape != expected:
            raise ValueError(f"'{name}': shape {shape}, expected {expected} ({'global' if scatter else 'local'})")

        if scatter:
            value = d.scatter_global_padded(value, q2) if padded else d.scatter_global(value, q2)

        if padded:
            a[...] = value
        else:
            a[g:-g, g:-g] = value
        self.update_ghosts(name)

    def update_ghosts(self, name: str) -> None:
        """Exchange the ghosts of a nodal field between ranks and at periodic sides. At the other sides they get the value
        of the boundary node."""
        q2 = self._is_q2(name)
        if q2:
            self.decomp.exchange_ghosts_P2(self.nodal_fields[name])
        else:
            self.decomp.exchange_ghosts(self.nodal_fields[name])
        a = self.nf(name)
        for ghost, inner in self.decomp.physical_ghosts(2 if q2 else 1):
            a[ghost] = a[inner]

    # =========================================================================
    # Newton scatter / gather  (solver calls these)
    # =========================================================================

    def get_nodal_sol_val(self, var: str) -> NDArray:
        """Extract inner nodal values as a flat vector for the Newton solve.
        """
        return self.nodal_fields[var].p[0].flatten(order='F')

    def set_nodal_sol_val(self, var: str, values: NDArray) -> None:
        """Scatter Newton solution vector back to the nodal field inner region.
        """
        self.nodal_fields[var].p[0] = values.reshape(
            self.nodal_fields[var].p[0].shape, order='F')

    # =========================================================================
    # Field updates  (called once per Newton step)
    # =========================================================================

    def update_quad_fields(self) -> None:
        """Update the models and all quad fields from the nodal fields."""
        self._update('iteration')

    def update_step_models(self) -> None:
        """Update the models with `update='step'`, at the beginning of a time step."""
        if self.models.has_step_models():
            self._update('step')

    def init_prev_values(self) -> None:
        """Previous values for the first evaluation of the models, which may have them as arguments. The start value for
        previous values of a model (`rho_prev`) has to be set in a callback 'pre_run'."""
        for name in self.prev_keys:
            if name[:-5] in self.nodal_fields:
                self.nf(name)[:] = self.nf(name[:-5])
            if name in self.quad_fields:
                self.interpolate_nodal_to_quad(name)

    def init_models(self) -> None:
        """First evaluation, for the initial condition. Non-pointwise models with `update='step'` keep their
        initial value (own previous value at the first time step)."""
        self.models.update('node_args')
        self.models.update('non_pointwise', 'iteration')
        self._update_fields_and_gradients()
        self.models.update('node')
        self.models.update('quad')

    def update_quad_values(self) -> None:
        """Quad values for the current nodal values, after loading a checkpoint."""
        self._update_fields_and_gradients()
        self.models.update('quad')

    def _update(self, when: str) -> None:
        self.models.update('node_args', when)
        self.models.update('non_pointwise', when)
        self._update_fields_and_gradients()
        self.models.update('node', when)
        self.models.update('quad', when)

    def _update_fields_and_gradients(self) -> None:
        """Quad values of everything that is stored at the nodes, and of the gradients."""

        for name in (*self.COORDINATES, 't', *self.variables, *self.added_fields, *self.nodal_outputs):
            if name in self.quad_fields:
                self.interpolate_nodal_to_quad(name)

        for name in self.quad_field_keys:
            gradient = GRADIENT_KEY.fullmatch(name)
            if gradient:
                self.qf(name)[..., :-1, :-1] = self._deriv_pg(gradient[2], gradient[1])

    def collect_quad_fields(self) -> dict:
        return {name: self.get_quad_sq(name) for name in self.quad_fields}

    def store_prev_values(self) -> None:
        """Store current values for time derivatives."""
        nodal = {name: self._node_values(name[:-5]).copy() for name in self.prev_keys}
        for name in self.prev_keys:
            self.nf(name)[:] = nodal[name]
            if name in self.quad_fields:
                self.qf(name)[:] = self.qf(name[:-5])
