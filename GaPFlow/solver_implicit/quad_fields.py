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
from scipy.ndimage import zoom

from .elements import TaylorHoodQ2Q1
from .fieldspec import NODAL_P1, NODAL_P2
from .model_registry import ModelRegistry
from .terms import collect_required_fields


if TYPE_CHECKING:
    from ..problem import Problem
    from ..parallel import DomainDecomposition

NDArray = npt.NDArray[np.floating]

GRADIENT_KEY = re.compile(r'd_d([xy])_(.+)')


class QuadFieldManager:
    """Manages nodal and quadrature fields for Taylor-Hood Q2Q1 assembly.

    Parameters
    ----------
    problem : Problem
        Problem instance (coarse-grid state, physics models).
    variables : list of str
        Newton variables in order, e.g. ['jx', 'jy', 'rho'] or with 'E'.
    elements : TaylorHoodQ2Q1
        Element instance carrying P1 and P2 operators.
    decomp : DomainDecomposition
        Decomposition holding both coarse (_p) and fine (_P2) grid info.
    """

    def __init__(self, problem: "Problem",
                 cavitation: bool,
                 variables: List[str],
                 add_fields: List[str],
                 elements: TaylorHoodQ2Q1,
                 decomp: "DomainDecomposition",
                 terms: list,
                 models: ModelRegistry) -> None:

        self.problem = problem
        self.cavitation = cavitation
        self.variables = variables
        self.add_fields = add_fields
        self.elements = elements
        self.decomp = decomp
        self.terms = terms
        self.models = models
        models.store = self

        self.dx = problem.grid['dx']
        self.dy = problem.grid['dy']

        self.nodal_fields: Dict[str, Field] = {}
        self.quad_fields: Dict[str, Field] = {}

        self.nf = lambda name: self.nodal_fields[name].pg[0]
        self.qf = lambda name: self.quad_fields[name].pg

        self._init_dofs()

    # =========================================================================
    # Initialisation
    # =========================================================================

    def _init_dofs(self) -> None:
        """Nodal fields of the DOFs."""

        fc, fc_P2 = self.decomp.fc, self.decomp.fc_P2
        fc.set_nb_sub_pts('quad', self.elements.Quadrature.nb_points)
        self._deriv_placeholder = fc.real_field('deriv_placeholder', 1, 'quad')

        for name in NODAL_P1 + self.add_fields:
            self.nodal_fields[name] = fc.real_field(f'{name}_nodal', 1, 'pixel')
        for name in NODAL_P2:
            if name in self.variables:
                self.nodal_fields[name] = fc_P2.real_field(f'{name}_nodal', 1, 'pixel')

        self.added_fields: List[str] = []
        self.nodal_outputs: List[str] = []
        self.prev_keys: List[str] = []

    def init_quad_fields(self, extra_keys: Iterable[str] = ()) -> None:
        """Allocate everything that the active terms and the models need, after all fields are added.

        Parameters
        ----------
        extra_keys : iterable of str, optional
            Further keys needed at the quad points.
        """

        fc, fc_P2 = self.decomp.fc, self.decomp.fc_P2
        plain, der = collect_required_fields(self.terms)
        self.quad_field_keys = self._required_keys(plain | der | set(extra_keys))
        node_keys = self._required_keys(self.models.node_args())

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
        return (gradient[2] if gradient else name).removesuffix('_prev') in NODAL_P2

    def _quad_values(self, name: str) -> NDArray:
        """Stored quad values, else (arguments of models evaluated on request) computed from the nodal values."""
        if name in self.quad_fields:
            return self.get_quad_sq(name)
        if name in self.nodal_fields:
            self._element_for(name).interpolation_operator.apply(self.nodal_fields[name], self._deriv_placeholder)
            sq = self._deriv_placeholder.pg[:, :-1, :-1]
            return sq.transpose(2, 1, 0).reshape(-1, sq.shape[0])
        gradient = GRADIENT_KEY.fullmatch(name)
        if gradient and gradient[2] in self.nodal_fields:
            return getattr(self, f'get_quad_d{gradient[1]}_sq')(gradient[2])
        raise KeyError(f"no quad values of '{name}', stored: {sorted(self.quad_fields)}")

    def _node_values(self, name: str) -> NDArray:
        """Nodal values on the own grid of `name` incl. ghosts; gradients as central differences."""
        if name in self.nodal_fields:
            return self.nf(name)
        gradient = GRADIENT_KEY.fullmatch(name)
        if gradient and gradient[2] in self.nodal_fields:
            axis, base = gradient.groups()
            spacing = getattr(self, f'd{axis}') / (2 if self._is_q2(base) else 1)
            return np.gradient(self.nf(base), spacing, axis='xy'.index(axis))
        values = self.models.node_values(name)
        if values is not None:
            return values
        raise KeyError(f"no nodal values of '{name}', stored: {sorted(self.nodal_fields)}")

    # =========================================================================
    # User access to nodal fields
    # =========================================================================

    def get_field(self, name: str, gather: bool = False, padded: bool = False,
                  grid: Optional[str] = None) -> Optional[NDArray]:
        """Copy of the nodal values of a field, of its gradient ('d_dx_p') or of a model.

        Parameters
        ----------
        name : str
            Field key.
        gather : bool, optional
            False: values of this rank. True: global array on rank 0, None on the others (collective).
        padded : bool, optional
            Include the ghost nodes, by default False.
        grid : str, optional
            'Q1': values at the Q1 nodes. By default the own grid of the field (`jx`, `jy`: Q2).
        """
        q2 = self._is_q2(name) and grid != 'Q1'
        a = self._node_values(name) if q2 else self.get(name, 'node')
        if not padded:
            g = 2 if q2 else 1
            a = a[g:-g, g:-g]
        if not gather:
            return a.copy()
        return self.decomp.gather_global_padded(a, q2) if padded else self.decomp.gather_global(a, q2)

    def add_field(self, name: str, value, scatter: bool = False, padded: bool = False) -> None:
        """Add a field at the Q1 nodes, as argument of terms and models. Parameters as in `set_field`."""
        if name in self.nodal_fields:
            raise ValueError(f"field '{name}' already exists")
        self.nodal_fields[name] = self.decomp.fc.real_field(f'{name}_nodal', 1, 'pixel')
        self.added_fields.append(name)
        self.set_field(name, value, scatter=scatter, padded=padded)

    def set_field(self, name: str, value, scatter: bool = False, padded: bool = False) -> None:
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
        padded : bool, optional
            True: `value` includes the ghost nodes, they are kept at the non-periodic boundaries.
            False: zero gradient there.
        """
        d = self.decomp
        comm = d._mpi_comm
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

        if q2:
            d.exchange_ghosts_P2(self.nodal_fields[name])
        else:
            d.exchange_ghosts(self.nodal_fields[name])

        for ghost, inner in d.physical_ghosts(g):
            a[ghost] = value[ghost] if padded else a[inner]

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
    # Sync gate: fine-grid jx/jy → problem.q  (for output / BCs)
    # =========================================================================

    def sync_to_problem_q(self) -> None:
        """Sync FEM-owned nodal fields back to problem.q."""
        p = self.problem
        p.q[0] = self.get('rho', 'node')
        base_slots = len(self.variables) - len(self.add_fields)
        if 'jx' in self.variables:
            p.q[1] = self.nf('jx')[::2, ::2]
        if 'jy' in self.variables:
            p.q[2] = self.nf('jy')[::2, ::2]
        for i, name in enumerate(self.add_fields):
            p.q[base_slots + i] = self.nf(name)

    def sync_from_problem_q(self) -> None:
        """Initial state copy of problem.q to FEM-owned nodal fields."""
        p = self.problem

        # P1 fields
        self.nf('h')[:] = self.nf('h_init') + self.nf('h_rigid')
        eos_args = (p.q[0], self.nf('h')) if p.pressure.takes_h else (p.q[0],)
        self.nf('p')[:] = p.pressure.p_from_rho(*eos_args)
        self.problem.pressure.pressure[:] = self.nf('p')

        base_slots = len(self.variables) - len(self.add_fields)
        for i, name in enumerate(self.add_fields):
            self.nf(name)[:] = p.q[base_slots + i]

        # P2 fields
        if 'jx' in self.variables or 'jy' in self.variables:
            Nx_p, Ny_p = self.decomp.local_shape_padded
            Nx_P2, Ny_P2 = self.decomp.local_shape_padded_P2
            zoom_factors = (Nx_P2 / Nx_p, Ny_P2 / Ny_p)
            if 'jx' in self.variables:
                self.nf('jx')[:] = zoom(p.q[1], zoom_factors, order=1)
            if 'jy' in self.variables:
                self.nf('jy')[:] = zoom(p.q[2], zoom_factors, order=1)

        # Initial '_prev' values, for models that take them as argument
        for name in self.prev_keys:
            base = name[:-5]
            if base == 'rho':
                self.nf(name)[:] = p.q[0]
            elif base in self.nodal_fields:
                self.nf(name)[:] = self.nf(base)
            else:
                continue
            if name in self.quad_fields:
                self.interpolate_nodal_to_quad(name)

    # =========================================================================
    # Field updates  (called once per Newton step)
    # =========================================================================

    def sync_to_problem(self) -> None:
        """Update the solution and the pressure of the problem after a solution field update."""
        self.problem.pressure.pressure[:] = self.nf('p')
        self.sync_to_problem_q()

    def update_quad_fields(self) -> None:
        """Update the models and all quad fields from the nodal fields."""
        self._update('iteration')

    def update_step_models(self) -> None:
        """Update the models with `update='step'`, at the beginning of a time step."""
        if self.models.has_step_models():
            self._update('step')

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

        for name in self.variables + self.added_fields + self.nodal_outputs:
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
