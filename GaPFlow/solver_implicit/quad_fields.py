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
from typing import Dict, List, Optional, Set, TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from muGrid import Field
from scipy.ndimage import zoom

from .elements import TaylorHoodQ2Q1
from .fieldspec import NODAL_P1, NODAL_P2, QUAD_FIELD_REGISTRY, resolve_source, categorize_registry_fields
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
    energy : bool
        Whether the energy equation is active.
    variables : list of str
        Newton variables in order, e.g. ['jx', 'jy', 'rho'] or with 'E'.
    elements : TaylorHoodQ2Q1
        Element instance carrying P1 and P2 operators.
    decomp : DomainDecomposition
        Decomposition holding both coarse (_p) and fine (_P2) grid info.
    """

    def __init__(self, problem: "Problem",
                 energy: bool,
                 cavitation: bool,
                 variables: List[str],
                 add_fields: List[str],
                 elements: TaylorHoodQ2Q1,
                 decomp: "DomainDecomposition",
                 terms: list,
                 models: ModelRegistry) -> None:

        self.problem = problem
        self.energy = energy
        self.cavitation = cavitation
        self.variables = variables
        self.add_fields = add_fields
        self.elements = elements
        self.decomp = decomp
        self.terms = terms
        self.models = models

        self.dx = problem.grid['dx']
        self.dy = problem.grid['dy']

        self.nodal_fields: Dict[str, Field] = {}
        self.quad_fields: Dict[str, Field] = {}

        self.nf = lambda name: self.nodal_fields[name].pg[0]
        self.qf = lambda name: self.quad_fields[name].pg

        self._init_fields()

    # =========================================================================
    # Initialisation
    # =========================================================================

    def _init_fields(self) -> None:
        """Initialize nodal and quadrature fields based on active terms."""

        fc = self.decomp.fc
        self._reg_nodal, self._reg_scalar, self._reg_computed = categorize_registry_fields()
        self.nodal_field_keys, self.quad_field_keys, self.der_field_keys = self._needed_fields()

        # ---- P1 nodal fields ----
        for name in NODAL_P1 + self.add_fields + list(self.nodal_field_keys):
            self.nodal_fields[name] = fc.real_field(f'{name}_nodal', 1, 'pixel')

        # ---- P2 nodal fields ----
        fc_P2 = self.decomp.fc_P2
        for name in NODAL_P2:
            if name in self.variables:
                self.nodal_fields[name] = fc_P2.real_field(f'{name}_nodal', 1, 'pixel')

        # ---- Values of the previous time step ----
        self.prev_keys = sorted(name for name in self.quad_field_keys if name.endswith('_prev'))
        for name in self.prev_keys:
            collection = fc_P2 if self._is_q2(name) else fc
            self.nodal_fields[name] = collection.real_field(f'{name}_nodal', 1, 'pixel')

        # ---- Quadrature fields ----
        nb_quad_sq = self.elements.Quadrature.nb_points
        fc.set_nb_sub_pts('quad', nb_quad_sq)

        for name in self.quad_field_keys | set(self.variables):
            self.quad_fields[name] = fc.real_field(f'{name}_q', 1, 'quad')

        self._deriv_placeholder = fc.real_field('deriv_placeholder', 1, 'quad')

    def _add_dependent_fields(self, keys: Set[str]) -> Set[str]:
        """Recursively add dependent fields for computed fields in keys.
        E.g. U_bot is not directly needed by any term, but is an argument for tau_xz."""

        result = set(keys)
        frontier = set(keys)
        while frontier:
            new = set()
            for name in frontier:
                entry = QUAD_FIELD_REGISTRY.get(name)
                if entry and entry['type'] == 'computed':
                    new |= {a for a in entry.get('args', []) if a not in result}
            result |= new
            frontier = new
        return result

    def _needed_fields(self) -> tuple[Set[str], Set[str], Set[str]]:
        """Collect all keys of fields to initialize.
        Nodal fields are always in the registry while the derivatives,
        which are part of the overall quad fields, are not."""

        plain, der = collect_required_fields(self.terms)
        for name in self.models.args:
            gradient = GRADIENT_KEY.fullmatch(name)
            if gradient:
                der.add(name)
            plain.add(gradient[2] if gradient else name)
        plain = self._add_dependent_fields(plain)
        plain |= {name[:-5] for name in plain if name.endswith('_prev')}

        nodal_fields = {name for name in plain if name in self._reg_nodal}
        quad_fields = plain | der

        return nodal_fields, quad_fields, der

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

    def add_model_output(self, name: str, node: bool = False) -> None:
        """Allocate the fields of a model output, written with `set`.

        Parameters
        ----------
        name : str
            Output key, e.g. 'epsilon' or 'depsilon_dp'.
        node : bool, optional
            Also store nodal values, by default only quad values.
        """
        fc = self.decomp.fc
        if name not in self.quad_fields:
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
        return name in self.nodal_fields or name in QUAD_FIELD_REGISTRY

    def get(self, name: str, loc: str) -> NDArray:
        """Values on this rank: 'node' = Q1 nodes incl. ghosts, 'quad' = (nb_sq, nb_quad_sq)."""
        if loc == 'quad':
            return self.get_quad_sq(name)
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

    def _node_values(self, name: str) -> NDArray:
        """Nodal values on the own grid of `name` incl. ghosts; gradients as central differences."""
        if name in self.nodal_fields:
            return self.nf(name)
        if name in self._reg_scalar:
            return np.full(self.decomp.local_shape_padded,
                           resolve_source(self.problem, QUAD_FIELD_REGISTRY[name]['source']))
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

        for ghost, inner in self._physical_ghosts(g):
            a[ghost] = value[ghost] if padded else a[inner]

    def _physical_ghosts(self, g: int) -> list:
        """Slices (ghost layers, adjacent inner layer) at the non-periodic boundaries of this rank,
        x sides first."""
        d = self.decomp
        full = np.s_[:]
        low, first = np.s_[:g], np.s_[g:g + 1]
        high, last = np.s_[-g:], np.s_[-g - 1:-g]
        sides = [(d.bc_at_W, (low, full), (first, full)),
                 (d.bc_at_E, (high, full), (last, full)),
                 (d.bc_at_S, (full, low), (full, first)),
                 (d.bc_at_N, (full, high), (full, last))]
        return [(ghost, inner) for active, ghost, inner in sides if active]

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
        for name in self.nodal_field_keys:
            self.nf(name)[:] = resolve_source(p, QUAD_FIELD_REGISTRY[name]['source'])
        eos_args = (p.q[0], p.topo.h) if p.pressure.takes_h else (p.q[0],)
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
            self.interpolate_nodal_to_quad(name)

    # =========================================================================
    # Field updates  (called once per Newton step)
    # =========================================================================

    def update_physics(self, it: int = 0, **kwargs) -> None:
        """Update physics model fields after solution field update."""
        p = self.problem

        # sync p to pressure module
        p_nodal = self.nf('p')
        self.problem.pressure.pressure[:] = p_nodal

        self.sync_to_problem_q()

        # height update (needs updated p in pressure module)
        p.topo.update(it, **kwargs)

        # viscosity
        dp_dx = np.gradient(p_nodal, self.dx, axis=0)
        dp_dy = np.gradient(p_nodal, self.dy, axis=1)
        p.viscosity.update(p_nodal, dp_dx, dp_dy,
                           p.topo.h,
                           p.geo['U_bot'], p.geo['V_bot'],
                           p.geo['U_top'], p.geo['V_top'])

        # energy
        if self.energy:
            p.energy.update_temperature()

    def _call_computed(self, name, field_getter):
        entry = QUAD_FIELD_REGISTRY[name]
        func = resolve_source(self.problem, entry['source'])
        args = tuple(field_getter(a) for a in entry['args'])
        return self._apply_2d_vmap(func, *args)

    def _apply_2d_vmap(self, func, *args):
        shape = args[0].shape
        args_2d = [a.reshape(shape[0], -1) for a in args]
        return func(*args_2d).reshape(shape)

    def update_quad_fields(self) -> None:
        """Update all quad fields from nodal fields and physics methods.
        - nodal fields: copy and interpolate
        - scalar fields: broadcast from source
        - derivative fields: compute from nodal values
        - computed fields: call physics method with quad field arguments
        """

        p = self.problem
        s = np.s_[..., :-1, :-1]
        q = lambda name: self.quad_fields[name].pg[s]
        apply = self._apply_2d_vmap

        # Nodal fields - update
        for name in self.nodal_field_keys:
            self.nf(name)[:] = resolve_source(p, QUAD_FIELD_REGISTRY[name]['source'])

        # Nodal fields - interpolate to quad
        for name in self.nodal_field_keys | set(self.variables):
            self.interpolate_nodal_to_quad(name)

        # Scalar Broadcast
        for name in self.quad_field_keys:
            if name in self._reg_scalar:
                self.qf(name)[:] = resolve_source(p, QUAD_FIELD_REGISTRY[name]['source'])

        # Derivative fields
        for name in self.der_field_keys:
            if name.startswith('d_dx_'):
                q(name)[:] = self._deriv_pg(name[5:], 'x')
            elif name.startswith('d_dy_'):
                q(name)[:] = self._deriv_pg(name[5:], 'y')

        # Models
        self.models.update('node')
        self.models.update('quad')

        # Computed fields
        for name in self._reg_computed:
            if name in self.quad_field_keys:
                entry = QUAD_FIELD_REGISTRY[name]
                func = resolve_source(p, entry['source'])
                args = tuple(q(a) for a in entry['args'])
                q(name)[:] = apply(func, *args)

        # Hardcoded quad fields
        if 'xi' in self.variables and not self.problem.fem_solver['equations']['reynolds']:
            self._update_oss_quad_fields(q)
        if self.problem.fem_solver['stabilization']['fc']:
            self._update_fc_quad_fields(q)
        if self.problem.fem_solver['equations']['reynolds']:
            if self.problem.fem_solver['stabilization']['mass_supg']:
                self._update_reynolds_upg_quad_fields(q)
        elif self.problem.fem_solver['stabilization']['mass_supg']:
            self._update_mass_upg_quad_fields(q)

    def _update_oss_quad_fields(self, q) -> None:
        """Compute OSS stabilisation fields (a_vec, tau, one_minus_theta) at quad points."""
        rho_l = self.problem.prop['rho_l']
        geo = self.problem.geo
        U_m = 0.5 * (geo['U_bot'] + geo['U_top'])
        V_m = 0.5 * (geo['V_bot'] + geo['V_top'])

        a_vec_x = rho_l * U_m
        a_vec_y = rho_l * V_m
        q('a_vec_x')[:] = a_vec_x
        q('a_vec_y')[:] = a_vec_y

        norm_a = np.sqrt(a_vec_x**2 + a_vec_y**2)
        h_elem = min(self.dx, self.dy)
        if self.problem.fem_solver.get('oss_tau_pointwise', True):
            tau = h_elem / (2.0 * np.maximum(norm_a, 0.1))
        else:
            tau = 1.0 / (2.0 / h_elem * max(float(norm_a.mean()), 0.1))

        alpha = self.problem.fem_solver['stabilization']['oss_alpha']
        q('tau_a_x')[:] = alpha * tau * a_vec_x
        q('tau_a_y')[:] = alpha * tau * a_vec_y

    def _update_fc_quad_fields(self, q) -> None:
        """Compute flux-capturing diffusion coefficient fc_tau at quad points."""
        h_elem = min(self.dx, self.dy)
        beta = self.problem.fem_solver['stabilization']['fc_beta']

        R_mass = (
            -(
                (1 - q('theta')) * (q('d_dx_jx') + q('d_dy_jy'))
                - q('jx') * q('d_dx_theta')
                - q('jy') * q('d_dy_theta')
                + (1 - q('theta')) / q('h') * (q('d_dx_h') * q('jx') + q('d_dy_h') * q('jy'))
            )
            - (q('rho') * (1 - q('theta')) - q('rho_prev') * (1 - q('theta_prev'))) / self.problem.numerics['dt']
        )

        q('fc_tau')[:] = (h_elem**2 / 2.0) * beta * np.abs(R_mass) * 1e05

    def _update_reynolds_upg_quad_fields(self, q) -> None:
        """Compute UPG stabilization coefficient tau_upg at quad points."""
        geo = self.problem.geo
        U = 0.5 * (geo['U_bot'] + geo['U_top'])
        alpha = self.problem.fem_solver['stabilization']['mass_supg_factor']
        q('tau_upg')[:] = 0.5 * alpha * self.dx * np.sign(U)

    def _update_mass_upg_quad_fields(self, q) -> None:
        """Compute UPG stabilization coefficients f_x, f_y at quad points."""
        alpha = self.problem.fem_solver['stabilization']['mass_supg_factor']
        upg_type = self.problem.fem_solver['stabilization']['mass_supg_type']

        if upg_type == 'flux':
            q('f_x')[:] = 0.5 * alpha * self.dx * np.sign(q('jx'))
            q('f_y')[:] = 0.5 * alpha * self.dy * np.sign(q('jy'))
        else:
            geo = self.problem.geo
            U = 0.5 * (geo['U_bot'] + geo['U_top'])
            V = 0.5 * (geo['V_bot'] + geo['V_top'])
            q('f_x')[:] = 0.5 * alpha * self.dx * np.sign(U)
            q('f_y')[:] = 0.5 * alpha * self.dy * np.sign(V)

    def collect_quad_fields(self) -> dict:
        return {name: self.get_quad_sq(name) for name in self.quad_fields}

    def store_prev_values(self) -> None:
        """Store current values for time derivatives."""
        nodal = {name: self._node_values(name[:-5]).copy() for name in self.prev_keys}
        for name in self.prev_keys:
            self.nf(name)[:] = nodal[name]
            self.qf(name)[:] = self.qf(name[:-5])
