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
"""Boundary conditions of the implicit solver."""
"""Boundary conditions of the implicit solver, applied to the DOFs at the boundary nodes.

- Dirichlet ('D'): the value is written into the DOF, the row of its residual is replaced by `dq = 0`.
- Neumann ('N'): the row is kept. The terms with `ibp=True` get their boundary part -(N_i * fun * n); in the row of
  the DOF itself its outward normal derivative is the given value.
- Switched per node (`where`): Dirichlet and Neumann nodes on one side, frozen for a time step. The boundary part is
  assembled on the full side, the rows of the Dirichlet nodes are overwritten.
"""
import copy
import inspect
from typing import Callable, Dict, List, NamedTuple, Set, Tuple, Union, TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from ..bc import BND_IDX, offset_to_slice
from .elements import TaylorHoodQ2Q1
from .quad_fields import GRADIENT_KEY

if TYPE_CHECKING:
    from .assembly import Assembly
    from .quad_fields import QuadFieldManager
    from .terms import Dof, Term

NDArray = npt.NDArray[np.floating]

# Order in which Dirichlet values are written: at the corners W/E wins over S/N
WRITE_ORDER = ('S', 'N', 'W', 'E')


class Switched(NamedTuple):
    """Condition switched per node: `then` where `where` is True, otherwise `otherwise`."""
    where: Callable
    then: tuple
    otherwise: tuple


class BoundaryConditions:
    """Boundary conditions of all DOFs.

    Parameters
    ----------
    fields : QuadFieldManager
        Fields and models, possible arguments of the functions.
    """

    def __init__(self, fields: "QuadFieldManager") -> None:
        self.fields = fields
        self.decomp = fields.decomp
        self.conditions: Dict[Tuple[str, str], Union[tuple, Switched]] = {}
        # (dof, side) -> arrays along the side incl. ghosts, on this rank's own sides
        self.dirichlet: Dict[Tuple[str, str], npt.NDArray[np.bool_]] = {}  # Dirichlet nodes, frozen for a time step
        self.dirichlet_values: Dict[Tuple[str, str], NDArray] = {}
        self.neumann_values: Dict[Tuple[str, str], NDArray] = {}  # Neumann branch on the full side
        self._where: Dict[Tuple[str, str], npt.NDArray[np.bool_]] = {}
        self._grids: Dict[str, str] = {}

    @property
    def sides(self) -> List[str]:
        """Sides of the domain that are not periodic."""
        return [side for side in BND_IDX if not self._is_periodic(side)]

    @property
    def own_sides(self) -> List[str]:
        """Non-periodic sides of this rank."""
        return [side for side in self.sides if self.decomp.owns_boundary(side)]

    def _is_periodic(self, side: str) -> bool:
        return self.decomp.periodic_x if side in ('W', 'E') else self.decomp.periodic_y

    def set(self, dof: str, side: str, type: 'str | None' = None, value: Union[float, Callable, None] = None, *,
            where: 'Callable | None' = None, then: 'tuple | None' = None, otherwise: 'tuple | None' = None) -> None:
        """Set the boundary condition of a DOF at one side. Replaces an existing one completely.

        Parameters
        ----------
        dof : str
            Key of the DOF.
        side : {'W', 'E', 'S', 'N'}
            Side of the domain, must not be periodic.
        type : {'D', 'N'}
            Dirichlet (value) or Neumann (outward normal derivative). Fixed when the solver is initialized.
        value : float or Callable
            Number, or function that is evaluated in every Newton iteration with arrays of the nodes along the side.
            Its argument names are DOFs, fields and models, their gradients (`d_dx_p`) and previous values
            (`p_prev`), the coordinates `x_physical`, `y_physical`, `x_norm`, `y_norm`, all at the boundary nodes, and
            the time `t` at the end of the time step. For a DOF on the Q2 grid the arguments are given at its nodes.
        where : Callable, optional
            Instead of `type` and `value`: condition switched per node. Function with arguments as for `value` that
            returns True for the nodes with the condition `then`, the others get `otherwise`. Evaluated at the start of
            every time step, then frozen for the step.
        then, otherwise : tuple
            `(type, value)` of the two cases, both required with `where`. Fixed when the solver is initialized.
        """
        if where is None:
            if then is not None or otherwise is not None or type is None or value is None:
                raise ValueError(f"boundary condition of '{dof}': give either `type` and `value`, or `where`, `then` "
                                 "and `otherwise`")
            condition = (type, value)
        else:
            if type is not None or value is not None or then is None or otherwise is None:
                raise ValueError(f"boundary condition of '{dof}': with `where`, give `then` and `otherwise` as "
                                 "(type, value), not `type` and `value`")
            condition = Switched(where, tuple(then), tuple(otherwise))
        for t, _ in _branches(condition):
            if side not in BND_IDX or t not in ('D', 'N'):
                raise ValueError(f"boundary condition of '{dof}': side must be one of {list(BND_IDX)} and type 'D' or "
                                 f"'N', got '{side}' and '{t}'")
        if self._is_periodic(side):
            raise ValueError(f"boundary condition of '{dof}': side '{side}' is periodic")
        if dof in self._grids and _kind(self.conditions[dof, side]) != _kind(condition):
            raise RuntimeError(f"boundary condition of '{dof}': the type cannot be changed after the solver is "
                               "initialized")
        self.conditions[dof, side] = condition
        if dof in self._grids and self.decomp.owns_boundary(side):
            self._update_mask(dof, side)

    def is_dirichlet(self, dof: str, side: str) -> bool:
        """Dirichlet at all nodes of the side."""
        return all(t == 'D' for t, _ in _branches(self.conditions[dof, side]))

    def _maybe_dirichlet(self, dof: str, side: str) -> bool:
        return any(t == 'D' for t, _ in _branches(self.conditions[dof, side]))

    def args(self) -> Set[str]:
        """Arguments of all functions."""
        functions = [fn for condition in self.conditions.values() for fn in _functions(condition)]
        return {name for fn in functions for name in inspect.signature(fn).parameters}

    # =========================================================================
    # Initialisation
    # =========================================================================

    def link(self, dofs: "List[Dof]") -> None:
        """Check that every DOF has a condition on every non-periodic side."""
        missing = [f"'{dof.key}' ({side})" for dof in dofs for side in self.sides
                   if (dof.key, side) not in self.conditions]
        if missing:
            raise ValueError(f"boundary conditions are missing: {', '.join(missing)}")
        self._grids = {dof.key: dof.grid for dof in dofs}

    def link_rows(self, assembly: "Assembly", dofs: "List[Dof]") -> None:
        """Rows and diagonal entries of all nodes of the sides that can have Dirichlet nodes."""
        grid_idx = assembly.grid_idx
        self._side_rows, self._side_diagonal = {}, {}
        for dof in dofs:
            mask, g = ((grid_idx.index_mask_inner_local_P2, 2) if dof.grid == 'Q2'
                       else (grid_idx.index_mask_inner_local_P1, 1))
            for side in self.own_sides:
                if not self._maybe_dirichlet(dof.key, side):
                    continue
                nodes = mask[offset_to_slice(side, g)].ravel()
                diagonal = assembly._lookup_nnz_vec(dof.res, dof.key, nodes, nodes)
                if np.any(diagonal[nodes >= 0] < 0):
                    raise RuntimeError("diagonal entry of a Dirichlet row is not in the sparsity pattern")
                self._side_rows[dof.key, side] = np.where(nodes >= 0, assembly._res_slices[dof.res].start + nodes, -1)
                self._side_diagonal[dof.key, side] = diagonal

        self._nnz_rows = np.empty(len(assembly.nnz_global_rows), dtype=np.int64)
        for (res, _), block in assembly.block_order.items():
            s = slice(block['nnz_idx_start'], block['nnz_idx_start'] + block['nb_nnz'])
            self._nnz_rows[s] = assembly._res_slices[res].start + assembly.nnz_local_to[s]
        self._res_size = assembly.res_size

    # =========================================================================
    # Every time step and every Newton iteration
    # =========================================================================

    def start_step(self) -> None:
        """Evaluate the `where` functions and the values from the current state and update the Dirichlet rows. The
        values are written into the DOFs by `apply`."""
        if any(_functions(self.conditions[dof, side]) for dof in self._grids for side in self.sides):
            self._update_ghosts()  # collective: decided from all sides, the same on every rank
        for dof in self._grids:
            for side in self.own_sides:
                self._update_mask(dof, side)
                self._update_values(dof, side)
        self._update_rows()

    def _update_mask(self, dof: str, side: str) -> None:
        condition, n = self.conditions[dof, side], self._side_length(side, self._grids[dof])
        if isinstance(condition, Switched):
            where = self._where[dof, side] = self._evaluate(condition.where, side, self._grids[dof], dtype=bool)
            self.dirichlet[dof, side] = np.where(where, condition.then[0] == 'D', condition.otherwise[0] == 'D')
        else:
            self.dirichlet[dof, side] = np.full(n, condition[0] == 'D')

    def _update_rows(self) -> None:
        keys = list(self._side_rows)
        rows = np.concatenate([np.empty(0, np.int64)] + [self._side_rows[k][self.dirichlet[k]] for k in keys])
        diagonal = np.concatenate([np.empty(0, np.int32)] + [self._side_diagonal[k][self.dirichlet[k]] for k in keys])
        inner = rows >= 0
        self.dirichlet_rows, first = np.unique(rows[inner], return_index=True)
        self._diagonal = diagonal[inner][first]
        flag = np.zeros(self._res_size, bool)
        flag[self.dirichlet_rows] = True
        self._row_entries = flag[self._nnz_rows]

    def apply(self) -> None:
        """Evaluate all functions from the current state, then write the Dirichlet values into the DOFs."""
        if any(_functions(self.conditions[dof, side]) for dof in self._grids for side in self.sides):
            self._update_ghosts()  # collective: decided from all sides, the same on every rank
        own = [(dof, side) for dof in self._grids for side in self.own_sides]
        for dof, side in own:
            self._update_values(dof, side)
        for side in WRITE_ORDER:
            for dof in self._grids:
                if (dof, side) in own and self._maybe_dirichlet(dof, side):
                    a = self.fields.nf(dof)
                    layer = offset_to_slice(side, 2 if self._grids[dof] == 'Q2' else 1)
                    shape = a[layer].shape
                    a[layer] = np.where(self.dirichlet[dof, side], self.dirichlet_values[dof, side],
                                        a[layer].ravel()).reshape(shape)
        self._update_ghosts()

    def _update_values(self, dof: str, side: str) -> None:
        condition, grid = self.conditions[dof, side], self._grids[dof]
        branches = [(t, self._value(v, side, grid)) for t, v in _branches(condition)]
        if isinstance(condition, Switched):
            (_, v1), (_, v2) = branches
            self.dirichlet_values[dof, side] = np.where(self._where[dof, side], v1, v2)
            neumann = [v for t, v in branches if t == 'N']
            if len(neumann) == 2:
                neumann = [self.dirichlet_values[dof, side]]
        else:
            self.dirichlet_values[dof, side] = branches[0][1]
            neumann = [branches[0][1]]
        self.neumann_values[dof, side] = neumann[0] if neumann else np.zeros(self._side_length(side, grid))

    def clear_rows(self, R: NDArray) -> None:
        """Residual of the Dirichlet rows: zero (the value is already written)."""
        R[self.dirichlet_rows] = 0.

    def set_rows(self, M: NDArray) -> None:
        """Matrix entries (COO values) of the Dirichlet rows: diagonal 1, otherwise 0."""
        M[self._row_entries] = 0.
        M[self._diagonal] = 1.

    def _update_ghosts(self) -> None:
        for dof in self._grids:
            self.fields.update_ghosts(dof)

    # =========================================================================
    # Functions
    # =========================================================================

    def _side_length(self, side: str, grid: str) -> int:
        shape = self.decomp.local_shape_padded_P2 if grid == 'Q2' else self.decomp.local_shape_padded
        return shape[1] if side in ('W', 'E') else shape[0]

    def _value(self, value: Union[float, Callable], side: str, grid: str) -> NDArray:
        if callable(value):
            return self._evaluate(value, side, grid)
        return np.full(self._side_length(side, grid), float(value))

    def _evaluate(self, fn: Callable, side: str, grid: str, dtype: type = float) -> NDArray:
        """Values of a function at the nodes of a side incl. ghosts, on the grid of the DOF."""
        args = [float(self.fields.nf('t').flat[0]) if name == 't' else self._argument(name, side, grid)
                for name in inspect.signature(fn).parameters]
        values = np.asarray(fn(*args), dtype=dtype)
        return np.broadcast_to(values, (self._side_length(side, grid),)).copy()

    def _argument(self, name: str, side: str, grid: str) -> NDArray:
        """Values at the boundary nodes on the given grid. Q1 values are interpolated linearly to the Q2 nodes, models
        without a stored value are evaluated there."""
        fields = self.fields
        gradient = GRADIENT_KEY.fullmatch(name)
        stored = name in fields.nodal_fields or (gradient is not None and gradient[2] in fields.nodal_fields)
        if grid == 'Q2' and stored and fields._is_q2(name):
            return fields._node_values(name)[offset_to_slice(side, 2)].ravel()
        model = None if stored else fields.models.provider(name)
        if model is not None:
            return model.evaluate([self._argument(arg, side, grid) for arg in model.args])[name]
        values = fields.get(name, 'node')[offset_to_slice(side, 1)].ravel()
        if grid == 'Q1':
            return values
        n = self._side_length(side, 'Q2')
        return np.interp(np.arange(n) / 2, np.arange(len(values)), values)


def _branches(condition: Union[tuple, Switched]) -> List[tuple]:
    """(type, value) of a condition, two for a switched one."""
    return [condition.then, condition.otherwise] if isinstance(condition, Switched) else [condition]


def _functions(condition: Union[tuple, Switched]) -> List[Callable]:
    where = [condition.where] if isinstance(condition, Switched) else []
    return where + [v for _, v in _branches(condition) if callable(v)]


def _kind(condition: Union[tuple, Switched]) -> tuple:
    """What is fixed after the solver is initialized: the types."""
    return tuple(t for t, _ in _branches(condition)) + (isinstance(condition, Switched),)


class EdgeValues:
    """Values at the quadrature points on one side, for the terms in the row of one DOF. Cached until `clear`.

    The outward normal derivative of the DOF itself is the value of its Neumann condition.
    """

    def __init__(self, bcs: BoundaryConditions, squares: NDArray, sx: NDArray, sy: NDArray, dof: str,
                 side: str) -> None:
        self.bcs = bcs
        self.fields = bcs.fields
        self.dof = dof
        self.side = side
        self.axis = 'x' if side in ('W', 'E') else 'y'
        self.normal = -1. if side in ('W', 'S') else 1.
        self.normal_key = f'd_d{self.axis}_{dof}'
        self.element = TaylorHoodQ2Q1(self.fields.dx, self.fields.dy, side)
        self.sx, self.sy = sx[squares], sy[squares]
        self._cache: Dict[str, NDArray] = {}

    def clear(self) -> None:
        self._cache = {}

    def get(self, name: str) -> NDArray:
        if name not in self._cache:
            self._cache.update(self._evaluate(name))
        return self._cache[name]

    def _evaluate(self, name: str) -> Dict[str, NDArray]:
        fields = self.fields
        if name == self.normal_key:
            return {name: self.normal * self._along_side(self.bcs.neumann_values[self.dof, self.side])}
        if name in fields.nodal_fields:
            return {name: self._interpolate(name)}
        gradient = GRADIENT_KEY.fullmatch(name)
        if gradient and gradient[2] in fields.nodal_fields:
            return {name: self._interpolate(gradient[2], gradient[1])}
        model = fields.models.provider(name)
        if model is not None:
            return model.evaluate([self.get(arg) for arg in model.args])
        raise KeyError(f"boundary part of the terms: '{name}' has no nodal values and no pointwise model")

    def _shape_functions(self, name: str):
        q2 = self.fields._is_q2(name)
        return (self.element.Q2 if q2 else self.element.Q1), (2 if q2 else 1)

    def _interpolate(self, name: str, axis: 'str | None' = None) -> NDArray:
        element, f = self._shape_functions(name)
        offsets = element.square_node_offsets
        nodes = self.fields.nf(name)[f * self.sx[:, None] + offsets[:, 0], f * self.sy[:, None] + offsets[:, 1]]
        if axis is None:
            return nodes @ element.N.T
        return nodes @ getattr(element, f'dN_d{axis}').T / getattr(self.fields, f'd{axis}')

    def _along_side(self, values: NDArray) -> NDArray:
        """Values given at the nodes along the side, at the quadrature points."""
        element, f = self._shape_functions(self.dof)
        offsets = element.square_node_offsets
        tangential = f * self.sy[:, None] + offsets[:, 1] if self.axis == 'x' else f * self.sx[:, None] + offsets[:, 0]
        return values[tangential] @ element.N.T


class BoundaryTerms:
    """Boundary part -(N_i * fun * n) of the terms with `ibp=True`, in the rows of DOFs without a Dirichlet condition.

    Parameters
    ----------
    bcs : BoundaryConditions
    assembly : Assembly
        Its edge templates are built here.
    terms : list of Term
        All terms of the solver.
    dofs : list of Dof
    """

    def __init__(self, bcs: BoundaryConditions, assembly: "Assembly", terms: "List[Term]", dofs: "List[Dof]") -> None:
        self.assembly = assembly
        sides = bcs.own_sides
        assembly.build_edge_templates(sides)
        grid_idx = assembly.grid_idx
        self.groups = []
        for side in sides:
            axis = 'x' if side in ('W', 'E') else 'y'
            squares = grid_idx.squares_at_side(side)
            for dof in dofs:
                marked = [t for t in terms if t.ibp and t.test_deriv == axis and t.res == dof.res]
                if not marked or bcs.is_dirichlet(dof.key, side):
                    continue
                values = EdgeValues(bcs, squares, grid_idx.sq_x_arr_P1, grid_idx.sq_y_arr_P1, dof.key, side)
                built = []
                for term in marked:
                    edge_term = copy.copy(term)
                    edge_term.build({name: (lambda name=name, values=values: values.get(name))
                                     for name in term.dep_vals})
                    built.append((term, edge_term))
                self.groups.append((side, values, built))

    def clear(self) -> None:
        """Forget the values of the last evaluation."""
        for _, values, _ in self.groups:
            values.clear()

    def _active(self, terms: list) -> list:
        """Copies of the terms that the assembly uses."""
        active = {id(term) for term in self.assembly.assembly_terms}
        return [edge_term for term, edge_term in terms if id(term) in active]

    def add_to_matrix(self, buf: NDArray) -> None:
        for side, values, terms in self.groups:
            templates = self.assembly.edge_templates[side]
            for term in self._active(terms):
                args = [values.get(var) for var in term.dep_vars]
                for var in term.dep_vars:
                    deriv = term.depvar_deriv_for(var)
                    if var == values.dof and deriv == values.axis:
                        continue  # the normal derivative is given
                    self.assembly._scatter_quad_contribution(term.evaluate_deriv(var, *args),
                                                             templates[term.res, var, deriv], buf)

    def add_to_residual(self, buf: NDArray) -> None:
        for side, values, terms in self.groups:
            templates = self.assembly.edge_templates[side]
            for term in self._active(terms):
                args = [values.get(var) for var in term.dep_vars]
                self.assembly._scatter_quad_contribution(term.evaluate(*args), templates[term.res,], buf)
