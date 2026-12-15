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
import inspect
from typing import Callable, Dict, List, Set, Tuple, Union, TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from scipy.ndimage import zoom

from ..bc import BND_IDX, BoundarySpec, GhostUpdater, offset_to_slice

if TYPE_CHECKING:
    from .quad_fields import QuadFieldManager
    from .terms import Dof

NDArray = npt.NDArray[np.floating]


class BoundaryConditions:
    """Boundary conditions of all DOFs, written into the ghost nodes.

    Parameters
    ----------
    fields : QuadFieldManager
        Fields and models, possible arguments of the functions.
    """

    def __init__(self, fields: "QuadFieldManager") -> None:
        self.fields = fields
        self.decomp = fields.decomp
        self.conditions: Dict[Tuple[str, str], tuple] = {}
        self._specs: Dict[str, BoundarySpec] = {}

    @property
    def sides(self) -> List[str]:
        """Sides of the domain that are not periodic."""
        return [side for side in BND_IDX if not self._is_periodic(side)]

    def _is_periodic(self, side: str) -> bool:
        return self.decomp.periodic_x if side in ('W', 'E') else self.decomp.periodic_y

    def set(self, dof: str, side: str, type: str, value: Union[float, Callable]) -> None:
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
            (`p_prev`), all taken at the first inner node, the coordinates `x_physical`, `y_physical`, `x_norm`,
            `y_norm` of the ghost node, and the time `t` at the end of the time step.
        """
        if side not in BND_IDX or type not in ('D', 'N'):
            raise ValueError(f"boundary condition of '{dof}': side must be one of {list(BND_IDX)} and type 'D' or 'N', "
                             f"got '{side}' and '{type}'")
        if self._is_periodic(side):
            raise ValueError(f"boundary condition of '{dof}': side '{side}' is periodic")
        if dof in self._specs and self._specs[dof].get_bc_type(side) != type:
            raise RuntimeError(f"boundary condition of '{dof}': the type cannot be changed after the solver is "
                               "initialized")
        self.conditions[dof, side] = (type, value)

    def is_neumann(self, dof: str, side: str) -> bool:
        return self.conditions[dof, side][0] == 'N'

    def args(self) -> Set[str]:
        """Arguments of all functions."""
        return {name for _, value in self.conditions.values() if callable(value)
                for name in inspect.signature(value).parameters}

    def link(self, dofs: "List[Dof]") -> None:
        """Check that the boundary conditions of all DOFs are complete."""
        missing = [f"'{dof.key}' ({side})" for dof in dofs for side in self.sides
                   if (dof.key, side) not in self.conditions]
        if missing:
            raise ValueError(f"boundary conditions are missing: {', '.join(missing)}")
        for dof in dofs:
            types = ['P' if self._is_periodic(side) else self.conditions[dof.key, side][0] for side in BND_IDX]
            self._specs[dof.key] = BoundarySpec(self.fields.nodal_fields[dof.key], dof.grid, types, [0.] * 4,
                                                self.decomp)
        self._ghosts = GhostUpdater(self.decomp, list(self._specs.values()))

    def apply(self) -> None:
        """Update the ghost nodes of all DOFs. All functions are evaluated before the first value is written."""
        old = [(a, ghost, a[ghost].copy()) for dof, spec in self._specs.items() for a in [self.fields.nf(dof)]
               for ghost, _ in self.decomp.physical_ghosts(2 if spec.grid_type == 'Q2' else 1)]
        self._ghosts.exchange()
        for a, ghost, values in old:  # the exchange is periodic, also at the other sides
            a[ghost] = values
        for dof, spec in self._specs.items():
            for side in self.sides:
                if self.decomp.owns_boundary(side):
                    value = self.conditions[dof, side][1]
                    spec.set_value(side, self._evaluate(value, side, spec) if callable(value) else value)
        self._ghosts.apply()

    def _evaluate(self, fn: Callable, side: str, spec: BoundarySpec) -> NDArray:
        """Values of a function at the Q1 nodes of a side, interpolated if the DOF is on the Q2 grid."""
        values = np.asarray(fn(*[self._argument(name, side) for name in inspect.signature(fn).parameters]), dtype=float)
        values = np.broadcast_to(values, self.fields.nf('x_norm')[offset_to_slice(side, 0)].shape)
        if spec.grid_type == 'Q2':
            shape = spec.arr[side].shape
            values = zoom(values, (shape[0] / values.shape[0], shape[1] / values.shape[1]), order=1)
        return values

    def _argument(self, name: str, side: str) -> Union[float, NDArray]:
        fields = self.fields
        if name == 't':
            return float(fields.nf('t').flat[0])
        if name in fields.COORDINATES:
            return fields.nf(name)[offset_to_slice(side, 0)]
        layer = offset_to_slice(side, 1)
        model = None if name in fields.nodal_fields else fields.models.provider(name)
        if model is None:
            return fields.get(name, 'node')[layer]
        return model.evaluate([fields.get(arg, 'node')[layer] for arg in model.args])[name]
