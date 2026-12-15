#
# Copyright 2025 Hannes Holey
#           2026 Christoph Huber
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

import numpy as np
import numpy.typing as npt

from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    from .parallel import DomainDecomposition


NDArray = npt.NDArray[np.floating]

BND_IDX = {'N': 0, 'E': 1, 'S': 2, 'W': 3}
BND_TO_KEY = {'N': 'yN', 'E': 'xE', 'S': 'yS', 'W': 'xW'}


def offset_to_slice(bnd: str, k: int):
    """Return a 2D index tuple selecting the k-th layer from boundary `bnd`."""
    s, sn = slice, slice(None)
    if bnd == 'W':
        return (s(k, k + 1), sn)
    if bnd == 'E':
        return (s(-(k + 1), -k or None), sn)
    if bnd == 'S':
        return (sn, s(k, k + 1))
    if bnd == 'N':
        return (sn, s(-(k + 1), -k or None))


def sample_bc_spec(grid: dict, var_idx: int):
    """Extract bc_type and bc_vals lists for a variable from the grid BC dict.

    Parameters
    ----------
    grid : dict
        Grid configuration dict (problem.grid).
    var_idx : int
        Variable index (0=rho, 1=jx, 2=jy).

    Returns
    -------
    bc_type : List[str]
        BC types in BND_IDX order ('D', 'N', 'P').
    bc_vals : List[float | None]
        BC values in BND_IDX order, None if not Dirichlet.
    """
    bc_type, bc_vals = [], []
    for bnd in BND_IDX:
        key = BND_TO_KEY[bnd]
        t = grid[f'bc_{key}'][var_idx]
        bc_type.append(t)
        if t == 'D':
            raw = grid.get(f'bc_{key}_D_val')
            bc_vals.append(raw[var_idx] if isinstance(raw, list) else raw)
        else:
            bc_vals.append(0.0)
    return bc_type, bc_vals


class BoundarySpec:
    """Structured BC specification for a single field.

    Attributes
    ----------
    field : Field
        The muGrid field this BC spec applies to.
    grid_type : str
        'Q1' or 'Q2', determines ghost depth.
    bc_type : List[str]
        BC types per boundary in BND_IDX order: 'D', 'N', or 'P'.
    bc_vals : List[float]
        BC values per boundary in BND_IDX order, can be changed with `set_value`.
    decomp : DomainDecomposition
        Used for array sizing.
    """

    def __init__(self,
                 field,
                 grid_type: str,
                 bc_type: List[str],
                 bc_vals: List[float],
                 decomp: "DomainDecomposition",
                 do_exchange: bool = True):

        self.field = field
        self.grid_type = grid_type
        self.bc_type = bc_type
        self.decomp = decomp
        self.do_exchange = do_exchange

        self._make_arrays()
        self._make_bnds()
        for bnd in self.bnds:
            self.set_value(bnd, bc_vals[BND_IDX[bnd]])

    def _make_arrays(self):
        """Create arrays for the values at each boundary."""
        if self.grid_type == 'Q2':
            Nx, Ny = self.decomp.local_shape_padded_P2
        else:
            Nx, Ny = self.decomp.local_shape_padded
        self.arr = {
            'W': np.zeros((1, Ny)),
            'E': np.zeros((1, Ny)),
            'S': np.zeros((Nx, 1)),
            'N': np.zeros((Nx, 1)),
        }

    def _make_bnds(self):
        """Create List[str] of boundaries this BC spec applies to."""
        self.bnds = [bnd for bnd, idx in BND_IDX.items() if self.bc_type[idx] != 'P']

    def get_bc_type(self, bnd: str) -> str:
        return self.bc_type[BND_IDX[bnd]]

    def set_value(self, bnd: str, value) -> None:
        """Set the value at a boundary: a number or an array of the shape of the ghost layer."""
        self.arr[bnd][:] = value


class GhostUpdater:
    """Generalized ghost exchange + BC application.
    """

    def __init__(self, decomp: "DomainDecomposition",
                 specs: List[BoundarySpec]):
        self.decomp = decomp
        self.specs = specs
        self.dx = decomp.dx
        self.dy = decomp.dy

    def _get_d_cell(self, bnd: str) -> float:
        return self.dx if bnd in ('W', 'E') else self.dy

    def _get_ghost_slices(self, bnd: str, grid_type: str):
        s_2, s_1, s_0 = [offset_to_slice(bnd, k) for k in [2, 1, 0]]
        if grid_type == 'Q1':
            return s_1, s_1, s_0
        else:
            return s_2, s_1, s_0

    def update(self) -> None:
        """Perform ghost exchange and BC application for all specs."""
        self.exchange()
        self.apply()

    def exchange(self) -> None:
        """Exchange the ghosts of all fields between ranks and at periodic boundaries."""
        for bc_spec in self.specs:
            if bc_spec.do_exchange:
                if bc_spec.grid_type == 'Q1':
                    self.decomp.exchange_ghosts(bc_spec.field)
                else:
                    self.decomp.exchange_ghosts_P2(bc_spec.field)

    def apply(self) -> None:
        """Write the ghosts at the non-periodic boundaries."""
        for bc_spec in self.specs:
            field = bc_spec.field.pg[0] if hasattr(bc_spec.field, 'pg') else bc_spec.field
            grid_type = bc_spec.grid_type

            for bnd in bc_spec.bnds:
                if not self.decomp.owns_boundary(bnd):
                    continue

                interior, ghost_middle, ghost_outer = self._get_ghost_slices(bnd, grid_type)
                bc_arr = bc_spec.arr[bnd]
                inner = field[interior]
                d_cell = self._get_d_cell(bnd)

                if bc_spec.get_bc_type(bnd) == 'D':
                    if grid_type == 'Q1':
                        field[ghost_outer] = bc_arr
                    else:
                        field[ghost_middle] = bc_arr
                        field[ghost_outer] = bc_arr
                else:
                    if grid_type == 'Q1':
                        field[ghost_outer] = inner + d_cell * bc_arr
                    else:
                        field[ghost_middle] = inner + d_cell / 2 * bc_arr
                        field[ghost_outer] = inner + d_cell * bc_arr
