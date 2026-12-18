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

"""Templates for the boundary part of terms that are integrated by parts: strong form = weak form + boundary part,
row by row, for all combinations of Q1 and Q2 grids. Runs with any number of ranks."""

import numpy as np
import pytest

from GaPFlow.parallel import DomainDecomposition
from GaPFlow.solver_implicit.assembly import Assembly
from GaPFlow.solver_implicit.elements import TaylorHoodQ2Q1
from GaPFlow.solver_implicit.grid_index import GridIndexManager
from GaPFlow.solver_implicit.terms import Dof, term

DOFS = [Dof('u', 'Q2', 'res_u'), Dof('p', 'Q1', 'res_p')]
COMBINATIONS = [(dof.res, var.key) for dof in DOFS for var in DOFS]


def _terms(res, var, axis):
    """-d(var)/dx directly and integrated by parts."""
    pde = f'-d/d{axis}({var})'
    strong = term(f'strong_{axis}', res, pde, '', fun=lambda: -1., der={f'd_d{axis}_{var}': lambda: -1.})
    weak = term(f'weak_{axis}', res, pde, '', fun=lambda: 1., der={var: lambda: 1.}, test_deriv=axis, ibp=True)
    return strong.terms + weak.terms


def _assembly(periodic):
    domain = DomainDecomposition(6, 4, 0.3, 0.5, periodic=periodic)
    sides = [side for side in 'WESN' if getattr(domain, f'bc_at_{side}')]
    grid_idx = GridIndexManager(domain)
    terms = [t for res, var in COMBINATIONS for axis in 'xy' for t in _terms(res, var, axis)]
    assembly = Assembly(grid_idx, TaylorHoodQ2Q1(domain.dx, domain.dy), DOFS, terms)
    assembly.build_assembly_templates()
    assembly.build_edge_templates(sides)
    return assembly, sides


def _scatter(assembly, template, size):
    """Contribution of an integrand that is 1 everywhere."""
    buf = np.zeros(size + 1)
    nb_quad = len(template.w) // template.entries_per_quad
    nb_sq = len(template.nnz) // template.entries_per_quad
    assembly._scatter_quad_contribution(np.ones((nb_sq, nb_quad)), template, buf)
    return buf[:-1]


@pytest.mark.parametrize('periodic', [(False, False), (False, True), (True, False), (True, True)])
def test_integration_by_parts(periodic):
    assembly, sides = _assembly(periodic)
    nnz = len(assembly.nnz_global_rows)
    for res, var in COMBINATIONS:
        for axis, axis_sides in (('x', 'WE'), ('y', 'SN')):
            strong = -_scatter(assembly, assembly.assembly_templates[res, var, axis, None], nnz)
            weak = _scatter(assembly, assembly.assembly_templates[res, var, 'none', axis], nnz)
            boundary = sum(_scatter(assembly, assembly.edge_templates[side][res, var, 'none'], nnz)
                           for side in axis_sides if side in sides)
            np.testing.assert_allclose(weak + boundary, strong, atol=1e-14 * np.abs(strong).max())


def test_residual_template_is_row_sum():
    """The shape functions of the variable sum up to 1, so both templates give the same for a constant integrand."""
    assembly, sides = _assembly((False, False))
    for side in sides:
        for res, var in COMBINATIONS:
            entries = _scatter(assembly, assembly.edge_templates[side][res, var, 'none'], len(assembly.nnz_global_rows))
            block = assembly.block_order[res, var]
            s = slice(block['nnz_idx_start'], block['nnz_idx_start'] + block['nb_nnz'])
            rows = np.zeros(assembly.res_size)
            np.add.at(rows, assembly._res_slices[res].start + assembly.nnz_local_to[s], entries[s])
            np.testing.assert_allclose(rows, _scatter(assembly, assembly.edge_templates[side][res,], assembly.res_size),
                                       atol=1e-15)


def test_ibp_needs_test_deriv():
    with pytest.raises(ValueError, match='test_deriv'):
        term('a', 'res_p', 'p', '', fun=lambda p: p, der={'p': lambda: 1.}, ibp=True)
