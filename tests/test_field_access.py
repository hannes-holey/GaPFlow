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
"""Nodal field access (get_field / set_field) and model outputs of the QuadFieldManager.

The field access tests also run in parallel: mpirun -np 4 python -m pytest tests/test_field_access.py
"""
import numpy as np
import pytest

from GaPFlow.problem import Problem

CONFIG = """
options:
    silent: True
    save_output: False
grid:
    Lx: 8.e-4
    Ly: 4.e-4
    Nx: 8
    Ny: 8
    xE: {x}
    xW: {x}
    yS: {y}
    yN: {y}
    {dirichlet}
geometry:
    type: inclined
    hmax: 2.e-6
    hmin: 1.e-6
    U: 1.
    V: 0.
numerics:
    solver: fem
    dt: 1.e-6
    max_it: 1
properties:
    EOS: DH
    shear: 1.e-2
    bulk: 0.
    P0: 1.e5
    rho_ref: 850.
fem_solver:
    equations:
        cavitation: False
"""

P, DX, DY = "['P', 'P', 'P']", "['D', 'N', 'D']", "['D', 'D', 'N']"
PERIODIC = [(False, False), (False, True), (True, False), (True, True)]


def _make_problem(periodic):
    bcs = [P if per else d for per, d in zip(periodic, (DX, DY))]
    values = ''.join(f"\n    {side}_D: 850." for per, sides in zip(periodic, (('xE', 'xW'), ('yS', 'yN')))
                     if not per for side in sides)
    return Problem.from_string(CONFIG.format(x=bcs[0], y=bcs[1], dirichlet=values.strip() or 'dim: 2'))


@pytest.fixture(params=PERIODIC, ids=lambda per: ''.join('P' if x else 'N' for x in per))
def qfm(request):
    problem = _make_problem(request.param)
    return problem.solver.fields


def _grid(qfm, name):
    """Ghost depth, global shape, and slices of the local padded part in the global padded array."""
    d = qfm.decomp
    if name == 'jx':
        g, shape, loc, local = 2, d.nb_domain_grid_pts_P2, d.subdomain_locations_P2, d.local_shape_padded_P2
    else:
        g, shape, loc, local = 1, d.nb_domain_grid_pts, d.subdomain_locations, d.local_shape_padded
    return g, shape, tuple(slice(i, i + n) for i, n in zip(loc, local))


def _global_padded(qfm, name, values):
    """Expected storage for global inner `values`: periodic or copy of the boundary node."""
    g = _grid(qfm, name)[0]
    d = qfm.decomp
    out = np.pad(values, ((g, g), (0, 0)), mode='wrap' if d.periodic_x else 'edge')
    return np.pad(out, ((0, 0), (g, g)), mode='wrap' if d.periodic_y else 'edge')


@pytest.mark.parametrize('name', ['p', 'jx'])
def test_set_inner(qfm, name):
    g, shape, part = _grid(qfm, name)
    values = np.random.default_rng(0).random(shape)
    expected = _global_padded(qfm, name, values)
    local = expected[part][g:-g, g:-g]
    root = qfm.decomp.rank == 0

    for value, scatter in [(local, False), (values, True), (values if root else None, True)]:
        qfm.nf(name)[:] = np.nan
        qfm.set_field(name, value, scatter=scatter)
        np.testing.assert_array_equal(qfm.nf(name), expected[part])


@pytest.mark.parametrize('name', ['p', 'jx'])
def test_set_padded(qfm, name):
    g, shape, part = _grid(qfm, name)
    d = qfm.decomp
    rng = np.random.default_rng(0)
    expected = _global_padded(qfm, name, rng.random(shape))
    # arbitrary ghost values at the non-periodic boundaries are replaced
    given = expected.copy()
    if not d.periodic_x:
        given[:g], given[-g:] = -1., -2.
    if not d.periodic_y:
        given[:, :g], given[:, -g:] = -3., -4.
    root = d.rank == 0

    for value, scatter in [(given[part], False), (given, True), (given if root else None, True)]:
        qfm.nf(name)[:] = np.nan
        qfm._set_field(name, value, scatter, padded=True)
        np.testing.assert_array_equal(qfm.nf(name), expected[part])


@pytest.mark.parametrize('name', ['p', 'jx'])
def test_get(qfm, name):
    g, shape, part = _grid(qfm, name)
    values = np.random.default_rng(0).random(shape)
    expected = _global_padded(qfm, name, values)
    qfm.set_field(name, values, scatter=True)

    np.testing.assert_array_equal(qfm._get_field(name, False, None, padded=True), expected[part])
    np.testing.assert_array_equal(qfm.get_field(name), expected[part][g:-g, g:-g])

    for padded, ref in [(False, values), (True, expected)]:
        gathered = qfm._get_field(name, True, None, padded)
        q1 = qfm._get_field(name, True, 'Q1', padded)
        if qfm.decomp.rank == 0:
            np.testing.assert_array_equal(gathered, ref)
            np.testing.assert_array_equal(q1, ref[::2, ::2] if name == 'jx' else ref)
        else:
            assert gathered is None and q1 is None

    assert not np.shares_memory(qfm._get_field(name, False, None, padded=True), qfm.nf(name))


def test_scalar(qfm):
    root = qfm.decomp.rank == 0
    for name in ('p', 'jx'):
        qfm.set_field(name, 2.)
        assert np.all(qfm.nf(name) == 2.)
        qfm.set_field(name, 3. if root else None, scatter=True)
        assert np.all(qfm.nf(name) == 3.)


def test_wrong_shape(qfm):
    d = qfm.decomp
    with pytest.raises(ValueError, match='local'):
        qfm.set_field('jx', np.zeros(d.nb_subdomain_grid_pts))
    with pytest.raises(ValueError, match='global'):
        qfm.set_field('jx', np.zeros(d.nb_domain_grid_pts) if d.rank == 0 else None, scatter=True)
    if d.size > 1:
        with pytest.raises(ValueError, match='local'):
            qfm.set_field('p', np.zeros(d.nb_domain_grid_pts))


@pytest.mark.parametrize('name', ['p', 'jx'])
@pytest.mark.parametrize('axis', ['x', 'y'])
def test_gradient(qfm, name, axis):
    g, shape, _ = _grid(qfm, name)
    values = np.random.default_rng(0).random(shape)
    qfm.set_field(name, values, scatter=True)

    spacing = getattr(qfm, f'd{axis}') / (2 if name == 'jx' else 1)
    i = 'xy'.index(axis)
    if (qfm.decomp.periodic_x, qfm.decomp.periodic_y)[i]:
        expected = np.gradient(_global_padded(qfm, name, values), spacing, axis=i)[g:-g, g:-g]
    else:  # one-sided at the boundary nodes
        expected = np.gradient(values, spacing, axis=i, edge_order=2 if name == 'jx' else 1)

    gathered = qfm.get_field(f'd_d{axis}_{name}', gather=True)
    padded = qfm._get_field(f'd_d{axis}_{name}', True, None, padded=True)
    q1 = qfm.get_field(f'd_d{axis}_{name}', gather=True, grid='Q1')
    if qfm.decomp.rank == 0:
        np.testing.assert_allclose(gathered, expected, rtol=1e-12)
        np.testing.assert_allclose(padded[g:-g, g:-g], expected, rtol=1e-12)
        np.testing.assert_allclose(q1, expected[::2, ::2] if name == 'jx' else expected, rtol=1e-12)


def test_q2_grid(qfm):
    """Q1 field at the Q2 nodes: Q1 shape functions, midpoints at periodic sides from the wrapped values."""
    _, shape, _ = _grid(qfm, 'p')
    values = np.random.default_rng(0).random(shape)
    qfm.set_field('p', values, scatter=True)
    q2 = qfm.get_field('p', gather=True, grid='Q2')
    jx = qfm.get_field('jx', gather=True)
    if qfm.decomp.rank == 0:
        d = qfm.decomp
        v = np.pad(values, ((0, int(d.periodic_x)), (0, int(d.periodic_y))), mode='wrap')
        expected = np.empty((2 * v.shape[0] - 1, 2 * v.shape[1] - 1))
        expected[::2, ::2] = v
        expected[1::2, ::2] = 0.5 * (v[:-1] + v[1:])
        expected[:, 1::2] = 0.5 * (expected[:, :-1:2] + expected[:, 2::2])
        assert q2.shape == jx.shape
        np.testing.assert_allclose(q2, expected[:q2.shape[0], :q2.shape[1]], rtol=1e-12)


def test_unknown_key(qfm):
    with pytest.raises(KeyError, match='no nodal values'):
        qfm.get_field('does_not_exist')


def test_model_output(qfm):
    qfm.add_model_output('my_model', node=True)

    values = np.random.default_rng(0).random(qfm.get('p', 'quad').shape)
    qfm.set('my_model', 'quad', values)
    np.testing.assert_array_equal(qfm.get('my_model', 'quad'), values)
    np.testing.assert_array_equal(qfm.collect_quad_fields()['my_model'], values)

    qfm.set_field('p', 2.)
    qfm.set('my_model', 'node', qfm.get('p', 'node'))
    np.testing.assert_array_equal(qfm.get_field('my_model'), qfm.get_field('p'))
