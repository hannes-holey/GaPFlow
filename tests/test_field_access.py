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
        generalized_reynolds: {gen_reynolds}
        reynolds: {gen_reynolds}
        cavitation: {gen_reynolds}
"""

N, P, D = "['N', 'D', 'D']", "['P', 'P', 'P']", "['D', 'D', 'D']"
PERIODIC = [(False, False), (False, True), (True, False), (True, True)]


def _make_problem(periodic=(False, False), gen_reynolds=False):
    bcs = [P if per else D for per in periodic]
    values = ''.join(f"\n    {side}_D: 850." for per, sides in zip(periodic, (('xE', 'xW'), ('yS', 'yN')))
                     if not per for side in sides)
    return Problem.from_string(CONFIG.format(x=bcs[0], y=bcs[1], dirichlet=values.strip() or 'dim: 2',
                                             gen_reynolds=gen_reynolds))


@pytest.fixture(params=PERIODIC, ids=lambda per: ''.join('P' if x else 'N' for x in per))
def qfm(request):
    problem = _make_problem(request.param)
    problem.solver._init_quad_fields()
    return problem.solver.quad_mgr


def _grid(qfm, name):
    """Ghost depth, global shape, and slices of the local padded part in the global padded array."""
    d = qfm.decomp
    if name == 'jx':
        g, shape, loc, local = 2, d.nb_domain_grid_pts_P2, d.subdomain_locations_P2, d.local_shape_padded_P2
    else:
        g, shape, loc, local = 1, d.nb_domain_grid_pts, d.subdomain_locations, d.local_shape_padded
    return g, shape, tuple(slice(i, i + n) for i, n in zip(loc, local))


def _global_padded(qfm, name, values):
    """Expected storage for global inner `values`: periodic or zero gradient."""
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
    # arbitrary ghost values at the non-periodic boundaries
    if not d.periodic_x:
        expected[:g], expected[-g:] = -1., -2.
    if not d.periodic_y:
        expected[:, :g], expected[:, -g:] = -3., -4.
    root = d.rank == 0

    for value, scatter in [(expected[part], False), (expected, True), (expected if root else None, True)]:
        qfm.nf(name)[:] = np.nan
        qfm.set_field(name, value, scatter=scatter, padded=True)
        np.testing.assert_array_equal(qfm.nf(name), expected[part])


@pytest.mark.parametrize('name', ['p', 'jx'])
def test_get(qfm, name):
    g, shape, part = _grid(qfm, name)
    values = np.random.default_rng(0).random(shape)
    expected = _global_padded(qfm, name, values)
    qfm.set_field(name, values, scatter=True)

    np.testing.assert_array_equal(qfm.get_field(name, padded=True), expected[part])
    np.testing.assert_array_equal(qfm.get_field(name), expected[part][g:-g, g:-g])

    for padded, ref in [(False, values), (True, expected)]:
        gathered = qfm.get_field(name, gather=True, padded=padded)
        q1 = qfm.get_field(name, gather=True, padded=padded, grid='Q1')
        if qfm.decomp.rank == 0:
            np.testing.assert_array_equal(gathered, ref)
            np.testing.assert_array_equal(q1, ref[::2, ::2] if name == 'jx' else ref)
        else:
            assert gathered is None and q1 is None

    assert not np.shares_memory(qfm.get_field(name, padded=True), qfm.nf(name))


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
    expected = np.gradient(_global_padded(qfm, name, values), spacing, axis='xy'.index(axis))[g:-g, g:-g]

    gathered = qfm.get_field(f'd_d{axis}_{name}', gather=True)
    padded = qfm.get_field(f'd_d{axis}_{name}', gather=True, padded=True)
    q1 = qfm.get_field(f'd_d{axis}_{name}', gather=True, grid='Q1')
    if qfm.decomp.rank == 0:
        np.testing.assert_allclose(gathered, expected, rtol=1e-12)
        np.testing.assert_allclose(padded[g:-g, g:-g], expected, rtol=1e-12)
        np.testing.assert_allclose(q1, expected[::2, ::2] if name == 'jx' else expected, rtol=1e-12)


def test_unknown_key(qfm):
    with pytest.raises(KeyError, match='no nodal values'):
        qfm.get_field('does_not_exist')


def test_model_output():
    problem = _make_problem(gen_reynolds=True)
    problem._pre_run()
    solver = problem.solver
    qfm = solver.quad_mgr
    qfm.set_field('p', 1e5 * (1 + np.random.default_rng(0).random(qfm.decomp.nb_domain_grid_pts)), scatter=True)
    R_ref = solver.get_R(solver.get_q_nodal())
    keys = ('epsilon', 'depsilon_dp')
    ref = {key: qfm.get(key, 'quad').copy() for key in keys}

    # once registered, the values come from `set` only and reach the assembly
    for key in keys:
        qfm.add_model_output(key)
        qfm.set(key, 'quad', 2. * ref[key])
        np.testing.assert_array_equal(qfm.get(key, 'quad'), 2. * ref[key])
    R = solver.get_R(solver.get_q_nodal())
    np.testing.assert_array_equal(qfm.get('epsilon', 'quad'), 2. * ref['epsilon'])
    assert not np.allclose(R, R_ref, rtol=1e-6, atol=0.)

    for key in keys:
        qfm.set(key, 'quad', ref[key])
    np.testing.assert_allclose(solver.get_R(solver.get_q_nodal()), R_ref, rtol=1e-12)

    qfm.add_model_output('my_model', node=True)
    qfm.set('my_model', 'node', qfm.get('p', 'node'))
    np.testing.assert_array_equal(qfm.get_field('my_model'), qfm.get_field('p'))
