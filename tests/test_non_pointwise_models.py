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
"""Non-pointwise models, gap height, models evaluated once per step, and callbacks of the implicit solver.

Also runs in parallel: mpirun -np 2 python -m pytest tests/test_non_pointwise_models.py
"""
import numpy as np
import pytest

from GaPFlow.implicit_output import update_fields
from GaPFlow.problem import Problem
from GaPFlow.solver_implicit.callbacks import CallbackContext
from GaPFlow.solver_implicit.physics.callback_lib import ForceBalance
from GaPFlow.solver_implicit.physics.model_lib import make_elastic_deformation

CONFIG = """
options:
    silent: True
    save_output: False
grid:
    Lx: 0.1
    Ly: 0.1
    Nx: 8
    Ny: 6
    xE: ['D', 'N', 'N']
    xW: ['D', 'N', 'N']
    yS: {y}
    yN: {y}
    xE_D: 877.7007
    xW_D: 877.7007
geometry:
    type: parabolic
    hmax: 2e-4
    hmin: 1e-4
    U: 1.0
    V: 0.0
numerics:
    solver: fem
    dt: 1e-5
    max_it: 5
properties:
    EOS: DH
    rho_ref: 877.7007
    P0: 101325
    C1: 3.5e7
    C2: 1.23
    shear: 0.0794
    bulk: 0.0
    p_cav: 0.0
    {elastic}
fem_solver:
    max_iter: 3
    R_norm_tol: 0.
    equations:
        reynolds: True
        generalized_reynolds: {generalized}
        cavitation: {generalized}
    physics:
        einm: {einm}
{force_balance}
"""
FORCE_BALANCE = """
force_balance:
    force: 100.
    rigid_height_variation:
        enabled: True
"""


def _problem(elastic='', einm=False, generalized=False, force_balance=''):
    # the half space with one periodic direction (ContactMechanics) is serial only
    y = "['N', 'N', 'N']" if elastic else "['P', 'P', 'P']"
    return Problem.from_string(CONFIG.format(y=y, elastic=elastic, einm=einm, generalized=generalized,
                                             force_balance=force_balance))


def _context(solver, stage, step=1, alpha=1.):
    return CallbackContext(stage=stage, it=0, step=step, t=0., dt=1e-5, alpha=alpha, fields=solver.fields)


# -----------------------------------------------------------------------------
# Non-pointwise models
# -----------------------------------------------------------------------------

@pytest.mark.parametrize('layout', ['local', 'rank0'])
def test_whole_field_model(layout):
    """Arguments: field, pointwise model and own value; the output is an argument of a pointwise model."""
    problem = _problem()
    solver, d = problem.solver, problem.decomp
    ranks, expected_shape = [], d.local_shape_padded if layout == 'local' else d.nb_domain_grid_pts

    def T(T, h, p_scaled):
        ranks.append(d.rank)
        assert T.shape == h.shape == p_scaled.shape == expected_shape
        return T + h + p_scaled

    solver.models.set_custom_function('p_scaled', lambda p: 1e-5 * p)
    solver.models.set_custom_function('T', T, pointwise=False, layout=layout)
    solver.models.set_custom_function('eta', lambda p, T: 0.01 * T)
    solver.fields.set_field('T', 300.)
    problem._pre_run()

    fields = solver.fields
    added = fields.get_field('h') + 1e-5 * fields.get_field('p')
    np.testing.assert_allclose(fields.get_field('T'), 300. + added, rtol=1e-14)
    solver.update_quad()
    np.testing.assert_allclose(fields.get_field('T'), 300. + 2 * added, rtol=1e-14)
    np.testing.assert_allclose(fields.get('eta', 'quad'), 0.01 * fields.get('T', 'quad'), rtol=1e-14)
    assert len(ranks) == (2 if layout == 'local' or d.rank == 0 else 0)


def test_whole_field_relaxation():
    problem = _problem()
    solver = problem.solver
    solver.models.set_custom_function('T', lambda p: 1e-3 * p, pointwise=False, relaxation_factor=0.2)
    problem._pre_run()
    old = solver.fields.get_field('T')
    np.testing.assert_allclose(old, 1e-3 * solver.fields.get_field('p'))
    solver.fields.set_field('p', 2e5)
    solver.update_quad()
    np.testing.assert_allclose(solver.fields.get_field('T'), 0.8 * old + 0.2 * 200.)


def test_update_once_per_step():
    """The whole-field model keeps its initial value until the first step; both are frozen within the step."""
    problem = _problem()
    solver, fields = problem.solver, problem.solver.fields
    solver.models.set_custom_function('T', lambda T: T + 1., pointwise=False, update='step')
    solver.models.set_custom_function('eta', lambda p, T: 0.01 * T + 1e-8 * p, update='step')
    fields.set_field('T', 300.)
    problem._pre_run()
    assert np.all(fields.get_field('T') == 300.)

    for step in (1, 2):
        p_old = fields.get_field('p')
        problem.update()
        assert np.all(fields.get_field('T') == 300. + step)
        np.testing.assert_allclose(fields.get_field('eta'), 0.01 * (300. + step) + 1e-8 * p_old, rtol=1e-12)
        eta = fields.get('eta', 'quad').copy()
        solver.update_quad()
        np.testing.assert_array_equal(fields.get('eta', 'quad'), eta)


# -----------------------------------------------------------------------------
# Gap height
# -----------------------------------------------------------------------------

def test_gap_height_components():
    """Set before and after the initialization; `problem.topo` follows after every step."""
    problem = _problem()
    fields, inner = problem.solver.fields, np.s_[1:-1, 1:-1]
    h = 1e-4 * (1. + problem.decomp.xx)
    fields.set_field('h_init', h, padded=True)
    problem._pre_run()
    np.testing.assert_array_equal(fields.get_field('h'), h[inner])
    np.testing.assert_array_equal(problem.topo.h[inner], h[inner])

    fields.set_field('h_rigid', 1e-5)
    problem.update()
    np.testing.assert_allclose(fields.get_field('h'), h[inner] + 1e-5, rtol=1e-14)
    np.testing.assert_allclose(fields.get_field('h_prev'), h[inner], rtol=1e-14)
    np.testing.assert_array_equal(problem.topo.h[inner], fields.get_field('h'))
    with pytest.raises(NotImplementedError, match='h_init'):
        problem.topo.set_mapped_height(h)


ELASTIC = 'elastic: {E: 1.e9, v: 0.3, alpha_underrelax: 1.0, reference_point: center, n_images: 2}'


def test_elastic_deformation():
    problem = _problem(elastic=ELASTIC)
    problem._pre_run()
    solver, fields, d = problem.solver, problem.solver.fields, problem.decomp
    p = 1e5 * (1. + np.sin(np.pi * d.xx / 0.1))
    fields.set_field('p', p, padded=True)
    solver.update_quad()

    defo_fun, G3 = make_elastic_deformation(d, problem.prop)
    u = defo_fun(p)
    np.testing.assert_allclose(fields.get_field('h'), fields.get_field('h_init') + u[1:-1, 1:-1], rtol=1e-12)
    update_fields(problem)
    np.testing.assert_allclose(problem.topo.deformation[1:-1, 1:-1], u[1:-1, 1:-1], rtol=1e-8, atol=1e-14)
    assert G3.shape == (3, 3) and np.all(G3[1, 1] >= G3) and np.all(G3 > 0.)

    u_global = d.gather_global(u)
    if d.rank == 0:
        assert u_global[4, 3] == 0.


def test_elastic_jacobian_with_pressure_model():
    """The elastic part of the Jacobian is proportional to dp_zz/dp."""
    def elastic_part(p_zz):
        M = []
        for einm in (True, False):
            problem = _problem(elastic=ELASTIC, einm=einm, generalized=True)
            problem.solver.models.set_custom_function('p_zz', p_zz)
            problem._pre_run()
            M.append(problem.solver.get_M().copy())
        return M[0] - M[1]

    ref = elastic_part(lambda p: p)
    assert np.any(ref != 0.)
    # constant shift: same deformation, since the reference pressure is subtracted
    np.testing.assert_allclose(elastic_part(lambda p: p - 1e5), ref, rtol=1e-6, atol=1e-9 * np.max(np.abs(ref)))
    np.testing.assert_allclose(elastic_part(lambda p: 2. * p), 2. * ref, rtol=1e-6, atol=1e-9 * np.max(np.abs(ref)))


def test_einm_factor():
    """Solution of x = G (dp_zz_dp + dp_zz_dh x) with G of the same node, also for a replaced p_zz."""
    problem = _problem(elastic=ELASTIC, einm=True, generalized=True)
    G = float(make_elastic_deformation(problem.decomp, problem.prop)[1][1, 1])
    problem.solver.models.set_custom_function('p_zz', lambda p, h: 0.9 * p - 0.3 / G * 1e-8 / h)
    problem._pre_run()
    h = problem.solver.fields.get('h', 'quad')
    factor = problem.solver.fields.get('einm_factor', 'quad')
    np.testing.assert_allclose(G * factor, G * (0.9 + 0.3 / G * 1e-8 / h ** 2 * G * factor), rtol=1e-12)
    assert np.all(factor > 0.9) and np.max(factor) > 1.

    problem = _problem(elastic=ELASTIC, einm=True, generalized=True)
    problem._pre_run()
    assert np.all(problem.solver.fields.get('einm_factor', 'quad') == 1.)
    assert np.all(problem.solver.fields.get_field('einm_factor') == 1.)


# -----------------------------------------------------------------------------
# Callbacks
# -----------------------------------------------------------------------------

def test_callback_stages():
    problem = _problem()
    calls = []
    problem.solver.add_callback(lambda ctx: calls.append((ctx.stage, ctx.it, ctx.step, ctx.t)),
                                ['pre_run', 'step_start', 'iteration_start', 'iteration_end', 'step_end'])
    problem._pre_run()
    problem.update()
    iterations = [(stage, it) for it in range(3) for stage in ('iteration_start', 'iteration_end')]
    assert [call[:2] for call in calls] == [('pre_run', 0), ('step_start', 0), *iterations, ('step_end', 2)]
    assert calls[0][2:] == (0, 0.) and all(call[2:] == (1, 1e-5) for call in calls[1:])


def test_callback_sets_field():
    """Time-dependent field at the beginning of the step."""
    problem = _problem()
    problem.solver.add_callback(lambda ctx: ctx.fields.set_field('U_bot', 1. + ctx.t), 'step_start')
    problem._pre_run()
    problem.update()
    np.testing.assert_allclose(problem.solver.fields.get('U_bot', 'quad'), 1. + 1e-5, rtol=1e-14)


def test_callback_errors():
    solver = _problem(force_balance=FORCE_BALANCE).solver
    with pytest.raises(ValueError, match='unknown stage'):
        solver.add_callback(print, 'step')
    second = ForceBalance(solver.domain, 1.)
    with pytest.raises(ValueError, match='already a callback'):
        solver.add_callback(second, 'step_start')
    solver.add_callback(second, 'step_start', name='second')


def test_force_balance_controller():
    """Descent until the force is too high, then halved steps after every change of sign."""
    problem = _problem(force_balance=FORCE_BALANCE)
    problem._pre_run()
    control, solver, fields = problem.load_control, problem.solver, problem.solver.fields
    control.ambient_pressure = 1e5
    control.force = 100.
    h_min = problem.decomp.comm.allreduce(fields.get_field('h').min(), op=min)
    g = problem.grid
    area = g['Nx'] * g['dx'] * g['Ny'] * g['dy']  # every node counts with dx * dy

    def step(load):
        fields.set_field('p', 1e5 + load / area)
        before = fields.get_field('h_rigid').max()
        control(_context(solver, 'step_start'))
        control(_context(solver, 'iteration_end', alpha=6.))
        return (fields.get_field('h_rigid').max() - before) / (h_min / 50.)

    changes = [step(load) for load in (50., 50., 150., 150., 150., 80., 100.)]
    np.testing.assert_allclose(changes, [-1., -1., 0., 0.5, 0.5, -0.25, 0.], atol=1e-9)
    assert control.converged


def test_force_balance_hold():
    """The relative lag of the relaxed gap height is exact, and prevents a change of the gap."""
    problem = _problem(force_balance=FORCE_BALANCE)
    problem._pre_run()
    solver, fields = problem.solver, problem.solver.fields
    control = ForceBalance(problem.decomp, 1e6, hold_tol=0.05, relaxation_factor=0.2)
    h_old, h_computed = 1e-4, 2e-4
    fields.set_field('h', h_old)
    control(_context(solver, 'iteration_start'))
    h = 0.8 * h_old + 0.2 * h_computed
    fields.set_field('h', h)
    control(_context(solver, 'step_end'))
    assert control.h_discrepancy == pytest.approx((h_computed - h) / h)
    control(_context(solver, 'step_start'))
    assert np.all(fields.get_field('h_rigid') == 0.)
    control.hold_tol = 0.
    control(_context(solver, 'step_start'))
    assert np.all(fields.get_field('h_rigid') < 0.)


def test_describe(capsys):
    problem = _problem(elastic=ELASTIC, einm=True, generalized=True, force_balance=FORCE_BALANCE)
    problem._pre_run()
    capsys.readouterr()
    problem.solver.models.describe()
    text = ' '.join(capsys.readouterr().out.split())
    if problem.decomp.rank == 0:
        for part in ('h_init, h_rigid, p_zz', 'whole field (local), every iteration', 'dh/dp = G3 * einm_factor',
                     'h_rigid', "callbacks 'step_start' ForceBalance", 'not connected'):
            assert part in text
