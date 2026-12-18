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
"""Boundary conditions (`solver.bcs`), initial condition, and the solver without a `Problem`."""
import numpy as np
import pytest

from GaPFlow import FEMSolver, Problem
from GaPFlow.parallel import DomainDecomposition, MPI
from GaPFlow.solver_implicit.physics.model_lib import make_eta, make_rho
from GaPFlow.solver_implicit.physics.term_lib import REY_CAV
from GaPFlow.solver_implicit.terms import Dof, TermSet, term

CONFIG = """
options:
    output: /tmp/boundary_test
    write_freq: 1000
    silent: True
grid:
    Lx: 0.1
    Ly: 0.1
    Nx: 12
    Ny: 4
    xE: ['D', 'N', 'N']
    xW: ['D', 'N', 'N']
    yS: [{y}]
    yN: [{y}]
    xE_D: 877.7007
    xW_P: 2.e5
geometry:
    type: parabolic
    hmax: 2.e-4
    hmin: 1.e-4
    U: 0.1
    V: 0.
numerics:
    solver: implicit
    dt: 1.e-3
    tol: 0.
    max_it: 3
properties:
    EOS: DH
    rho_ref: 877.7007
    P0: 101325
    C1: 3.5e7
    C2: 1.23
    shear: 0.0794
    bulk: 0.0
    p_cav: 0.
implicit_solver:
    equations: {equations}
"""
REYNOLDS, HANS = '{reynolds: True, cavitation: True}', '{cavitation: True}'


def _problem(equations=REYNOLDS, y="'P', 'P', 'P'"):
    return Problem.from_string(CONFIG.format(equations=equations, y=y))


# -----------------------------------------------------------------------------
# Functions
# -----------------------------------------------------------------------------

def test_function_arguments():
    """Everything at the boundary node, current values."""
    problem = _problem(HANS)
    solver, fields, d = problem.fem_solver, problem.fem_solver.fields, problem.decomp
    args = {}

    def value(p, rho, jx, h, d_dx_p, p_prev, x_physical, y_norm, t):
        args.update(p=p, rho=rho, jx=jx, h=h, d_dx_p=d_dx_p, p_prev=p_prev, x_physical=x_physical, y_norm=y_norm, t=t)
        return 2e5

    solver.bcs.set('p', 'E', 'D', value)
    problem.run()
    solver.bcs.apply()
    if not d.is_at_xE:
        assert not args
        return
    assert args.pop('t') == pytest.approx(3e-3)
    np.testing.assert_array_equal(args.pop('x_physical'), d.xx[-2])
    np.testing.assert_array_equal(args.pop('y_norm'), d.yy_norm[-2])
    args.pop('p_prev')
    for name, a in args.items():
        np.testing.assert_allclose(a, fields.get(name, 'node')[-2], rtol=1e-12, err_msg=name)


def test_function_on_both_grids():
    """Values along the side: exact at the Q1 nodes, interpolated to the Q2 nodes."""
    problem = _problem(HANS)
    solver, d = problem.fem_solver, problem.decomp
    solver.bcs.set('p', 'W', 'D', lambda y_norm: 1e5 * (1. + y_norm))
    solver.bcs.set('jx', 'E', 'D', lambda y_norm: 10. * y_norm)
    solver.bcs.set('p', 'E', 'N', 0.)
    problem.run()
    if d.is_at_xW:
        np.testing.assert_allclose(solver.fields.nf('p')[1, 1:-1], 1e5 * (1. + d.yy_norm[1, 1:-1]))
    if d.is_at_xE:
        jx = solver.fields.nf('jx')[-3, 2:-2]
        np.testing.assert_allclose(jx[::2], 10. * d.yy_norm[-2, 1:-1])
        np.testing.assert_allclose(jx[1:-1:2], (jx[:-2:2] + jx[2::2]) / 2)


def test_time():
    """`t` is the time at the end of the step, also for models."""
    problem = _problem()
    solver = problem.fem_solver
    solver.bcs.set('p', 'W', 'D', lambda t: 1e5 * (1. + 100. * t))
    solver.models.set_custom_function('eta', lambda t, x_norm: 0.1 * (1. + t) * (1. + x_norm))
    problem._pre_run()
    for step in (1, 2):
        problem.update()
        t = step * 1e-3
        assert problem.simtime == solver.t == pytest.approx(t)
        if problem.decomp.is_at_xW:
            np.testing.assert_allclose(solver.fields.nf('p')[0], 1e5 * (1. + 100. * t))
        fields = solver.fields
        np.testing.assert_allclose(fields.get_field('eta', padded=True),
                                   0.1 * (1. + t) * (1. + problem.decomp.xx_norm))
        np.testing.assert_allclose(fields.get('eta', 'quad'), 0.1 * (1. + t) * (1. + fields.get('x_norm', 'quad')))


# -----------------------------------------------------------------------------
# User-defined DOF
# -----------------------------------------------------------------------------

diffusion_x = term(name='tracer.diffusion_x', res='tracer', test_deriv='x', ibp=True, pde='-d2c/dx2', label='Diffusion',
                   fun=lambda d_dx_c: d_dx_c, der={'d_dx_c': lambda: 1.})
diffusion_y = term(name='tracer.diffusion_y', res='tracer', test_deriv='y', ibp=True, pde='-d2c/dy2', label='Diffusion',
                   fun=lambda d_dy_c: d_dy_c, der={'d_dy_c': lambda: 1.})
TRACER = TermSet('TRACER', dofs=[Dof('c', grid='Q1', res='tracer')], terms=[diffusion_x, diffusion_y])


@pytest.mark.parametrize('type_E, value_E', [('D', 1.), ('N', 5.), ('N', lambda c_out: c_out)])
def test_user_dof(type_E, value_E):
    """Linear profile between the boundary node in the west (c = 0) and the condition in the east."""
    problem = _problem()
    solver = problem.fem_solver
    solver.equations.add(TRACER)
    solver.fields.add_field('c_out', 5.)
    solver.bcs.set('c', 'W', 'D', 0.)
    solver.bcs.set('c', 'E', type_E, value_E)
    problem.run()
    slope = 1. / 0.1 if type_E == 'D' else 5.
    np.testing.assert_allclose(solver.fields.get_field('c'), slope * problem.decomp.xx[1:-1, 1:-1], atol=1e-6)


# -----------------------------------------------------------------------------
# Switched per node
# -----------------------------------------------------------------------------

def _tracer(**condition_W):
    """Tracer with a condition in the west and c = 0 in the east, after the run."""
    problem = _problem()
    solver = problem.fem_solver
    solver.equations.add(TRACER)
    solver.bcs.set('c', 'W', **condition_W)
    solver.bcs.set('c', 'E', 'D', 0.)
    problem.run()
    return problem, solver


@pytest.mark.parametrize('plain, switched', [
    (dict(type='D', value=1.), dict(where=lambda x_norm: x_norm > -1., then=('D', 1.), otherwise=('N', 3.))),
    (dict(type='N', value=-5.), dict(where=lambda x_norm: x_norm > -1., then=('N', -5.), otherwise=('D', 3.))),
    (dict(type='N', value=-5.), dict(where=lambda x_norm: x_norm < -1., then=('D', 3.), otherwise=('N', -5.))),
])
def test_switched_on_all_nodes(plain, switched):
    """The same as the plain condition if `where` selects all or no nodes."""
    c_plain = _tracer(**plain)[1].fields.get_field('c')
    c_switched = _tracer(**switched)[1].fields.get_field('c')
    np.testing.assert_allclose(c_switched, c_plain, rtol=1e-12, atol=1e-14)


def test_switched_per_node():
    """Dirichlet nodes from `where`, frozen per time step (here they move with the time), the other nodes Neumann with
    their value on the full side."""
    def where(t, y_norm):
        return y_norm < 100. * t + 0.05

    problem, solver = _tracer(where=where, then=('D', 1.), otherwise=('N', -2.))
    d, c = problem.decomp, solver.fields.nf('c')
    R = solver.get_R(solver.get_q_nodal())
    assert np.abs(R[solver._sol_slices['c']]).max() < 1e-10

    inner = slice(1, -1)
    expected = d.yy_norm[1] < 0.35
    assert d.comm.allreduce(int(expected[inner].sum()) if d.is_at_xW else 0, op=MPI.SUM) > 0
    if d.is_at_xW:
        np.testing.assert_array_equal(solver.bcs.dirichlet['c', 'W'], expected)
        np.testing.assert_allclose(c[1, inner][expected[inner]], 1.)
        assert np.all(np.abs(c[1, inner][~expected[inner]] - 1.) > 1e-3)
        np.testing.assert_array_equal(solver.bcs.neumann_values['c', 'W'], -2.)


def test_switched_errors():
    problem = _problem()
    bcs = problem.fem_solver.bcs
    with pytest.raises(ValueError, match='not `type` and `value`'):
        bcs.set('p', 'W', 'D', 1e5, where=lambda x_norm: x_norm > 0., then=('D', 1.), otherwise=('N', 0.))
    with pytest.raises(ValueError, match='give `then` and `otherwise`'):
        bcs.set('p', 'W', where=lambda x_norm: x_norm > 0., then=('D', 1.))
    with pytest.raises(ValueError, match="type 'D' or 'N'"):
        bcs.set('p', 'W', where=lambda x_norm: x_norm > 0., then=('D', 1.), otherwise=('R', 0.))
    problem._pre_run()
    with pytest.raises(RuntimeError, match='type cannot be changed'):
        bcs.set('p', 'W', where=lambda x_norm: x_norm > 0., then=('D', 1e5), otherwise=('N', 0.))


# -----------------------------------------------------------------------------
# Input file
# -----------------------------------------------------------------------------

def test_conditions_of_the_input():
    """Density and pressure values; a change of the input keeps conditions that the user has replaced."""
    problem = _problem()
    bcs, fields = problem.fem_solver.bcs, problem.fem_solver.fields
    assert bcs.conditions['p', 'W'] == ('D', 2e5)
    assert bcs.conditions['p', 'E'] == ('D', pytest.approx(101325.))
    np.testing.assert_allclose(fields.get_field('p'), 101325.)

    bcs.set('p', 'E', 'D', 3e5)
    fields.set_field('p', 1e5)
    problem.set_input('properties.shear', 0.1)
    assert bcs.conditions['p', 'E'] == ('D', 3e5)
    np.testing.assert_allclose(fields.get_field('p'), 1e5)
    problem.set_input('properties.P0', 1e5)
    problem.set_input('properties.rho_init', 880.)
    assert fields.get_field('p').min() > 1.05e5


def test_errors():
    problem = _problem()
    solver = problem.fem_solver
    with pytest.raises(ValueError, match='is periodic'):
        solver.bcs.set('p', 'S', 'D', 0.)
    with pytest.raises(ValueError, match="type 'D' or 'N'"):
        solver.bcs.set('p', 'W', 'R', 0.)
    solver.equations.add(TRACER)
    solver.bcs.set('c', 'W', 'D', 0.)
    with pytest.raises(ValueError, match=r"are missing: 'c' \(E\)"):
        problem.run()

    problem = _problem()
    problem._pre_run()
    problem.fem_solver.bcs.set('p', 'W', 'D', 1e5)
    with pytest.raises(RuntimeError, match='type cannot be changed'):
        problem.fem_solver.bcs.set('p', 'W', 'N', 0.)
    with pytest.raises(ValueError, match='only possible for all variables'):
        _problem(y="'P', 'N', 'P'")


# -----------------------------------------------------------------------------
# Solver without a `Problem`
# -----------------------------------------------------------------------------

def _standalone(prop, h):
    domain = DomainDecomposition(Nx=12, Ny=4, Lx=0.1, Ly=0.1, periodic=(False, True))
    solver = FEMSolver(domain, options={'R_norm_tol': 1e-6})
    solver.equations.add(REY_CAV)
    for name, value in dict(U_bot=0.1, U_top=0., V_bot=0., V_top=0., p_cav=0., fb_p_ref=1e5, dt=1e-3).items():
        solver.fields.add_field(name, value)
    solver.fields.add_field('h', h, padded=True)
    solver.models.set_custom_function('rho', make_rho(prop))
    solver.models.set_custom_function('eta', make_eta(prop))
    for side, p in (('W', 2e5), ('E', 101325.)):
        solver.bcs.set('p', side, 'D', p)
        solver.bcs.set('theta', side, 'D', 0.)
    solver.fields.set_field('p', 101325.)
    solver.link()
    return solver


def test_standalone(tmp_path):
    """Same result as with a `Problem`; time step as argument, integral, checkpoint."""
    problem = _problem()
    problem.run()
    solver = _standalone(problem.prop, problem.topo.h)
    for _ in range(3):
        status = solver.advance()
    assert status['converged'] and status['step'] == 3 and status['t'] == pytest.approx(3e-3)
    assert status['R_norm'] < 1e-6 and status['iterations'] == len(solver.R_norm_history[-1])
    for name in ('p', 'theta', 'rho'):
        np.testing.assert_allclose(solver.fields.get_field(name), problem.fem_solver.fields.get_field(name),
                                   rtol=1e-9, atol=1e-12)
    assert solver.integrate('p') == pytest.approx(problem.physical_record()['load'], rel=1e-9)
    assert solver.integrate('rho') == pytest.approx(877.7 * 0.1 * 0.1, rel=0.01)

    path = MPI.COMM_WORLD.bcast(str(tmp_path / 'state.npz'), root=0)
    solver.save_state(path)
    restarted = _standalone(problem.prop, problem.topo.h)
    restarted.load_state(path)
    for s in (solver, restarted):
        s.advance(2e-3)
    assert restarted.step == 4 and restarted.t == solver.t == pytest.approx(5e-3)
    np.testing.assert_allclose(restarted.fields.get_field('p'), solver.fields.get_field('p'), rtol=1e-12)


def test_missing_time_step():
    solver = FEMSolver(DomainDecomposition(Nx=4, Ny=4, Lx=1., Ly=1., periodic=(True, True)))
    with pytest.raises(ValueError, match="field 'dt'"):
        solver.link()
