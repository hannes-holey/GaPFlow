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
"""Equation system of the implicit solver: term sets, changes after loading, user-defined DOFs, `Problem.set_input`."""
import itertools

import numpy as np
import pytest

from GaPFlow.implicit_setup import select_term_sets
from GaPFlow.parallel import MPI
from GaPFlow.problem import Problem
from GaPFlow.solver_implicit.equations import Equations
from GaPFlow.solver_implicit.physics.term_lib import (HANS_CAV, HANS_CAV_OSS, HANS_CAV_WALL_STRESS, P, REY, REY_CAV,
                                                      SETS, hans, reynolds)
from GaPFlow.solver_implicit.terms import Dof, TermSet, term

CONFIG = """
options:
    output: /tmp/equations_test
    write_freq: 1000
    silent: True
grid:
    Lx: 0.1
    Ly: 0.1
    Nx: 12
    Ny: 4
    xE: {x}
    xW: {x}
    yS: ['P', 'P', 'P']
    yN: ['P', 'P', 'P']
    xE_D: 877.7007
    xW_D: 877.7007
geometry:
    type: journal
    CR: 1.e-2
    eps: 0.7
    U: 0.1
    V: 0.
numerics:
    solver: {solver}
    dt: 1.e-3
    tol: 0.
    max_it: 5
properties:
    EOS: DH
    rho_ref: 877.7007
    P0: 101325
    C1: 3.5e7
    C2: 1.23
    shear: 0.0794
    bulk: 0.0
    p_cav: 1.e5
implicit_solver:
    equations: {equations}
"""
OPEN, PERIODIC = "['D', 'N', 'N']", "['P', 'P', 'P']"
REYNOLDS, HANS, HANS_WITH_CAV = '{reynolds: True, cavitation: True}', '{}', '{cavitation: True}'


def _problem(equations, x=OPEN, solver='implicit'):
    return Problem.from_string(CONFIG.format(equations=equations, x=x, solver=solver))


# -----------------------------------------------------------------------------
# User-defined transport equation
# -----------------------------------------------------------------------------

storage = term(
    name='tracer.storage', res='tracer', pde='d/dt(h c)', label='Storage',
    fun=lambda h, c, h_prev, c_prev, dt: (h * c - h_prev * c_prev) / dt,
    der={'c': lambda h, dt: h / dt})

advection = term(
    name='tracer.advection', res='tracer', test_deriv='x', pde='d/dx(h c U_bot / 2)', label='Advection',
    fun=lambda h, c, U_bot: -h * c * U_bot / 2,
    der={'c': lambda h, U_bot: -h * U_bot / 2})

C = Dof('c', grid='Q1', res='tracer')
TRACER = TermSet('TRACER', dofs=[C], terms=[storage, advection])


def test_user_dof():
    """Coupled to the Reynolds equation: pressure unchanged, the amount of the tracer is conserved."""
    ref = _problem(REYNOLDS, PERIODIC)
    ref.run()

    problem = _problem(REYNOLDS, PERIODIC)
    solver, fields = problem.fem_solver, problem.fem_solver.fields
    solver.equations.add(TRACER)
    c_init = 1. + np.sin(2 * np.pi * problem.decomp.xx / 0.1)
    fields.set_field('c', c_init[1:-1, 1:-1])
    amount = []

    def measure(ctx):
        amount.append(solver.integrate(fields.get('h', 'quad') * fields.get('c', 'quad')))
    solver.add_callback(measure, 'step_end')
    problem.run()

    np.testing.assert_allclose(fields.get_field('p'), ref.fem_solver.fields.get_field('p'), rtol=1e-8)
    np.testing.assert_allclose(amount, amount[0], rtol=1e-9)
    assert np.max(np.abs(fields.get_field('c') - c_init[1:-1, 1:-1])) > 1e-4
    assert problem.q.shape[0] == len(problem.solution_keys) == 2


# -----------------------------------------------------------------------------
# Changes of the configured system
# -----------------------------------------------------------------------------

def test_replace_equations():
    """Navier-Stokes input, replaced by the Reynolds equation: same result as with the Reynolds input."""
    ref = _problem(REYNOLDS)
    ref.run()

    problem = _problem(HANS_WITH_CAV)
    equations = problem.fem_solver.equations
    equations.clear()
    equations.add(REY_CAV)
    problem.run()
    for name in ('p', 'theta'):
        np.testing.assert_allclose(problem.fem_solver.fields.get_field(name), ref.fem_solver.fields.get_field(name),
                                   rtol=1e-9, atol=1e-12)
    assert problem.solution_keys == ['rho', 'jx', 'jy', 'theta']
    assert np.all(problem.q[1:3] == 0.)
    np.testing.assert_array_equal(problem.q[3][1:-1, 1:-1], problem.fem_solver.fields.get_field('theta'))


def test_dof_values_are_kept():
    problem = _problem(HANS_WITH_CAV)
    solver = problem.fem_solver
    solver.fields.set_field('jx', 3.)
    solver.equations.clear()
    assert solver.variables == [] and not solver.fields.is_field('jx')
    solver.equations.add(HANS_CAV)
    assert solver.variables == ['jx', 'jy', 'p', 'theta'] == solver.fields.variables
    assert solver.fields.get_field('jx').shape == problem.decomp.nb_subdomain_grid_pts_P2
    assert np.all(solver.fields.get_field('jx') == 3.)


def test_add_and_remove():
    problem = _problem(HANS_WITH_CAV)
    equations = problem.fem_solver.equations
    nb_terms = len(equations.terms)
    equations.remove_term('hans.mom_?.cav_wall_stress')
    assert len(equations.terms) < nb_terms
    equations.add(HANS_CAV_WALL_STRESS)
    assert len(equations.terms) == nb_terms

    equations.add(HANS_CAV_OSS)
    with pytest.raises(ValueError, match="DOF 'xi' is still used"):
        equations.remove_dof('xi')
    equations.remove_term('hans.*.oss_*')
    equations.remove_term('hans.oss_proj.*')
    equations.remove_dof('xi')
    assert equations.variables == ['jx', 'jy', 'p', 'theta']

    with pytest.raises(ValueError, match='no term matches'):
        equations.remove_term('reynolds.*')
    with pytest.raises(ValueError, match="term 'hans.mass.cav_storage' already exists"):
        equations.add_term(hans.mass.cav_storage)
    with pytest.raises(ValueError, match="DOF 'p' already exists"):
        equations.add_dof(P)
    with pytest.raises(ValueError, match="'mass' already belongs"):
        equations.add_dof(Dof('p2', grid='Q1', res='mass'))
    with pytest.raises(ValueError, match="already used by a field"):
        equations.add_dof(Dof('h_init', grid='Q1', res='gap'))

    problem._pre_run()
    with pytest.raises(RuntimeError, match='after the solver is initialized'):
        equations.clear()


def test_terms_are_owned_by_the_solver():
    """Two solvers in one process do not share term objects."""
    a, b = _problem(REYNOLDS), _problem(REYNOLDS)
    a._pre_run()
    assert not {id(t) for t in a.fem_solver.terms} & {id(t) for t in b.fem_solver.terms}
    assert a.fem_solver.terms[0].built and not b.fem_solver.terms[0].built


@pytest.mark.parametrize('change, message', [
    (lambda eq: eq.add(HANS_CAV_OSS), "derivative with respect to 'theta'"),
    (lambda eq: eq.add_dof(C), "DOF 'c': no term in its residual 'tracer'"),
    (lambda eq: eq.add_term(storage), "no DOF has the residual 'tracer'"),
    (lambda eq: eq.remove_term('hans.mass.flux_y'), r'every part 1\.\.'),
])
def test_link_errors(change, message):
    problem = _problem(HANS)
    change(problem.fem_solver.equations)
    with pytest.raises(ValueError, match=message):
        problem._pre_run()


def test_describe(capsys):
    problem = _problem(REYNOLDS)
    problem.fem_solver.equations.describe()
    if problem.decomp.rank == 0:
        out = capsys.readouterr().out
        assert 'DOFs: p (Q1, R_mass), theta (Q1, R_compl)' in out
        assert 'R_mass = 0  (row of p, reynolds.mass)' in out and '1/2: x' in out
        assert 'poiseuille_x' in out and 'needs:' in out


class _Fields:
    """Minimal storage."""

    def add_dof(self, name, grid):
        pass


def test_term_sets():
    """All combinations of the input flags give a consistent system, every set is used."""
    used = set()
    flags = ['ad', 'oss', 'fc', 'upg', 'squeeze', 'gap_shear', 'plane_shear', 'inertia', 'body_force']
    for cavitation, reynolds_, generalized, lateral in itertools.product([True, False], repeat=4):
        if (generalized and not (cavitation and reynolds_)) or (lateral and reynolds_):
            continue
        for values in itertools.product([True, False], repeat=len(flags)):
            active = dict(zip(flags, values))
            config = {'equations': {'energy': False, 'cavitation': cavitation, 'reynolds': reynolds_,
                                    'generalized_reynolds': generalized},
                      'physics': active, 'stabilization': active}
            equations = Equations(_Fields())
            for termset in select_term_sets(config, lateral):
                used.add(termset.name)
                equations.add(termset)
            equations.link()
    assert used == set(SETS)
    with pytest.raises(NotImplementedError, match='lateral'):
        select_term_sets({'equations': {'energy': False, 'cavitation': False, 'reynolds': True,
                                        'generalized_reynolds': False}, 'physics': {}, 'stabilization': {}}, True)


# -----------------------------------------------------------------------------
# Changes of the input
# -----------------------------------------------------------------------------

def test_set_input():
    """Same result as with the changed values in the file."""
    def changed(config):
        for old, new in (('U: 0.1', 'U: 0.2'), ('eps: 0.7', 'eps: 0.5'), ('shear: 0.0794', 'shear: 0.05'),
                         ('dt: 1.e-3', 'dt: 2.e-3'), ('bulk: 0.0', 'bulk: 0.0\n    slip_length: 1.e-4')):
            assert old in config
            config = config.replace(old, new)
        return config
    ref = Problem.from_string(changed(CONFIG.format(equations=HANS, x=OPEN, solver='implicit')))
    ref.run()

    problem = _problem(HANS)
    for key, value in (('geometry.U_bot', 0.2), ('geometry.eps', 0.5), ('properties.shear', 0.05),
                       ('numerics.dt', 2e-3), ('properties.slip_length', 1e-4)):
        problem.set_input(key, value)
        assert problem.get_input(key) == value
    problem.run()
    np.testing.assert_allclose(problem.q, ref.q, rtol=1e-12)
    np.testing.assert_allclose(problem.topo.h, ref.topo.h, rtol=1e-12)
    assert problem.simtime == ref.simtime


def test_set_input_keeps_user_models():
    problem = _problem(HANS)
    models = problem.fem_solver.models
    models.set_custom_function('eta', lambda p: 0.1)
    problem.set_input('properties.shear', 0.05)
    problem._pre_run()
    np.testing.assert_allclose(problem.fem_solver.fields.get_field('eta'), 0.1)


def test_set_input_during_run():
    problem = _problem(REYNOLDS)
    problem._pre_run()
    problem.set_input('geometry.U_bot', 0.3)
    problem.set_input('geometry.eps', 0.5)
    problem.update()
    fields = problem.fem_solver.fields
    assert np.all(fields.get_field('U_bot') == 0.3)
    np.testing.assert_allclose(fields.get_field('h'), problem.topo.h[1:-1, 1:-1])
    h_max = problem.decomp.comm.allreduce(float(problem.topo.h.max()), op=MPI.MAX)
    assert h_max < 1.5 * 1e-2 * 0.1 / (2 * np.pi) * 1.01
    with pytest.raises(ValueError, match='before the first time step'):
        problem.set_input('properties.shear', 1.)


def test_set_input_errors():
    problem = _problem(HANS)
    for key in ('implicit_solver.equations.cavitation', 'implicit_solver.physics.inertia',
                'properties.elastic.enabled'):
        with pytest.raises(ValueError, match='is fixed after loading'):
            problem.set_input(key, True)
    with pytest.raises(KeyError, match='the first part must be one of'):
        problem.set_input('grid.Nx', 10)
    with pytest.raises(KeyError, match='is not part of the input'):
        problem.set_input('geometry.hmin', 1.)


def test_set_input_explicit():
    problem = _problem(HANS, solver='explicit')
    problem.set_input('geometry.U_bot', 0.2)
    problem.set_input('geometry.eps', 0.5)
    assert problem.fem_solver is None and problem.geo['U_bot'] == 0.2
    np.testing.assert_allclose(problem.q[1], 877.7007 * 0.2 / 2.1)
    assert problem.topo.h.max() < 1.5 * 1e-2 * 0.1 / (2 * np.pi) * 1.01
    assert REY.dofs == [P]
