"""Finite-difference verification of the generalized Reynolds terms (Elrod-Adams
cavitation), term by term, see `test_fem_assembly_fd.py` for the infrastructure.

Two variants:
- 'default': built-in epsilon = rho h^3/(12 eta) and rho_eff = rho, no piezoviscosity
  (with piezoviscosity, the nodal eta is interpolated to the quad points while deta/dp
  is evaluated pointwise, so the Jacobian is exact only up to the interpolation error).
- 'custom': user epsilon(p, h) with DH EoS and Barus law, user rho_eff(p, h).
"""
import jax.numpy as jnp
import numpy as np
import pytest

from GaPFlow.problem import Problem
from GaPFlow.solver_implicit.solver import FEMSolver
from GaPFlow.solver_implicit.physics.model_lib import make_epsilon, make_rho_invert
from GaPFlow.solver_implicit.physics.term_lib import gen_reynolds, reynolds, shared

from test_fem_assembly_fd import compute_fd_jacobian, free_columns, rel_err, solver_terms, _set_and_sync


CONFIG = """
options:
    output: /tmp/fem_gen_reynolds_fd
    write_freq: 1000
    silent: True

grid:
    Lx: 0.1
    Ly: 0.1
    Nx: 5
    Ny: 3
    xE: ['D', 'N', 'N']
    xW: ['D', 'N', 'N']
    yS: ['P', 'P', 'P']
    yN: ['P', 'P', 'P']
    xE_D: 877.7007
    xW_D: 877.7007
    yS_D: 877.7007
    yN_D: 877.7007

geometry:
    type: parabolic_2d
    hmax: 2e-4
    hmin: 1e-4
    U: 1.0
    V: 2.0

numerics:
    solver: implicit
    dt: 1e-8
    tol: 1e-6
    max_it: 100

implicit_solver:
    equations:
        reynolds: True
        cavitation: True
        generalized_reynolds: True

properties:
    EOS: DH
    rho_ref: 877.7007
    P0: 101325
    C1: 3.5e7
    C2: 1.23
    shear: 0.0794
    bulk: 0.0
    p_cav: 0.0
"""

P0, RHO0, C1, C2 = 101325., 877.7007, 3.5e7, 1.23
ETA0, AB, H_REF = 0.0794, 2e-8, 1e-4


def _rho_dh(p):
    u = p - P0
    return RHO0 * (C2 * u + C1) / (u + C1)


def _epsilon(p, h):
    return _rho_dh(p) * h ** 3 / (12.0 * ETA0 * jnp.exp(AB * p))


def _rho_eff(p, h):
    return _rho_dh(p) * (1.0 + 0.1 * h / H_REF)


TOL = 1e-6

TERMS = [
    gen_reynolds.mass.storage,
    gen_reynolds.mass.poiseuille_x, gen_reynolds.mass.poiseuille_y,
    gen_reynolds.mass.couette_x, gen_reynolds.mass.couette_y,
    shared.compl.fischer_burmeister,
]


PIEZO = """    piezo:
        name: Barus
        aB: 1.e-6
"""


def _p_dh(rho):
    return P0 + C1 * (rho / RHO0 - 1.0) / (C2 - rho / RHO0)


def _make_solver(variant: str) -> FEMSolver:
    problem = Problem.from_string(CONFIG + (PIEZO if variant == 'piezo' else ''))
    models = problem.fem_solver.models
    if variant == 'user_eos':
        rho = make_rho_invert(lambda rho, h: _p_dh(rho))
        models.set_custom_function('rho', rho)
        models.set_custom_function('rho_eff', rho)
        models.set_custom_function('epsilon', make_epsilon(problem.prop, rho))
    if variant == 'custom':
        models.set_custom_function('epsilon', _epsilon)
        models.set_custom_function('rho_eff', _rho_eff)
    problem._pre_run()
    return problem.solver


def _init_state(solver: FEMSolver) -> None:
    """Half full-film (p ramp, theta at floor), half cavitated (p = p_cav, theta ramp)."""
    p_cav = solver.fields.get_field('p_cav').flat[0]
    q = solver.get_q_nodal().copy()

    p_sl = solver._sol_slices['p']
    theta_sl = solver._sol_slices['theta']
    n_p = p_sl.stop - p_sl.start
    n_full_film = n_p // 2

    p_vals = np.full(n_p, p_cav)
    theta_vals = np.full(n_p, np.finfo(float).eps)
    p_vals[:n_full_film] = p_cav + np.linspace(1e4, 1e6, n_full_film)
    theta_vals[n_full_film:] = np.linspace(1e-3, 0.5, n_p - n_full_film)

    q[p_sl] = p_vals
    q[theta_sl] = theta_vals
    _set_and_sync(solver, q)

    solver.fields.qf('h_prev')[:] *= 0.9


@pytest.fixture(scope='module', params=['default', 'piezo', 'user_eos', 'custom'])
def solver(request):
    s = _make_solver(request.param)
    _init_state(s)
    return s


@pytest.mark.parametrize('term', TERMS, ids=[t.name for t in TERMS])
def test_jacobian(solver, term):
    _check_term(solver, term)


def _check_term(solver, term):
    all_terms = solver.assembly.assembly_terms
    try:
        solver.assembly.assembly_terms = solver_terms(solver, term)
        free = free_columns(solver)
        M = solver.get_M_dense()[:, free]
        J = compute_fd_jacobian(solver)[:, free]
        assert np.linalg.norm(J) > 1e-10, f"{term.name}: FD Jacobian is essentially zero"
        err = rel_err(M, J)
        assert err < TOL, f"{term.name}: rel_err={err:.2e} >= {TOL:.0e}"
    finally:
        solver.assembly.assembly_terms = all_terms


STANDARD_TERMS = [reynolds.mass.cav_storage, reynolds.mass.poiseuille_x, reynolds.mass.poiseuille_y]


@pytest.fixture(scope='module')
def standard_solver():
    """Standard Reynolds equation with piezoviscosity."""
    problem = Problem.from_string(CONFIG.replace('generalized_reynolds: True', 'generalized_reynolds: False') + PIEZO)
    problem._pre_run()
    _init_state(problem.solver)
    return problem.solver


@pytest.mark.parametrize('term', STANDARD_TERMS, ids=[t.name for t in STANDARD_TERMS])
def test_jacobian_standard_reynolds(standard_solver, term):
    _check_term(standard_solver, term)
