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

# flake8: noqa: E501
"""Finite-difference verification of `assemble_matrix` against `assemble_rhs`,
term by term, on one DH + Elrod-Adams cavitation configuration.

Excluded (not tolerance-relaxed, excluded): hans.mass.ad_*, oss_*, fc_* -- stabilization coefficients depending on
jx/jy/theta but frozen by design. The UPG coefficients only depend on the sign of
jx/jy, so the UPG terms are included.

Elastic/force-balance are off because EINM terms use a cutoff, giving only
approximate gradients.

Energy-equation terms are out of scope.
"""
import numpy as np
import pytest

from GaPFlow.problem import Problem
from GaPFlow.solver_implicit.solver import FEMSolver
from GaPFlow.solver_implicit.physics.term_lib import HANS_WALL_PRESSURE, hans, shared

# =============================================================================
# Problem configuration
#
# Dowson-Higginson EOS + cavitation, Barus piezoviscosity, and
# every physics flag that keeps an exact Jacobian: inertia, gap-shear wall
# stress, plane shear, body force, squeeze. UPG is the only active stabilization.
# =============================================================================

CONFIG = """
options:
    output: /tmp/fem_assembly_fd
    write_freq: 1000
    silent: True

grid:
    Lx: 0.1
    Ly: 0.1
    Nx: 4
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
    hmax: 2e-5
    hmin: 1e-5
    U: 1.0
    V: 2.0

numerics:
    solver: implicit
    dt: 1e-8
    tol: 1e-6
    max_it: 100

implicit_solver:
    type: newton_alpha
    equations:
        energy: False
        cavitation: True
    physics:
        gap_shear: True
        plane_shear: True
        inertia: True
        body_force: True
        squeeze: True
    stabilization:
        upg: True

properties:
    EOS: DH
    rho_ref: 877.7007
    P0: 101325
    C1: 3.5e7
    C2: 1.23
    shear: 0.0794
    bulk: 0.0
    p_cav: 0.0
    force_x: 1e6
    force_y: -5e5
    piezo:
        name: Barus
        aB: 2e-8
    viscosity:
        freeze_gradient: False
        underrelax_gradient_value: False
"""

# =============================================================================
# Terms under test — each checked individually against the FD Jacobian.
# =============================================================================

TOL = 1e-6

TERMS = [
    # mass equation
    hans.mass.cav_flux_x, hans.mass.cav_flux_y, hans.mass.cav_flux_x_h, hans.mass.cav_flux_y_h,
    hans.mass.cav_storage, hans.mass.cav_squeeze,
    # mass equation, UPG
    hans.mass.upg_x_flux_x, hans.mass.upg_x_flux_y, hans.mass.upg_x_flux_x_h, hans.mass.upg_x_flux_y_h,
    hans.mass.upg_y_flux_x, hans.mass.upg_y_flux_y, hans.mass.upg_y_flux_x_h, hans.mass.upg_y_flux_y_h,
    hans.mass.upg_x_storage, hans.mass.upg_y_storage, hans.mass.upg_x_squeeze, hans.mass.upg_y_squeeze,
    # cavitation
    shared.compl.fischer_burmeister,
    # momentum equation
    hans.mom_x.pressure, hans.mom_y.pressure, hans.mom_x.storage, hans.mom_y.storage,
    hans.mom_x.squeeze, hans.mom_y.squeeze,
    hans.mom_x.convection_x, hans.mom_x.convection_x_h, hans.mom_x.convection_y, hans.mom_x.convection_y_h,
    hans.mom_y.convection_x, hans.mom_y.convection_x_h, hans.mom_y.convection_y, hans.mom_y.convection_y_h,
    hans.mom_x.cav_wall_stress, hans.mom_y.cav_wall_stress,
    hans.mom_x.viscous_x, hans.mom_x.viscous_y, hans.mom_y.viscous_x, hans.mom_y.viscous_y,
    hans.mom_x.body_force, hans.mom_y.body_force,
    hans.mom_x.wall_pressure, hans.mom_y.wall_pressure,
]


# =============================================================================
# Helpers
# =============================================================================

def _make_solver() -> FEMSolver:
    problem = Problem.from_string(CONFIG)
    problem.solver.equations.add(HANS_WALL_PRESSURE)
    problem.solver.models.set_custom_function('p_zz', lambda p, h: 0.9 * p - 1e-2 / h)
    problem._pre_run()
    return problem.solver


def _set_and_sync(solver: FEMSolver, q: np.ndarray) -> None:
    solver.update_q_nodal(q)
    solver.update_quad()


def _init_state(solver: FEMSolver) -> None:
    """Set up a solution state that exercises every term group at once."""
    p_cav = solver.fields.get_field('p_cav').flat[0]
    theta_eps = np.finfo(float).eps
    q = solver.get_q_nodal().copy()

    p_sl = solver._sol_slices['p']
    theta_sl = solver._sol_slices['theta']
    n_p = p_sl.stop - p_sl.start
    n_full_film = n_p // 2

    p_vals = np.empty(n_p)
    theta_vals = np.empty(n_p)

    # full-film branch: p ramps from just above p_cav (near-transition) up to
    # a converged, cavitation-free pressure; theta pinned at its floor.
    p_vals[:n_full_film] = p_cav + np.linspace(1.0, 1e4, n_full_film)
    theta_vals[:n_full_film] = theta_eps

    # cavitated branch: pinned at p_cav; theta ramps up from its floor.
    p_vals[n_full_film:] = p_cav
    theta_vals[n_full_film:] = np.linspace(1e-3, 0.5, n_p - n_full_film)

    q[p_sl] = p_vals
    q[theta_sl] = theta_vals

    jx_sl = solver._sol_slices['jx']
    q[jx_sl] *= 1.0 + 0.3 * np.linspace(-1, 1, jx_sl.stop - jx_sl.start)

    jy_sl = solver._sol_slices['jy']
    q[jy_sl] *= 1.0 + 0.3 * np.linspace(-1, 1, jy_sl.stop - jy_sl.start)

    _set_and_sync(solver, q)

    h_prev = solver.fields.qf('h_prev')
    h_prev[:] *= 0.9


_REF_SCALE = {'p': 1e5, 'jx': 1e3, 'jy': 1e3, 'theta': 1.0}


def _ref_scale_per_dof(solver: FEMSolver) -> np.ndarray:
    ref = np.empty(solver.res_size)
    for var in solver.variables:
        ref[solver._sol_slices[var]] = _REF_SCALE[var]
    return ref


def compute_fd_jacobian(solver: FEMSolver, eps: float = 1e-4) -> np.ndarray:
    """Central finite difference Jacobian of get_R_ w.r.t. nodal DOFs."""
    q0 = solver.get_q_nodal().copy()
    n = len(q0)
    J_fd = np.zeros((n, n))
    ref = _ref_scale_per_dof(solver)

    for j in range(n):
        eps_j = eps * max(ref[j], abs(q0[j]))

        q_plus = q0.copy()
        q_plus[j] += eps_j
        _set_and_sync(solver, q_plus)
        R_plus = solver.get_R_().copy()

        q_minus = q0.copy()
        q_minus[j] -= eps_j
        _set_and_sync(solver, q_minus)
        R_minus = solver.get_R_().copy()

        J_fd[:, j] = (R_plus - R_minus) / (2.0 * eps_j)

    _set_and_sync(solver, q0)
    return J_fd


def free_columns(solver: FEMSolver) -> np.ndarray:
    """Columns of the DOFs without a Dirichlet condition (a perturbed Dirichlet value is overwritten)."""
    return np.setdiff1d(np.arange(solver.res_size), solver.bcs.dirichlet_rows)


def rel_err(M_anal: np.ndarray, M_fd: np.ndarray) -> float:
    return np.linalg.norm(M_anal - M_fd) / (np.linalg.norm(M_fd) + 1e-15)


def solver_terms(solver: FEMSolver, termdef) -> list:
    """The solver's own `Term` objects of a `TermDef`."""
    names = {t.name for t in termdef.terms}
    return [t for t in solver.terms if t.name in names]


def _check_term(solver: FEMSolver, term) -> None:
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


# =============================================================================
# Fixture
# =============================================================================

@pytest.fixture(scope='module')
def solver():
    s = _make_solver()
    _init_state(s)
    return s


# =============================================================================
# Tests
# =============================================================================

@pytest.mark.parametrize('term', TERMS, ids=[t.name for t in TERMS])
def test_jacobian(solver, term):
    _check_term(solver, term)


# =============================================================================
# Dev utility (not run by pytest)
# =============================================================================

def compare_matrices(solver: FEMSolver, term, block: str,
                     eps: float = 1e-4, fmt: str = '11.2e') -> None:
    """Print analytic and FD Jacobian side-by-side for one term, one dep-var block."""
    all_terms = solver.assembly.assembly_terms
    try:
        solver.assembly.assembly_terms = solver_terms(solver, term)
        M = solver.get_M_dense()
        J = compute_fd_jacobian(solver, eps=eps)
    finally:
        solver.assembly.assembly_terms = all_terms

    col_sl = solver._sol_slices.get(block)
    if col_sl is None:
        raise ValueError(f"block={block!r} not in {list(solver._sol_slices)}")

    res_sl = solver._res_slices[term.res]
    row_indices = list(range(res_sl.start, res_sl.stop))
    col_indices = list(range(col_sl.start, col_sl.stop))

    M_blk = M[np.ix_(row_indices, col_indices)]
    J_blk = J[np.ix_(row_indices, col_indices)]
    diff = M_blk - J_blk

    rel = np.linalg.norm(diff) / (np.linalg.norm(J_blk) + 1e-15)
    print(f"\nterm={term.name}  block=d/d{block}  eps={eps:.0e}  rel_err={rel:.3e}")

    entry_w = len(f'{0:{fmt}}')
    gap = '  '
    col_w = entry_w + len(gap)
    row_label_w = max(4, len(str(max(row_indices))))
    col_hdr = ' ' * (row_label_w + 2) + ''.join(f'{c:>{col_w}d}' for c in col_indices)
    sep_line = '-' * len(col_hdr)

    def _row_str(mat, r):
        return ''.join(
            gap + (' ' * entry_w if mat[r, c] == 0.0 else f'{mat[r, c]:{fmt}}')
            for c in range(mat.shape[1])
        )

    for title, mat in [('analytic (M)', M_blk), ('FD (J)', J_blk), ('diff (M-J)', diff)]:
        print(f"\n  {title}")
        print(col_hdr)
        print(sep_line)
        for r, global_r in enumerate(row_indices):
            print(f"  {global_r:<{row_label_w}}{_row_str(mat, r)}")
