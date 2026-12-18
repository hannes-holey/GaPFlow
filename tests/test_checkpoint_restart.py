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
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

"""Checkpoints of the implicit solver.

Round trip of all stored values (random data, no time step needed), and exact continuation of a simple slider.
Also runs in parallel: mpirun -np 2 python -m pytest tests/test_checkpoint_restart.py
"""

import numpy as np
import pytest

from GaPFlow import Problem
from GaPFlow.solver_implicit.checkpoint import _local_arrays

CONFIG = """
options:
    output: /tmp/checkpoint_restart_test
    write_freq: 1000
    save_output: False

grid:
    Lx: 0.002
    Ly: 0.002
    Nx: 8
    Ny: 8
    xW: ['D', 'N', 'N']
    xE: ['D', 'N', 'N']
    yS: ['D', 'N', 'N']
    yN: ['D', 'N', 'N']
    xW_D: 850.0
    xE_D: 850.0
    yS_D: 850.0
    yN_D: 850.0

geometry:
    type: circular_contact
    Rx: 15.0e-3
    Ry: 15.0e-3
    hmin: 1.0e-6
    U: 10.
    flip: false

numerics:
    solver: implicit
    dt: 1.
    tol: 0.
    max_it: 1

properties:
    EOS: Bayada
    rho_init: 850.
    rho_l: 850.0
    rho_v: 0.019
    c_l: 1600.0
    c_v: 352.0
    shear: 0.039
    bulk: 0.
    elastic:
        enabled: true
        E: 210.0e9
        nu: 0.3
        alpha_underrelax: 0.1
        reference_point: [0, 0]
        n_images: 0

force_balance:
    force: 25
    pid_hold_tol: 0.05
    init_dry_contact:
        enabled: false
    rigid_height_variation:
        enabled: true
        method: bisection
        init_min_height:
        ambient_pressure: 0.0
        force_tol: 0.01
        h_min_step_divisor: 50.0

implicit_solver:
    linear_solver: direct
    newton_relax: 0.2
    physics:
        gap_shear: true
        plane_shear: true
        inertia: false
    max_iter: 1
    R_norm_tol: 1.0e-9
    scaling: false
"""


SLIDER = """
options:
    silent: True
    save_output: False
grid:
    Lx: 0.1
    Ly: 0.1
    Nx: 8
    Ny: 4
    xE: ['D', 'N', 'N']
    xW: ['D', 'N', 'N']
    yS: ['P', 'P', 'P']
    yN: ['P', 'P', 'P']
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
    max_it: 10
properties:
    EOS: DH
    rho_ref: 877.7007
    P0: 101325
    C1: 3.5e7
    C2: 1.23
    shear: 0.0794
    bulk: 0.0
    p_cav: 0.0
fem_solver:
    max_iter: 2
    R_norm_tol: 0.
    equations: {cavitation: True}
    physics: {inertia: True, squeeze: True}
"""


class Counter:
    """Callback with a state: number, string, list, array and nested dict."""

    def __init__(self, n=0):
        self.state = {'n': n, 'phase': 'a', 'history': [1., 2.], 'nested': {'x': np.arange(3), 'done': False}}

    def __call__(self, ctx):
        self.state['n'] += 1

    def get_state(self):
        return self.state

    def set_state(self, state):
        self.state = state


@pytest.fixture
def path(tmp_path_factory):
    from mpi4py import MPI
    return MPI.COMM_WORLD.bcast(str(tmp_path_factory.mktemp('ckpt') / 'state.npz'), root=0)


def test_round_trip(path):
    """All nodal and quad values, the force balance controller and the time data, incl. elastic deformation."""
    problem = Problem.from_string(CONFIG)
    problem._pre_run()
    d = problem.decomp
    for i, (key, a) in enumerate(_local_arrays(problem.solver.fields).items()):
        q2 = not key.startswith('quad.') and '.j' in key
        shape = np.array(d.nb_domain_grid_pts_P2) + 4 if q2 else np.array(d.nb_domain_grid_pts) + 2
        values = np.random.default_rng(i).random((a.shape[0] if key.startswith('quad.') else 1, *shape))
        loc = d.subdomain_locations_P2 if q2 else d.subdomain_locations
        a[:] = values[:, loc[0]:loc[0] + a.shape[-2], loc[1]:loc[1] + a.shape[-1]].reshape(a.shape)
    written = {key: a.copy() for key, a in _local_arrays(problem.solver.fields).items()}
    assert {'dofs.p', 'dofs.jx', 'fields.h_init', 'fields.h_rigid', 'prev.rho_prev', 'models.h',
            'quad.rho'} <= set(written)

    control = problem.load_control.controller
    control.set_state({'phase': 'bisect', 'step': 1e-8, 'last_residual_sign': -1., 'sum_alpha': 2.5,
                       'converged': True})
    problem.load_control.h_discrepancy = 0.3
    problem.solver.step, problem.solver.t = 7, 0.7
    problem.residual_buffer.extend([0.1, 0.2])
    problem.save_state(path)

    loaded = Problem.from_string(CONFIG)
    loaded.load_state(path)
    for key, a in _local_arrays(loaded.solver.fields).items():
        np.testing.assert_array_equal(a, written[key], err_msg=key)
    assert loaded.load_control.controller.get_state() == control.get_state()
    assert loaded.load_control.h_discrepancy == 0.3
    assert (loaded.step, loaded.simtime) == (7, 0.7)
    assert list(loaded.residual_buffer) == list(problem.residual_buffer)
    np.testing.assert_allclose(loaded.topo.h[1:-1, 1:-1], written['models.h'][1:-1, 1:-1])


def _slider():
    problem = Problem.from_string(SLIDER)
    solver = problem.solver
    solver.fields.add_field('k', 1.)
    solver.models.set_custom_function('eta', lambda p, k: k * 0.08 * (1. + 1e-7 * p), relaxation_factor=0.5)
    solver.models.set_custom_function('T', lambda T, p: T + 1e-5 * p, pointwise=False, update='step')
    solver.add_callback(lambda ctx: ctx.fields.set_field('h_rigid', -1e-2 * ctx.t), 'step_start')
    solver.add_callback(Counter(), 'step_end')
    return problem


def test_continuation(path):
    """Not converged steps (two iterations), relaxed model, moving gap: same result as without a restart.
    Only the linear solver starts anew (rounding)."""
    problem = _slider()
    problem._pre_run()
    for _ in range(2):
        problem.update()
    problem.solver.fields.set_field('k', 1.1)
    problem.save_state(path)

    restarted = _slider()
    restarted.load_state(path)
    for p in (problem, restarted):
        for _ in range(2):
            p.update()

    assert restarted.step == 4 and restarted.simtime == problem.simtime
    for name in ('jx', 'jy', 'p', 'theta', 'h', 'eta', 'T', 'k'):
        np.testing.assert_allclose(restarted.solver.fields.get_field(name), problem.solver.fields.get_field(name),
                                   rtol=1e-9, atol=1e-9 * (name in ('jy', 'theta')), err_msg=name)
    np.testing.assert_allclose(restarted.residual_buffer, problem.residual_buffer, rtol=1e-6)

    state = restarted.solver.callbacks.stateful['Counter'].state
    assert state['n'] == 4 and state['phase'] == 'a' and state['nested']['done'] is False
    np.testing.assert_array_equal(state['nested']['x'], np.arange(3))


def test_file_content(path):
    """Plain arrays only."""
    problem = _slider()
    problem._pre_run()
    problem.save_state(path)
    if problem.decomp.rank == 0:
        with np.load(path) as npz:
            assert npz['dofs.jx'].shape == tuple(np.array(problem.decomp.nb_domain_grid_pts_P2) + 4)
            assert all(npz[key].dtype != object for key in npz.files)


def test_differences_are_warnings(path):
    problem = _slider()
    problem._pre_run()
    problem.save_state(path)

    other = Problem.from_string(SLIDER)
    other.solver.fields.add_field('c', 2.)
    other.solver.models.set_custom_function('rho', lambda p: 877.7007)
    if other.decomp.rank == 0:
        with pytest.warns(UserWarning) as record:
            other.load_state(path)
        text = ' '.join(str(w.message) for w in record)
        for part in ("'fields.k'", "'models.T'", "'callbacks.Counter'", "'fields.c'", "'rho'] have changed"):
            assert part in text
    else:
        other.load_state(path)
    assert np.all(other.solver.fields.get_field('c') == 2.)


def test_callback_state_type(path):
    problem = Problem.from_string(SLIDER)
    counter = Counter()
    counter.state = {'x': None}
    problem.solver.add_callback(counter, 'step_end')
    problem._pre_run()
    if problem.decomp.size == 1:
        with pytest.raises(TypeError, match='callbacks.Counter.x'):
            problem.save_state(path)
