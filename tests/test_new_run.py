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
"""Own time loop (`is_running`, `make_timestep`) and continuing as a new run (`prepare_new_run`)."""
import os

import numpy as np
import polars as pl
import pytest

from GaPFlow import Problem

CONFIG = """
options: {{output: {output}, write_freq: 4, use_tstamp: False, print_config: False, save_output: True}}
grid:
    Lx: 0.1
    Ly: 0.1
    Nx: 12
    Ny: 1
    xE: ['D', 'N', 'N']
    xW: ['D', 'N', 'N']
    yS: ['P', 'P', 'P']
    yN: ['P', 'P', 'P']
    xE_D: 877.7007
    xW_D: 877.7007
geometry: {{type: inclined, hmax: 6.6e-5, hmin: 1.e-5, U: 0.1, V: 0.}}
numerics: {{solver: {solver}, adaptive: 0, tol: 1e-6, dt: {dt}, max_it: 10}}
properties: {{shear: 0.0794, bulk: 0., EOS: DH, P0: 101325., rho_ref: 877.7007, C1: 3.5e10, C2: 1.23}}
"""
SOLVERS = pytest.mark.parametrize('solver, dt', [('explicit', 1e-9), ('implicit', 1e-3)])


def _problem(output, solver, dt):
    return Problem.from_string(CONFIG.format(output=output, solver=solver, dt=dt))


def _history(output):
    df = pl.read_csv(os.path.join(output, 'history.csv'))
    return df.drop([name for name in ('time_inner',) if name in df.columns])


@SOLVERS
def test_own_loop_matches_run(tmp_path, solver, dt):
    ref = _problem(tmp_path / 'ref', solver, dt)
    ref.run()

    problem = _problem(tmp_path / 'loop', solver, dt)
    while problem.is_running():
        problem.make_timestep()

    assert problem.step == ref.step
    np.testing.assert_array_equal(problem.q, ref.q)
    assert _history(tmp_path / 'loop').equals(_history(tmp_path / 'ref'))


@SOLVERS
def test_new_run_continues_from_current_state(tmp_path, solver, dt):
    ref, problem = _problem(tmp_path / 'ref', solver, dt), _problem(tmp_path / 'first', solver, dt)
    ref.run()
    problem.run()
    first, q = _history(tmp_path / 'first'), problem.q.copy()

    problem.set_input('numerics.max_it', 6)
    problem.set_input('numerics.tol', -1.)
    problem.prepare_new_run(output=tmp_path / 'second')
    np.testing.assert_array_equal(problem.q, q)
    states = []
    problem.add_callback(lambda: states.append((problem.step, problem.simtime)))
    while problem.is_running():
        problem.make_timestep()

    for _ in range(6):
        ref.update()
    np.testing.assert_allclose(problem.q, ref.q, rtol=1e-12)
    np.testing.assert_allclose(states, [(i, i * dt) for i in range(7)])
    second = _history(tmp_path / 'second')
    assert second['step'].to_list() == [0, 4, 6]
    assert _history(tmp_path / 'first').equals(first)


def test_new_run_errors(tmp_path):
    problem = _problem(tmp_path / 'first', 'implicit', 1e-3)
    with pytest.raises(RuntimeError, match='previous run'):
        problem.prepare_new_run(output=tmp_path / 'second')
    problem.run()
    with pytest.raises(ValueError, match='output directory'):
        problem.prepare_new_run()
