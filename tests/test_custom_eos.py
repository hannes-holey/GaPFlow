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

"""Custom equation of state for the FEM solver."""

import numpy as np

from GaPFlow import Problem
from GaPFlow.solver_implicit.physics.model_lib import (compose, make_rho_invert, make_wall_stress_xz,
                                                       make_wall_stress_yz)

CONFIG = """
options:
    output: /tmp/custom_eos_test
    write_freq: 1000
    save_output: False
    print_progress: False
    print_config: False

grid:
    Lx: 0.02
    Ly: 0.01
    Nx: 16
    Ny: 8
    xW: ['D', 'N', 'N']
    xE: ['D', 'N', 'N']
    yS: ['N', 'N', 'N']
    yN: ['N', 'N', 'N']
    xW_D: 1.0
    xE_D: 1.0

geometry:
    type: inclined
    hmin: 1.0e-5
    hmax: 2.0e-5
    U: 1.0
    V: 0.0

numerics:
    solver: implicit
    dt: 1.0e-4
    tol: 0.
    max_it: 4

properties:
    EOS: PL
    rho_ref: 1.0
    P0: 1.0e5
    alpha: 0.5
    shear: 0.1
    bulk: 0.

implicit_solver:
    max_iter: 10
    physics:
        squeeze: True
"""

P0 = 1.0e5
EXPONENT = 1.0 / (1.0 - 0.5 * 0.5)


def _problem(p_of_rho=None):
    """The EoS is replaced in all models that contain the density."""
    problem = Problem.from_string(CONFIG)
    if p_of_rho is not None:
        rho = make_rho_invert(p_of_rho)
        models = problem.fem_solver.models
        models.set_custom_function('rho', rho)
        for d, make in (('xz', make_wall_stress_xz), ('yz', make_wall_stress_yz)):
            walls = make(problem.prop, rho)
            models.set_custom_function(f'delta_tau_{d}', compose(walls, lambda w: w[1] - w[0], theta=0.))
            models.set_custom_function(f'tau_{d}_bot', compose(walls, lambda w: w[0], theta=0.))
    problem.run()
    return problem


def test_custom_eos_matches_builtin_power_law():
    ref = _problem()
    user = _problem(lambda rho, h: P0 * rho**EXPONENT)
    np.testing.assert_allclose(user.q, ref.q, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(user.wall_stress_xz.upper[4], ref.wall_stress_xz.upper[4], rtol=1e-8)


def test_custom_eos_with_gap_height():
    def p_of_rho(rho, h):
        return P0 * (1.0 + 0.1 * h / 1.0e-5) * rho**EXPONENT

    problem = _problem(p_of_rho)
    get = problem.fem_solver.fields.get_field
    p, rho, h = (get(name, padded=True) for name in ('p', 'rho', 'h'))
    np.testing.assert_allclose(p, p_of_rho(rho, h), rtol=1e-8)
    np.testing.assert_array_equal(problem.pressure.pressure, p)
    assert not np.allclose(h, h.flat[0])
