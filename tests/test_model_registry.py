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
"""Model functions of the implicit solver, on a generalized Reynolds problem (keys `epsilon`, `rho_eff`)."""
import jax.numpy as jnp
import numpy as np
import pytest
from jax import grad

from GaPFlow.problem import Problem
from GaPFlow.solver_implicit.physics.model_lib import invert

CONFIG = """
options:
    silent: True
    save_output: False
grid:
    Lx: 0.1
    Ly: 0.1
    Nx: 6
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
    {properties}
fem_solver:
    equations:
        reynolds: True
        cavitation: True
        generalized_reynolds: True
"""
THINNING = """piezo:
        name: Barus
        aB: 1.e-6
    thinning:
        name: Eyring
        tauE: 1.e2"""


def _solver(properties='', **models):
    """Linked solver with a non-uniform pressure. models: key = function or (function, options)."""
    problem = Problem.from_string(CONFIG.format(properties=properties))
    for key, model in models.items():
        fn, options = model if isinstance(model, tuple) else (model, {})
        problem.solver.models.set_custom_function(key, fn, **options)
    problem._pre_run()
    qfm = problem.solver.quad_mgr
    x = problem.decomp.xx / 0.1
    qfm.set_field('p', 1e5 * (1 + np.sin(3 * x) + problem.decomp.yy), padded=True)
    problem.solver.update_quad()
    return problem.solver


def _epsilon(p, h):
    return h ** 3 * jnp.exp(1e-6 * p)


@pytest.mark.parametrize('differentiation_type', ['AD', 'FD'])
def test_values_and_derivatives(differentiation_type):
    qfm = _solver(epsilon=(_epsilon, {'differentiation_type': differentiation_type})).quad_mgr
    p, h = qfm.get('p', 'quad'), qfm.get('h', 'quad')
    ref = h ** 3 * np.exp(1e-6 * p)
    np.testing.assert_allclose(qfm.get('epsilon', 'quad'), ref, rtol=1e-12)
    np.testing.assert_allclose(qfm.get('depsilon_dp', 'quad'), 1e-6 * ref, rtol=1e-6)
    np.testing.assert_allclose(qfm.get('depsilon_dh', 'quad'), 3 * ref / h, rtol=1e-6)


def test_missing_derivatives_are_zero():
    qfm = _solver(epsilon=(_epsilon, {'differentiate': False}), rho_eff=lambda p: 800. + 1e-6 * p).quad_mgr
    assert np.all(qfm.get('depsilon_dp', 'quad') == 0.) and np.all(qfm.get('depsilon_dh', 'quad') == 0.)
    assert np.all(qfm.get('drho_eff_dh', 'quad') == 0.)
    np.testing.assert_allclose(qfm.get('drho_eff_dp', 'quad'), 1e-6)


def test_constant_model():
    qfm = _solver(rho_eff=lambda p: 800.).quad_mgr
    assert np.all(qfm.get('rho_eff', 'quad') == 800.) and np.all(qfm.get('drho_eff_dp', 'quad') == 0.)


def test_arguments():
    """Scalar fields, gradients and previous values as arguments."""
    solver = _solver(epsilon=lambda h, U_bot, d_dx_p, p_prev: h * U_bot + 1e-12 * d_dx_p + p_prev)
    qfm = solver.quad_mgr
    p_prev = qfm.get('p', 'quad').copy()
    solver.update_prev_quad()
    qfm.set_field('p', 2. * qfm.get_field('p'))
    solver.update_quad()
    ref = qfm.get('h', 'quad') * 1.0 + 1e-12 * qfm.get('d_dx_p', 'quad') + p_prev
    np.testing.assert_allclose(qfm.get('epsilon', 'quad'), ref, rtol=1e-12)


def test_previous_values():
    """At nodes and quad points: initial density before the first step, then the last converged one."""
    problem = Problem.from_string(CONFIG.format(properties=''))
    problem._pre_run()
    qfm = problem.solver.quad_mgr
    np.testing.assert_allclose(qfm.get_field('rho_eff_prev'), 877.7007)

    for _ in range(2):
        rho = qfm.get_field('rho_eff')
        rho_quad = qfm.get('rho_eff', 'quad').copy()
        problem.update()
        np.testing.assert_allclose(qfm.get_field('rho_eff_prev'), rho, rtol=1e-9)
        np.testing.assert_allclose(qfm.get('rho_eff_prev', 'quad'), rho_quad, rtol=1e-9)
        np.testing.assert_array_equal(qfm.get_field('rho'), problem.q[0][1:-1, 1:-1])


def test_rho_from_user_eos():
    """rho and drho_dp by inversion of p(rho, h), started from rho_prev."""
    def p_of_rho(rho, h):
        return 1e5 * (1. + 0.1 * h / 1e-4) * (rho / 877.7007) ** 3

    problem = Problem.from_string(CONFIG.format(properties=''))
    problem.set_custom_eos(p_of_rho)
    problem._pre_run()
    qfm = problem.solver.quad_mgr
    qfm.set_field('p', 1e5 * (1.2 + 0.1 * np.sin(30 * problem.decomp.xx)), padded=True)
    problem.solver.update_quad()

    p, h, rho = (qfm.get(name, 'quad') for name in ('p', 'h', 'rho'))
    np.testing.assert_allclose(p_of_rho(rho, h), p, rtol=1e-12)
    np.testing.assert_allclose(qfm.get('drho_eff_dp', 'quad'), rho / (3 * p), rtol=1e-12)
    np.testing.assert_allclose(qfm.get('drho_eff_dh', 'quad'), -rho / 3 * 1e3 / (1. + 1e3 * h), rtol=1e-12)


def test_node_values():
    """Models are evaluated at the nodes on demand."""
    qfm = _solver(epsilon=_epsilon).quad_mgr
    p, h = qfm.get_field('p'), qfm.get_field('h')
    np.testing.assert_allclose(qfm.get_field('epsilon'), h ** 3 * np.exp(1e-6 * p), rtol=1e-12)
    np.testing.assert_allclose(qfm.get_field('depsilon_dp'), 1e-6 * h ** 3 * np.exp(1e-6 * p), rtol=1e-12)


@pytest.mark.parametrize('relax_gradient', [False, True])
def test_relaxation(relax_gradient):
    a = 0.25
    solver = _solver(epsilon=(_epsilon, {'relaxation_factor': a, 'apply_relaxation_to_gradient': relax_gradient}))
    qfm = solver.quad_mgr
    qfm.set_field('p', 3e5)
    for loc in ('quad', 'node'):
        old = qfm.get('epsilon', loc).copy()
        solver.update_quad()
        target = qfm.get('h', loc) ** 3 * np.exp(1e-6 * qfm.get('p', loc))
        np.testing.assert_allclose(qfm.get('epsilon', loc), (1 - a) * old + a * target, rtol=1e-12)
        np.testing.assert_allclose(qfm.get('depsilon_dp', loc), 1e-6 * target * (a if relax_gradient else 1),
                                   rtol=1e-12)


def test_recompile():
    factor = {'value': 1.}
    solver = _solver(rho_eff=lambda p: factor['value'] * (800. + 1e-6 * p))
    qfm = solver.quad_mgr
    ref = qfm.get('rho_eff', 'quad').copy()
    factor['value'] = 2.
    solver.update_quad()
    np.testing.assert_array_equal(qfm.get('rho_eff', 'quad'), ref)
    solver.models.recompile_custom_function('rho_eff')
    solver.update_quad()
    np.testing.assert_allclose(qfm.get('rho_eff', 'quad'), 2 * ref, rtol=1e-12)


@pytest.mark.parametrize('models, message', [
    ({'epsilon': lambda p, k_ads: p}, 'unknown arguments'),
    ({'epsilon': lambda p, rho_eff: p}, 'are models'),
    ({'h': lambda p: p}, 'already used by a field'),
])
def test_link_errors(models, message):
    with pytest.raises(ValueError, match=message):
        _solver(**models)


def test_standard_epsilon_derivatives():
    """Piezoviscosity and shear thinning: derivatives at fixed pressure gradient."""
    solver = _solver(properties=THINNING)
    model = solver.models.models['epsilon']
    args = [solver.quad_mgr.get(arg, 'quad') for arg in model.args]
    out = model.evaluate(args)
    for var in ('p', 'h'):
        i = model.args.index(var)
        step = 1e-5 * np.max(np.abs(args[i]))
        upper, lower = list(args), list(args)
        upper[i], lower[i] = args[i] + step, args[i] - step
        fd = (model.evaluate(upper)['epsilon'] - model.evaluate(lower)['epsilon']) / (2 * step)
        np.testing.assert_allclose(out[f'depsilon_d{var}'], fd, rtol=1e-6)


def test_invert():
    f = lambda x: x ** 3 + x
    assert invert(f, 10., 1.5) == pytest.approx(2.)
    assert grad(lambda y: invert(f, y, 1.5))(10.) == pytest.approx(1 / 13.)
    # parameter captured by the function: a x = y, dx/da = -x / a
    assert grad(lambda a: invert(lambda x: a * x, 6., 1.))(2.) == pytest.approx(-1.5)
