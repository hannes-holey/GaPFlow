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
"""Model functions of the implicit solver, on a generalized Reynolds problem (keys `epsilon`, `rho_eff`)
and on a HANS problem (viscosity, wall stress, stabilization)."""
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
import pytest
from jax import grad

from GaPFlow.implicit_setup import GPUpdate
from GaPFlow.models.pressure import eos_rho
from GaPFlow.problem import Problem
from GaPFlow.solver_implicit.physics.model_lib import (fix_args, invert, make_delta_tau_xz, make_rho, make_rho_invert,
                                                       make_tau_xz_bot)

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
    qfm = problem.solver.fields
    x = problem.decomp.xx / 0.1
    qfm.set_field('p', (1e5 * (1 + np.sin(3 * x) + problem.decomp.yy))[1:-1, 1:-1])
    problem.solver.update_quad()
    return problem.solver


def _epsilon(p, h):
    return h ** 3 * jnp.exp(1e-6 * p)


@pytest.mark.parametrize('differentiation_type', ['AD', 'FD'])
def test_values_and_derivatives(differentiation_type):
    qfm = _solver(epsilon=(_epsilon, {'differentiation_type': differentiation_type})).fields
    p, h = qfm.get('p', 'quad'), qfm.get('h', 'quad')
    ref = h ** 3 * np.exp(1e-6 * p)
    np.testing.assert_allclose(qfm.get('epsilon', 'quad'), ref, rtol=1e-12)
    np.testing.assert_allclose(qfm.get('depsilon_dp', 'quad'), 1e-6 * ref, rtol=1e-6)
    np.testing.assert_allclose(qfm.get('depsilon_dh', 'quad'), 3 * ref / h, rtol=1e-6)


def test_missing_derivatives_are_zero():
    qfm = _solver(epsilon=(_epsilon, {'differentiate': False}), rho_eff=lambda p: 800. + 1e-6 * p).fields
    assert np.all(qfm.get('depsilon_dp', 'quad') == 0.) and np.all(qfm.get('depsilon_dh', 'quad') == 0.)
    assert np.all(qfm.get('drho_eff_dh', 'quad') == 0.)
    np.testing.assert_allclose(qfm.get('drho_eff_dp', 'quad'), 1e-6)


def test_constant_model():
    qfm = _solver(rho_eff=lambda p: 800.).fields
    assert np.all(qfm.get('rho_eff', 'quad') == 800.) and np.all(qfm.get('drho_eff_dp', 'quad') == 0.)


def test_arguments():
    """Scalar fields, gradients and previous values as arguments."""
    solver = _solver(epsilon=lambda h, U_bot, d_dx_p, p_prev: h * U_bot + 1e-12 * d_dx_p + p_prev)
    qfm = solver.fields
    p_prev = qfm.get('p', 'quad').copy()
    solver.update_prev_quad()
    qfm.set_field('p', 2. * qfm.get_field('p'))
    solver.update_quad()
    ref = qfm.get('h', 'quad') * 1.0 + 1e-12 * qfm.get('d_dx_p', 'quad') + p_prev
    np.testing.assert_allclose(qfm.get('epsilon', 'quad'), ref, rtol=1e-12)


def test_added_field():
    """User field as model argument, added before the run and changed later without recompilation."""
    def solver_with(k_ads):
        problem = Problem.from_string(CONFIG.format(properties=''))
        problem.solver.fields.add_field('k_ads', k_ads(problem.decomp)[1:-1, 1:-1])
        problem.solver.models.set_custom_function('epsilon', lambda h, k_ads: k_ads * h)
        problem._pre_run()
        return problem.solver

    solver = solver_with(lambda decomp: 2. + decomp.xx)
    qfm = solver.fields
    np.testing.assert_allclose(qfm.get_field('k_ads'), (2. + qfm.decomp.xx)[1:-1, 1:-1])
    np.testing.assert_allclose(qfm.get('epsilon', 'quad'), qfm.get('k_ads', 'quad') * qfm.get('h', 'quad'))
    qfm.set_field('k_ads', 3.)
    solver.update_quad()
    np.testing.assert_allclose(qfm.get('epsilon', 'quad'), 3. * qfm.get('h', 'quad'))
    with pytest.raises(ValueError, match='already exists'):
        qfm.add_field('k_ads', 1.)


def test_time_step_field():
    """`dt` follows the input at the start of every step."""
    problem = Problem.from_string(CONFIG.format(properties=''))
    problem._pre_run()
    problem.set_input('numerics.dt', 2e-5)
    problem.update()
    np.testing.assert_allclose(problem.solver.fields.get('dt', 'quad'), 2e-5)
    assert problem.simtime == problem.solver.t == 2e-5


def test_history_without_density_in_the_terms():
    """Generalized Reynolds: the terms use `rho_eff` only, `rho` is evaluated on request."""
    problem = Problem.from_string(CONFIG.format(properties=''))
    problem._pre_run()
    assert 'rho' not in problem.solver.fields.quad_fields
    h = problem.solver.fields.get('h', 'quad')
    assert problem.physical_record()['mass'] == pytest.approx(877.7007 * problem.solver.integrate(h), rel=1e-3)


def test_previous_values():
    """At nodes and quad points: initial density before the first step, then the last converged one."""
    problem = Problem.from_string(CONFIG.format(properties=''))
    problem._pre_run()
    qfm = problem.solver.fields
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
    rho_model = make_rho_invert(p_of_rho)
    problem.fem_solver.models.set_custom_function('rho', rho_model)
    problem.fem_solver.models.set_custom_function('rho_eff', rho_model)
    problem._pre_run()
    qfm = problem.solver.fields
    qfm.set_field('p', (1e5 * (1.2 + 0.1 * np.sin(30 * problem.decomp.xx)))[1:-1, 1:-1])
    problem.solver.update_quad()

    p, h, rho = (qfm.get(name, 'quad') for name in ('p', 'h', 'rho'))
    np.testing.assert_allclose(p_of_rho(rho, h), p, rtol=1e-12)
    np.testing.assert_allclose(qfm.get('drho_eff_dp', 'quad'), rho / (3 * p), rtol=1e-12)
    np.testing.assert_allclose(qfm.get('drho_eff_dh', 'quad'), -rho / 3 * 1e3 / (1. + 1e3 * h), rtol=1e-12)


def test_node_values():
    """Models are evaluated at the nodes on demand."""
    qfm = _solver(epsilon=_epsilon).fields
    p, h = qfm.get_field('p'), qfm.get_field('h')
    np.testing.assert_allclose(qfm.get_field('epsilon'), h ** 3 * np.exp(1e-6 * p), rtol=1e-12)
    np.testing.assert_allclose(qfm.get_field('depsilon_dp'), 1e-6 * h ** 3 * np.exp(1e-6 * p), rtol=1e-12)


@pytest.mark.parametrize('relax_gradient', [False, True])
def test_relaxation(relax_gradient):
    a = 0.25
    solver = _solver(epsilon=(_epsilon, {'relaxation_factor': a, 'apply_relaxation_to_gradient': relax_gradient}))
    qfm = solver.fields
    qfm.set_field('p', 3e5)
    for loc in ('quad', 'node'):
        old = qfm.get('epsilon', loc).copy()
        solver.update_quad()
        target = qfm.get('h', loc) ** 3 * np.exp(1e-6 * qfm.get('p', loc))
        np.testing.assert_allclose(qfm.get('epsilon', loc), (1 - a) * old + a * target, rtol=1e-12)
        np.testing.assert_allclose(qfm.get('depsilon_dp', loc), 1e-6 * target * (a if relax_gradient else 1),
                                   rtol=1e-12)


def test_callback_is_not_added_twice():
    solver = Problem.from_string(CONFIG.format(properties='')).fem_solver
    problem = object()
    for _ in range(2):
        solver.add_callback(GPUpdate(problem), 'step_start')
    assert solver.callbacks.names('step_start') == ['GPUpdate']

    @dataclass
    class Recorder:
        values: list

        def __call__(self, ctx):
            self.values.append(ctx.t)

    for _ in range(2):
        solver.add_callback(Recorder([]), 'step_end', name='recorder')
    assert len(solver.callbacks.names('step_end')) == 2


def test_recompile():
    factor = {'value': 1.}
    solver = _solver(rho_eff=lambda p: factor['value'] * (800. + 1e-6 * p))
    qfm = solver.fields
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
    ({'epsilon': (lambda drho_eff_dp: drho_eff_dp, {'differentiate': False}),
      'rho_eff': (lambda epsilon: epsilon, {'differentiate': False})}, 'depend on other models'),
    ({'h_init': lambda p: p}, 'already used by a field'),
    ({'h_init': (lambda p: p, {'pointwise': False})}, 'already used by a field'),
])
def test_link_errors(models, message):
    with pytest.raises(ValueError, match=message):
        _solver(**models)


def test_model_outputs_as_arguments():
    """Possible without derivatives, evaluated after the other models in any order of the calls."""
    solver = _solver(epsilon=(lambda rho_eff, drho_eff_dp: rho_eff * drho_eff_dp, {'differentiate': False}),
                     rho_eff=lambda p: 800. + 1e-12 * p ** 2)
    qfm = solver.fields
    qfm.set_field('p', 3e5)
    solver.update_quad()
    for loc in ('quad', 'node'):
        p = qfm.get('p', loc)
        np.testing.assert_allclose(qfm.get('epsilon', loc), (800. + 1e-12 * p ** 2) * 2e-12 * p, rtol=1e-12)


def test_standard_epsilon_derivatives():
    """Piezoviscosity and shear thinning: derivatives at fixed pressure gradient."""
    solver = _solver(properties=THINNING)
    model = solver.models.models['epsilon']
    args = [solver.fields.get(arg, 'quad') for arg in model.args]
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


# -----------------------------------------------------------------------------
# HANS
# -----------------------------------------------------------------------------

def _hans_problem(cavitation=True, properties='', stabilization='{}', U=1.0, setup=lambda problem: None):
    config = CONFIG[:CONFIG.index('fem_solver:')].format(properties=properties).replace('U: 1.0', f'U: {U}')
    problem = Problem.from_string(config + f"""
fem_solver:
    equations: {{cavitation: {cavitation}}}
    stabilization: {stabilization}
""")
    setup(problem)
    problem._pre_run()
    solver = problem.solver
    X, Y = problem.decomp.xx / 0.1, problem.decomp.yy / 0.1
    qfm = solver.fields
    qfm.set_field('p', (1e5 * (2 + np.sin(3 * X) + np.cos(2 * Y)))[1:-1, 1:-1])
    if cavitation:
        qfm.set_field('theta', (0.1 + 0.2 * X)[1:-1, 1:-1])
    solver.update_quad()
    return problem


def _hans(*args, **kwargs):
    return _hans_problem(*args, **kwargs).solver


def _couette_poiseuille_bot(rho, theta, j, h, U_bot, U_top):
    """Analytic wall stress with constant viscosity."""
    eta, rho = 0.0794 * (1 - theta), rho * (1 - theta)
    return 2 * eta * (3 * j / rho - 2 * U_bot - U_top) / h


def _couette_poiseuille_delta(rho, theta, j, h, U_bot, U_top):
    """Top - bottom."""
    eta, rho = 0.0794 * (1 - theta), rho * (1 - theta)
    return -6 * eta * (2 * j / rho - U_bot - U_top) / h


def _set_couette_poiseuille(problem):
    cavitation = 'theta' in problem.fem_solver.variables
    rho = make_rho(problem.prop)
    bot, delta = _couette_poiseuille_bot, _couette_poiseuille_delta
    functions = {
        'tau_xz_bot': lambda p, theta, jx, h, U_bot, U_top: bot(rho(p), theta, jx, h, U_bot, U_top),
        'tau_yz_bot': lambda p, theta, jy, h, V_bot, V_top: bot(rho(p), theta, jy, h, V_bot, V_top),
        'delta_tau_xz': lambda p, theta, jx, h, U_bot, U_top: delta(rho(p), theta, jx, h, U_bot, U_top),
        'delta_tau_yz': lambda p, theta, jy, h, V_bot, V_top: delta(rho(p), theta, jy, h, V_bot, V_top),
    }
    for key, fn in functions.items():
        problem.fem_solver.models.set_custom_function(key, fn if cavitation else fix_args(fn, theta=0.))


@pytest.mark.parametrize('cavitation', [True, False])
def test_user_wall_stress(cavitation):
    ref = _hans_problem(cavitation)
    user = _hans_problem(cavitation, setup=_set_couette_poiseuille)
    keys = [f'{prefix}delta_tau_{d}z{suffix}' for d in 'xy'
            for prefix, suffix in [('', ''), ('d', '_dp'), ('d', f'_dj{d}'), ('d', '_dh')]]
    if cavitation:
        keys += ['ddelta_tau_xz_dtheta', 'ddelta_tau_yz_dtheta']
    for key in keys:
        np.testing.assert_allclose(user.solver.fields.get(key, 'quad'), ref.solver.fields.get(key, 'quad'),
                                   rtol=1e-9, atol=1e-12, err_msg=key)
    a, b = ref.physical_record(), user.physical_record()
    for key in ('friction_x_bot', 'friction_x_top', 'friction_y_bot', 'friction_y_top'):
        assert a[key] == pytest.approx(b[key], rel=1e-9)


@pytest.mark.parametrize('cavitation', [True, False])
def test_wall_stress_with_own_density_and_viscosity(cavitation):
    """Functions with an additional field as argument."""
    def setup(problem):
        problem.fem_solver.fields.add_field('T', 2.)
        rho_dh = make_rho(problem.prop)
        rho = lambda p, T: T / 2. * rho_dh(p)
        eta = lambda T: 0.0794 * T / 2.
        for key, make in (('delta_tau_xz', make_delta_tau_xz), ('tau_xz_bot', make_tau_xz_bot)):
            fn = make(problem.prop, rho, eta=eta)
            problem.fem_solver.models.set_custom_function(key, fn if cavitation else fix_args(fn, theta=0.))

    ref, user = _hans(cavitation), _hans(cavitation, setup=setup)
    assert 'T' in user.models.models['delta_tau_xz'].args
    for key in ('delta_tau_xz', 'ddelta_tau_xz_dp', 'ddelta_tau_xz_dh', 'ddelta_tau_xz_djx', 'tau_xz_bot'):
        np.testing.assert_allclose(user.fields.get(key, 'quad'), ref.fields.get(key, 'quad'), rtol=1e-12, err_msg=key)


@pytest.mark.parametrize('cavitation', [True, False])
def test_wall_stress_top(cavitation):
    fields = _hans(cavitation, U=1e-3, properties=THINNING).fields
    for d in ('xz', 'yz'):
        for loc in ('quad', 'node'):
            bot, top, delta = (fields.get(key, loc) for key in (f'tau_{d}_bot', f'tau_{d}_top', f'delta_tau_{d}'))
            np.testing.assert_allclose(top - bot, delta, rtol=1e-9, atol=1e-12 * np.max(np.abs(bot)))


def test_wall_stress_sees_pressure_gradient():
    """Shear thinning: the shear rate includes the pressure gradient."""
    thin, newton = _hans(properties=THINNING.replace('1.e2', '1.e-1'), U=1e-6), _hans(U=1e-6)
    eta = thin.models.evaluate('eta', 'quad')['eta']
    qfm = thin.fields
    grad_p = np.hypot(qfm.get('d_dx_p', 'quad'), qfm.get('d_dy_p', 'quad'))
    mu0 = 0.0794 * np.exp(1e-6 * qfm.get('p', 'quad'))
    tau = np.maximum(qfm.get('h', 'quad') * grad_p / 2, mu0 * 1e-6 / qfm.get('h', 'quad'))
    np.testing.assert_allclose(eta, mu0 * 0.1 / tau * np.arcsinh(tau / 0.1), rtol=1e-9)
    np.testing.assert_allclose(qfm.get('delta_tau_xz', 'quad'),
                               newton.fields.get('delta_tau_xz', 'quad') * eta / 0.0794, rtol=1e-9)


def test_models_on_request():
    """Models that no term needs: not stored, unknown arguments are no error, readout at the nodes works."""
    solver = _hans(setup=lambda problem: problem.solver.models.set_custom_function('unused', lambda p, k_ads: p))
    assert 'unused' not in solver.fields.quad_fields and 'eta' not in solver.fields.quad_fields
    np.testing.assert_allclose(solver.fields.get_field('eta'), 0.0794)


def test_friction_with_simpler_wall_stress_model():
    """`tau_xz_bot` needs arguments that the active models do not need."""
    def setup(problem):
        for d in 'xy':
            problem.solver.models.set_custom_function(f'delta_tau_{d}z', lambda p: 0. * p)
    record = _hans_problem(setup=setup).physical_record()
    assert record['friction_x_bot'] == record['friction_x_top'] != 0.


def test_stabilization_coefficients():
    stabilization = '{oss: True, oss_alpha: 0.5, fc: True, fc_beta: 2.0, upg: True, upg_factor: 0.7}'
    problem = _hans_problem(stabilization=stabilization)
    qfm = problem.solver.fields
    dx, dy = 0.1 / 5, 0.1 / 4
    rho_l = float(eos_rho(0., problem.prop))
    np.testing.assert_allclose(qfm.get('a_vec_x', 'quad'), rho_l * 0.5)
    np.testing.assert_allclose(qfm.get('tau_a_x', 'quad'), 0.5 * dx / 2)
    assert np.all(qfm.get('tau_a_y', 'quad') == 0.)
    np.testing.assert_allclose(qfm.get('f_x', 'quad'), 0.35 * dx * np.sign(qfm.get('jx', 'quad')))
    np.testing.assert_allclose(qfm.get('f_y', 'quad'), 0.35 * dy * np.sign(qfm.get('jy', 'quad')))

    q = {key: qfm.get(key, 'quad') for key in ('jx', 'jy', 'theta', 'h', 'd_dx_jx', 'd_dy_jy', 'd_dx_theta',
                                               'd_dy_theta', 'd_dx_h', 'd_dy_h', 'rho', 'rho_prev', 'theta_prev')}
    res = ((1 - q['theta']) * (q['d_dx_jx'] + q['d_dy_jy']) - q['jx'] * q['d_dx_theta'] - q['jy'] * q['d_dy_theta']
           + (1 - q['theta']) / q['h'] * (q['d_dx_h'] * q['jx'] + q['d_dy_h'] * q['jy'])
           + (q['rho'] * (1 - q['theta']) - q['rho_prev'] * (1 - q['theta_prev'])) / 1e-5)
    np.testing.assert_allclose(qfm.get('fc_tau', 'quad'), dx ** 2 * np.abs(res) * 1e5, rtol=1e-9)
