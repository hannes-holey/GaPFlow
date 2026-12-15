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
"""Translates the YAML input of a `Problem` into the standard fields and models of the implicit solver."""
from typing import Optional, TYPE_CHECKING

from .solver_implicit.physics import model_lib as lib
from .solver_implicit.physics.callback_lib import ForceBalance

if TYPE_CHECKING:
    from .problem import Problem
    from .solver_implicit.quad_fields import QuadFieldManager
    from .solver_implicit.solver_implicit import ImplicitSolver


def add_gap_fields(problem: "Problem", fields: "QuadFieldManager") -> None:
    """Parts of the gap height: `h_init` (initial profile) and `h_rigid` (rigid displacement)."""
    topo = problem.topo
    fields.add_field('h_init', topo.h - topo.deformation - topo.h0, padded=True)
    fields.add_field('h_rigid', topo.h0)


def add_force_balance(problem: "Problem", solver: "ImplicitSolver") -> Optional[ForceBalance]:
    """Load control by the rigid displacement `h_rigid`, if enabled in the input."""
    config = problem.force_balance
    if config is None or not config['rigid_height_variation']['enabled']:
        return None
    rhv, grid, elastic = config['rigid_height_variation'], problem.grid, problem.prop['elastic']
    if rhv['method'] != 'bisection':
        raise IOError(f"Unknown rigid_height_variation method: '{rhv['method']}'")
    force = config['force'] if 'force' in config else config['pressure'] * grid['Lx'] * grid['Ly']
    callback = ForceBalance(problem.decomp, force, ambient_pressure=rhv['ambient_pressure'],
                            force_tol=rhv['force_tol'], h_min_step_divisor=rhv['h_min_step_divisor'],
                            hold_tol=config['pid_hold_tol'],
                            relaxation_factor=elastic['alpha_underrelax'] if elastic['enabled'] else 1.)
    solver.add_callback(callback, ForceBalance.STAGES)
    return callback


def add_standard_fields(problem: "Problem", fields: "QuadFieldManager") -> None:
    """Add all constants that terms and models may need, unless the user added them."""
    geo, prop = problem.geo, problem.prop
    standard = {
        'U_bot': geo['U_bot'], 'U_top': geo['U_top'],
        'V_bot': geo['V_bot'], 'V_top': geo['V_top'],
        'Ls': prop['slip_length'],
        'force_x': prop['force_x'], 'force_y': prop['force_y'],
        'dt': problem.numerics['dt'],
        'ad_alpha': problem.fem_solver['stabilization']['ad_alpha'],
    }
    if problem.fem_solver['equations']['cavitation']:
        standard |= {'p_cav': prop['p_cav'], 'fb_p_ref': 1e5}
    for name, value in standard.items():
        if not fields.is_field(name):
            fields.add_field(name, value, padded=True)


def set_standard_models(problem: "Problem", solver: "ImplicitSolver") -> None:
    """Set the models that follow from the input, for all keys without a user function."""
    models = solver.models
    if 'h' not in models.models:
        _set_gap_height(problem, solver)
    rho, rho_of = _density(problem)
    standard = {'p_zz': (lambda p: p, {}), 'rho': (rho, {}), **_viscosity(problem)}
    equations = problem.fem_solver['equations']
    if equations['generalized_reynolds']:
        standard |= {'rho_eff': (rho, {}), **_epsilon(problem)}
    if not equations['reynolds']:
        standard |= _wall_stress(problem, rho_of)
    standard |= _stabilization(problem, rho_of)

    for key, (fn, options) in standard.items():
        if key not in models.models:
            models.set_custom_function(key, fn, **options)


def _set_gap_height(problem: "Problem", solver: "ImplicitSolver") -> None:
    """Model `h`: initial profile, rigid displacement and elastic deformation."""
    elastic = problem.prop['elastic']
    if elastic['enabled']:
        defo_fun, G3 = lib.make_elastic_deformation(problem.decomp, problem.prop)
        h = lambda h_init, h_rigid, p_zz: h_init + h_rigid + defo_fun(p_zz)
        options = {'relaxation_factor': elastic['alpha_underrelax']}
        if problem.fem_solver['physics']['einm']:
            solver.set_elastic_Green(G3, wrt='p_zz')
    else:
        h = lambda h_init, h_rigid: h_init + h_rigid
        options = {}
    solver.models.set_custom_function('h', h, pointwise=False, **options)


def _density(problem: "Problem") -> tuple:
    """Model `rho`, and the same function with the arguments (p, h, rho_prev) for use inside other models."""
    if problem.pressure.takes_h:
        rho = lib.make_rho_invert(_p_of_rho(problem))
        return rho, rho
    rho = lib.make_rho(problem.prop)
    return rho, lambda p, h, rho_prev: rho(p)


def _p_of_rho(problem: "Problem"):
    return lambda rho, h: problem.pressure.f_point(rho, h)


def _relaxation(problem: "Problem") -> dict:
    visc = problem.prop['viscosity']
    return {'relaxation_factor': visc['alpha_underrelax'],
            'apply_relaxation_to_gradient': visc['underrelax_gradient_value']}


def _viscosity(problem: "Problem") -> dict:
    visc = problem.prop['viscosity']
    if problem.fem_solver['equations']['reynolds'] and problem.fem_solver['stabilization']['mass_supg']:
        # deta_dp, deta_dh are part of the UPG residual, so they are not frozen or scaled
        options = {'relaxation_factor': visc['alpha_underrelax']}
    else:
        options = {'differentiate': not visc['freeze_gradient'], **_relaxation(problem)}
    return {'eta': (lib.make_eta(problem.prop), options)}


def _epsilon(problem: "Problem") -> dict:
    if problem.pressure.takes_h:
        epsilon = lib.make_epsilon_invert(problem.prop, _p_of_rho(problem))
    else:
        epsilon = lib.make_epsilon(problem.prop)
    return {'epsilon': (epsilon, _relaxation(problem))}


def _wall_stress(problem: "Problem", rho_of) -> dict:
    """`delta_tau_xz`, `tau_xz_bot` and the same for yz: analytic, GP or user function."""
    standard = {}
    for d, stress, analytic, gp, user in (
            ('xz', problem.wall_stress_xz,
             lib.make_wall_stress_xz, lib.make_wall_stress_xz_gp, lib.make_wall_stress_xz_user),
            ('yz', problem.wall_stress_yz,
             lib.make_wall_stress_yz, lib.make_wall_stress_yz_gp, lib.make_wall_stress_yz_user)):
        f_walls = lambda *args, stress=stress: stress.f_walls(*args)
        options = {}
        fixed = {} if problem.fem_solver['equations']['cavitation'] else {'theta': 0.0}
        if stress.is_gp_model:
            walls = gp(f_walls, rho_of)
            fixed = {}
        elif stress.is_custom:
            walls = user(f_walls, rho_of)
        else:
            walls = analytic(problem.prop, rho_of)
            options = _relaxation(problem)
        standard[f'delta_tau_{d}'] = (lib.compose(walls, lambda bot_top: bot_top[1] - bot_top[0], **fixed), options)
        standard[f'tau_{d}_bot'] = (lib.compose(walls, lambda bot_top: bot_top[0], **fixed), {})
    return standard


def _stabilization(problem: "Problem", rho_of) -> dict:
    stab = problem.fem_solver['stabilization']
    equations = problem.fem_solver['equations']
    dx, dy = problem.grid['dx'], problem.grid['dy']
    h_elem = min(dx, dy)
    fns = {}

    if stab['mass_supg']:
        alpha = stab['mass_supg_factor']
        if equations['reynolds']:
            fns['tau_upg'] = lib.make_f_x_velocity(alpha, dx)
        elif stab['mass_supg_type'] == 'flux':
            fns |= {'f_x': lib.make_f_x_flux(alpha, dx), 'f_y': lib.make_f_y_flux(alpha, dy)}
        else:
            fns |= {'f_x': lib.make_f_x_velocity(alpha, dx), 'f_y': lib.make_f_y_velocity(alpha, dy)}

    if equations['cavitation'] and stab['oss'] and not equations['reynolds']:
        rho_l, alpha = problem.prop['rho_l'], stab['oss_alpha']
        fns |= {'a_vec_x': lib.make_a_vec_x(rho_l), 'a_vec_y': lib.make_a_vec_y(rho_l),
                'tau_a_x': lib.make_tau_a_x(rho_l, alpha, h_elem), 'tau_a_y': lib.make_tau_a_y(rho_l, alpha, h_elem)}

    if equations['cavitation'] and stab['fc'] and not equations['reynolds']:
        fns['fc_tau'] = lib.make_fc_tau(rho_of, stab['fc_beta'], h_elem)

    return {key: (fn, {'differentiate': False}) for key, fn in fns.items()}
