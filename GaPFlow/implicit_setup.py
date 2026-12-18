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
"""Translates the YAML input of a `Problem` into equations, fields, models, boundary conditions and initial condition of
the implicit solver.

Everything is set when the `Problem` is created and can be changed afterwards through `problem.fem_solver`.
"""
from dataclasses import dataclass
from typing import Callable, List, Optional, TYPE_CHECKING

import numpy as np

from .bc import BND_TO_KEY
from .implicit_output import set_topography, undeformed_height
from .models.pressure import eos_pressure, eos_rho
from .solver_implicit.physics import model_lib as lib
from .solver_implicit.physics import term_lib as sets
from .solver_implicit.physics.callback_lib import ForceBalance

if TYPE_CHECKING:
    from .models import LateralStress, Pressure
    from .problem import Problem
    from .solver_implicit.callbacks import CallbackContext
    from .solver_implicit.terms import TermSet

# Constants of the input that are fields of the solver
INPUT_FIELDS = {
    'geometry.U_bot': 'U_bot', 'geometry.U_top': 'U_top',
    'geometry.V_bot': 'V_bot', 'geometry.V_top': 'V_top',
    'properties.slip_length': 'Ls',
    'properties.force_x': 'force_x', 'properties.force_y': 'force_y',
    'properties.p_cav': 'p_cav',
    'numerics.dt': 'dt',
    'implicit_solver.stabilization.ad_alpha': 'ad_alpha',
}


# -----------------------------------------------------------------------------
# Equations
# -----------------------------------------------------------------------------

def add_equations(problem: "Problem", gp: Optional[dict] = None) -> None:
    """Add the term sets selected in the input, `gp` is the section of the GP models."""
    lateral = (gp or {}).get('lateral')
    if lateral is not None and lateral['components'] != 'mean':
        raise NotImplementedError("gp: lateral: the implicit solver supports only 'components: mean'")
    for termset in select_term_sets(problem.fem_config, lateral is not None):
        problem.fem_solver.equations.add(termset)


def select_term_sets(config: dict, lateral: bool = False) -> 'List[TermSet]':
    """Term sets for the flags in the input. `lateral`: the lateral pressure `p` differs from the wall pressure `p_zz`.

    The Reynolds equation ignores the flags in `physics`, and without cavitation those in `stabilization`
    are ignored.
    """
    equations, physics, stab = config['equations'], config['physics'], config['stabilization']
    cavitation = equations['cavitation']
    if equations['energy']:
        raise NotImplementedError("the energy equation is currently not supported by the implicit solver")
    if lateral and equations['reynolds']:
        raise NotImplementedError("gp: lateral is not supported by the Reynolds equation of the implicit solver")

    if equations['generalized_reynolds'] and equations['reynolds']:
        return [sets.GEN_REY] + [sets.GEN_REY_UPG] * stab['upg']
    if equations['reynolds']:
        return [sets.REY_CAV] + [sets.REY_CAV_UPG] * stab['upg'] if cavitation else [sets.REY]

    if cavitation:
        selected = [(True, sets.HANS_CAV),
                    (stab['ad'], sets.HANS_CAV_AD),
                    (stab['oss'], sets.HANS_CAV_OSS),
                    (stab['fc'], sets.HANS_CAV_FC),
                    (stab['upg'], sets.HANS_CAV_UPG),
                    (stab['upg'] and physics['squeeze'], sets.HANS_CAV_UPG_SQUEEZE)]
    else:
        selected = [(True, sets.HANS)]
    selected += [(lateral, sets.HANS_WALL_PRESSURE),
                 (physics['gap_shear'], sets.HANS_CAV_WALL_STRESS if cavitation else sets.HANS_WALL_STRESS),
                 (physics['plane_shear'], sets.HANS_VISCOUS),
                 (physics['inertia'], sets.HANS_INERTIA),
                 (physics['body_force'], sets.HANS_BODY_FORCE),
                 (physics['squeeze'], sets.HANS_CAV_SQUEEZE if cavitation else sets.HANS_SQUEEZE)]
    return [termset for active, termset in selected if active]


# -----------------------------------------------------------------------------
# Fields and load control
# -----------------------------------------------------------------------------

def add_fields(problem: "Problem") -> None:
    """Add the gap height and all constants of the input, also those that the selected equations do not need."""
    fields = problem.fem_solver.fields
    constants = {name: problem.get_input(key) for key, name in INPUT_FIELDS.items()}
    for name, value in (_gap_fields(problem) | constants | {'fb_p_ref': 1e5}).items():
        fields.add_field(name, _inner(value))


def _inner(value):
    """Array of the Q1 grid without the ghost nodes; numbers unchanged."""
    return value[1:-1, 1:-1] if np.ndim(value) else value


def _gap_fields(problem: "Problem") -> dict:
    """Parts of the gap height: `h_init` (initial profile) and `h_rigid` (rigid displacement)."""
    topo = problem.topo
    return {'h_init': topo.h - topo.deformation - topo.h0, 'h_rigid': topo.h0}


def add_force_balance(problem: "Problem") -> Optional[ForceBalance]:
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
    problem.fem_solver.add_callback(callback, ForceBalance.STAGES)
    return callback


# -----------------------------------------------------------------------------
# Initial and boundary conditions
# -----------------------------------------------------------------------------

def set_conditions(problem: "Problem") -> None:
    """Set the initial and boundary conditions of the input. Called again after a change of the input, then only those
    that follow from the changed entry are set, others may have been replaced by the user."""
    solver = problem.fem_solver
    if not hasattr(problem, '_input_conditions'):
        problem._input_conditions = {}
    before = problem._input_conditions

    for name, value in _initial_condition(problem).items():
        if before.get(name) != value:
            solver.fields.set_field(name, value)
            before[name] = value
    for key, condition in _boundary_conditions(problem).items():
        if before.get(key) != condition and not (key in before and callable(condition[1])):
            solver.bcs.set(*key, *condition)
            before[key] = condition


def _initial_condition(problem: "Problem") -> dict:
    """Uniform density and mean velocity of the walls. With a GP pressure, `p` is set in `init_gp`."""
    geo, rho, variables = problem.geo, problem.prop['rho_init'], problem.fem_solver.variables
    values = {'jx': rho * (geo['U_bot'] + geo['U_top']) / 2.1, 'jy': rho * (geo['V_bot'] + geo['V_top']) / 2.1}
    if not _pressure_model(problem).is_gp_model:
        values['p'] = _pressure_at(problem, rho)
    return {name: value for name, value in values.items() if name in variables}


def _boundary_conditions(problem: "Problem") -> dict:
    """(DOF, side) -> (type, value), for all DOFs that the standard equations can have."""
    grid = problem.grid
    conditions = {}
    for side in problem.fem_solver.bcs.sides:
        key = BND_TO_KEY[side]
        rho_type, *flux_types = grid[f'bc_{key}']
        normal_type = flux_types[0 if side in ('W', 'E') else 1]
        if not problem.fem_config['equations']['reynolds'] and (rho_type == 'D') == (normal_type == 'D'):
            raise ValueError(f"boundary {key}: give exactly one of density/pressure and normal mass flux as Dirichlet "
                             f"condition, got {grid[f'bc_{key}']}")
        values = grid.get(f'bc_{key}_D_val')
        rho, *fluxes = values if isinstance(values, list) else [values] * 3

        p = 0.
        if rho_type == 'D':
            p = grid[f'bc_{key}_P_val'] if f'bc_{key}_P_val' in grid else _pressure_at(problem, float(rho))
        conditions |= {('p', side): (rho_type, p), ('theta', side): (rho_type, 0.), ('xi', side): ('D', 0.)}
        for name, type, value in zip(('jx', 'jy'), flux_types, fluxes):
            if type == 'N':
                conditions[name, side] = ('N', 0.)
            elif value is not None:
                conditions[name, side] = ('D', float(value))
    return conditions


def _pressure_at(problem: "Problem", rho: float) -> 'float | Callable':
    """Pressure for a given density, with a GP pressure as function of the gap height."""
    pressure = _pressure_model(problem)
    if pressure.is_gp_model:
        return lambda h: pressure.p_from_rho(np.full_like(h, rho), h)
    return float(eos_pressure(np.array(rho), problem.prop))


def init_gap_height(problem: "Problem") -> None:
    """Start value of the gap height: the undeformed gap."""
    h = undeformed_height(problem)
    problem.fem_solver.fields.set_field('h', _inner(h))
    set_topography(problem, h)


def init_gp(problem: "Problem") -> None:
    """Point functions of the trained GP models, and the initial condition of `p` for a GP pressure."""
    for model in _gp_models(problem):
        model.build_grad()
    if _pressure_model(problem).is_gp_model and 'p' in problem.fem_solver.variables:
        fields = problem.fem_solver.fields
        fields.set_field('p', _pressure_at(problem, problem.prop['rho_init'])(fields.get_field('h')))


def _gp_models(problem: "Problem") -> list:
    return [model for model in (problem.pressure, problem.wall_stress_xz, problem.wall_stress_yz,
                                problem.lateral_stress_xx) if model.is_gp_model]


def _pressure_model(problem: "Problem") -> 'Pressure | LateralStress':
    """Model for the DOF `p`: the lateral pressure if it has its own GP, otherwise equal to the wall pressure."""
    return problem.lateral_stress_xx if problem.lateral_stress_xx.is_gp_model else problem.pressure


@dataclass(frozen=True)
class GPUpdate:
    """Callback 'step_start': training and active learning of the GP models of a problem on the solution of the previous
    time step. The models capture the state of the GPs, so all of them are recompiled after a training.

    Added automatically if there is a GP model.
    """
    problem: "Problem"

    def __call__(self, ctx: "CallbackContext") -> None:
        retrained = False
        for model in _gp_models(self.problem):
            gp_before = model.gp
            model.update(residuals=self.problem.residual_buffer, predictor=True)
            if model.gp is not gp_before:
                model.build_grad()
                retrained = True
        if retrained:
            models = self.problem.fem_solver.models
            for key in models.models:
                models.recompile_custom_function(key)


def add_callbacks(problem: "Problem") -> None:
    """Start value for `rho_prev`, and training of the GP models once per time step."""
    def start_density(ctx: "CallbackContext") -> None:
        if 'rho_prev' in ctx.fields.nodal_fields:
            ctx.fields.set_field('rho_prev', problem.prop['rho_init'])

    problem.fem_solver.add_callback(start_density, 'pre_run', name='start density')
    if _gp_models(problem):
        problem.fem_solver.add_callback(GPUpdate(problem), 'step_start')


# -----------------------------------------------------------------------------
# Changes of the input after loading
# -----------------------------------------------------------------------------

def check_input(problem: "Problem", key: str) -> None:
    """Raise an error if an entry of the input cannot be changed any more, see `Problem.set_input`."""
    is_flag = key.startswith('implicit_solver.') and key.count('.') == 2 and isinstance(problem.get_input(key), bool)
    if is_flag or key == 'properties.elastic.enabled':
        raise ValueError(f"'{key}' is fixed after loading, change the equations and models in problem.fem_solver")
    if (problem.fem_solver.equations.linked and key.startswith(('properties.', 'implicit_solver.'))
            and key not in INPUT_FIELDS):
        raise ValueError(f"'{key}' can only be changed before the first time step")


def apply_input(problem: "Problem", key: str) -> None:
    """Transfer a changed entry of the input to the fields and models."""
    fields = problem.fem_solver.fields
    if key in INPUT_FIELDS:
        fields.set_field(INPUT_FIELDS[key], problem.get_input(key))
    elif key.startswith('geometry.'):
        for name, value in _gap_fields(problem).items():
            fields.set_field(name, _inner(value))
    if key.startswith('geometry.') and not problem.fem_solver.equations.linked:
        set_conditions(problem)
    if key.startswith(('properties.', 'implicit_solver.')) and not problem.fem_solver.equations.linked:
        add_models(problem)
        set_conditions(problem)
        if problem.load_control is not None and problem.prop['elastic']['enabled']:
            problem.load_control.relaxation_factor = problem.prop['elastic']['alpha_underrelax']


# -----------------------------------------------------------------------------
# Models
# -----------------------------------------------------------------------------

def add_models(problem: "Problem") -> None:
    """Set the models that follow from the input. Called again after a change of the input, then models that the user
    has replaced are kept."""
    models = problem.fem_solver.models
    rho = _density(problem)
    standard = {'p_zz': (_wall_pressure(problem, rho), {}), **_gap_height(problem), 'rho': (rho, {}),
                **_viscosity(problem)}
    equations = problem.fem_config['equations']
    if equations['generalized_reynolds']:
        standard |= {'rho_eff': (rho, {}), **_epsilon(problem, rho)}
    if not equations['reynolds']:
        standard |= _wall_stress(problem, rho)
    standard |= _stabilization(problem, rho)

    set_before = getattr(problem, '_standard_models', {})
    for key, (fn, options) in standard.items():
        if models.models.get(key) is set_before.get(key):
            models.set_custom_function(key, fn, **options)
            set_before[key] = models.models[key]
    problem._standard_models = set_before


def _gap_height(problem: "Problem") -> dict:
    """Model `h`: initial profile, rigid displacement and elastic deformation. With EINM also `einm_factor`."""
    elastic = problem.prop['elastic']
    if not elastic['enabled']:
        return {'h': (lambda h_init, h_rigid: h_init + h_rigid, {'pointwise': False})}
    defo_fun, G3 = lib.make_elastic_deformation(problem.decomp, problem.prop)
    standard = {'h': (lambda h_init, h_rigid, p_zz: h_init + h_rigid + defo_fun(p_zz),
                      {'pointwise': False, 'relaxation_factor': elastic['alpha_underrelax']})}
    if problem.fem_config['physics']['einm']:
        standard['einm_factor'] = (lib.make_einm_factor(G3), {'differentiate': False})
        problem.fem_solver.set_elastic_Green(G3, factor='einm_factor')
    return standard


def _density(problem: "Problem"):
    pressure = _pressure_model(problem)
    if pressure.is_gp_model:
        return lib.make_rho_invert(lambda rho, h: pressure.f_point(rho, h))
    return lib.make_rho(problem.prop)


def _wall_pressure(problem: "Problem", rho) -> Callable:
    """`p_zz`: equal to `p`, or with a lateral GP from the density."""
    if not problem.lateral_stress_xx.is_gp_model:
        return lambda p: p
    if problem.pressure.is_gp_model:
        return lib.insert_functions(lambda rho, h: problem.pressure.f_point(rho, h), rho=rho)
    return lib.insert_functions(lambda rho: eos_pressure(rho, problem.prop), rho=rho)


def _relaxation(problem: "Problem") -> dict:
    visc = problem.prop['viscosity']
    return {'relaxation_factor': visc['alpha_underrelax'],
            'apply_relaxation_to_gradient': visc['underrelax_gradient_value']}


def _viscosity(problem: "Problem") -> dict:
    visc = problem.prop['viscosity']
    if problem.fem_config['equations']['reynolds'] and problem.fem_config['stabilization']['upg']:
        # deta_dp, deta_dh are part of the UPG residual, so they are not frozen or scaled
        options = {'relaxation_factor': visc['alpha_underrelax']}
    else:
        options = {'differentiate': not visc['freeze_gradient'], **_relaxation(problem)}
    return {'eta': (lib.make_eta(problem.prop), options)}


def _epsilon(problem: "Problem", rho) -> dict:
    return {'epsilon': (lib.make_epsilon(problem.prop, rho), _relaxation(problem))}


def _wall_stress(problem: "Problem", rho) -> dict:
    """`delta_tau_xz`, `tau_xz_bot`, `tau_xz_top` and the same for yz: analytic or GP."""
    standard = {}
    for d, stress in (('xz', problem.wall_stress_xz), ('yz', problem.wall_stress_yz)):
        for key in (f'delta_tau_{d}', f'tau_{d}_bot', f'tau_{d}_top'):
            if stress.is_gp_model:
                fn, options = getattr(lib, f'make_{key}_gp')(stress, rho), {}
            else:
                fn = getattr(lib, f'make_{key}')(problem.prop, rho)
                if not problem.fem_config['equations']['cavitation']:
                    fn = lib.fix_args(fn, theta=0.0)
                options = _relaxation(problem) if key == f'delta_tau_{d}' else {}
            standard[key] = (fn, options)
    return standard


def _stabilization(problem: "Problem", rho) -> dict:
    stab = problem.fem_config['stabilization']
    equations = problem.fem_config['equations']
    dx, dy = problem.grid['dx'], problem.grid['dy']
    h_elem = min(dx, dy)
    fns = {}

    if stab['upg']:
        alpha = stab['upg_factor']
        if equations['reynolds']:
            fns['tau_upg'] = lib.make_f_x_velocity(alpha, dx)
        elif stab['upg_type'] == 'flux':
            fns |= {'f_x': lib.make_f_x_flux(alpha, dx), 'f_y': lib.make_f_y_flux(alpha, dy)}
        else:
            fns |= {'f_x': lib.make_f_x_velocity(alpha, dx), 'f_y': lib.make_f_y_velocity(alpha, dy)}

    if equations['cavitation'] and stab['oss'] and not equations['reynolds']:
        prop, alpha = problem.prop, stab['oss_alpha']
        rho_l = prop['rho_l'] if 'rho_l' in prop else float(eos_rho(prop['p_cav'], prop))
        fns |= {'a_vec_x': lib.make_a_vec_x(rho_l), 'a_vec_y': lib.make_a_vec_y(rho_l),
                'tau_a_x': lib.make_tau_a_x(rho_l, alpha, h_elem), 'tau_a_y': lib.make_tau_a_y(rho_l, alpha, h_elem)}

    if equations['cavitation'] and stab['fc'] and not equations['reynolds']:
        fns['fc_tau'] = lib.make_fc_tau(rho, stab['fc_beta'], h_elem)

    return {key: (fn, {'differentiate': False}) for key, fn in fns.items()}
