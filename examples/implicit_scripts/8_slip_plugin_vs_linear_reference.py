"""Navier slip at the top wall: SlipGap plugin vs. built-in linear reference.

Compares ``SlipGap`` / ``SlipLengthSlip`` (top wall only, bottom no-slip) against GaPFlow's
built-in Navier-slip model, controlled by ``properties.slip_length`` and set up automatically
by ``Problem.from_string``.  Both runs use the same geometry (inclined slider), DH EOS and
viscosity; only the wall-stress implementation differs.  For linear (Navier) slip both must
give identical pressure and flux fields to machine precision.
"""
import numpy as np
import yaml
import matplotlib.pyplot as plt

from GaPFlow import FEMSolver, Problem
from GaPFlow.parallel import DomainDecomposition
from GaPFlow.solver_implicit.physics.term_lib import HANS, HANS_WALL_STRESS
from GaPFlow.models.pressure import rho_of_p_dh
from GaPFlow.models.continuum_wall_stress_nested._core import Gap
from GaPFlow.models.continuum_wall_stress_nested.fluidgap import NewtonianParabolicFlowFluidGap, NewtonianRheology
from GaPFlow.models.continuum_wall_stress_nested.slip import SlipGap, SlipLengthSlip


# =============================================================================
# Shared physics — DH EOS defaults of GaPFlow (io sanitizer: C1=3.5e10)
# =============================================================================

MU0 = 0.039
RHO_REF, P0_EOS, C1_EOS, C2_EOS = 877.7007, 101325., 3.5e10, 1.23


def rho(p):
    """Dowson-Higginson EOS."""
    return rho_of_p_dh(p, rho_ref=RHO_REF, P0=P0_EOS, C1=C1_EOS, C2=C2_EOS)


def eta(p):
    return MU0


# =============================================================================
# Reference: Problem.from_string — built-in Navier slip, no custom functions
# =============================================================================

_BASE_CONFIG = {
    'options': {'output': 'data/8_ref', 'save_output': False, 'print_progress': False},
    'grid': {
        'Lx': 0.02, 'Ly': 1., 'Nx': 100, 'Ny': 1,
        'xW': ['D', 'N', 'N'], 'xE': ['D', 'N', 'N'],
        'yS': ['P', 'P', 'P'], 'yN': ['P', 'P', 'P'],
        'xW_P': 1e5, 'xE_P': 1e5,
    },
    'geometry': {'type': 'inclined', 'hmax': 2e-5, 'hmin': 1e-5, 'U': 1.},
    'numerics': {'solver': 'implicit', 'dt': 1., 'max_it': 3},
    'properties': {
        'EOS': 'DH', 'rho_ref': RHO_REF, 'P0': P0_EOS, 'C1': C1_EOS, 'C2': C2_EOS,
        'shear': MU0, 'bulk': 0.,
    },
    'implicit_solver': {'tol_abs_resnorm': 1e-8, 'max_it': 20},
}


def run_ref(Ls):
    cfg = yaml.safe_load(yaml.safe_dump(_BASE_CONFIG))
    cfg['properties']['slip_length'] = float(Ls)
    problem = Problem.from_string(yaml.safe_dump(cfg))
    problem.run()
    fields = problem.fem_solver.fields


    x = fields.get_field('x_physical')[:, 0]
    return x, {key: fields.get_field(key, grid='Q1')[:, 0] for key in PLOTS if key not in ['slip_length_top']} | dict(slip_length_top=np.ones_like(x) * Ls)


# =============================================================================
# Plugin: FEMSolver with SlipGap / SlipLengthSlip
# =============================================================================

def run_plugin(Ls):
    domain = DomainDecomposition(Nx=100, Ny=1, Lx=0.02, Ly=1., periodic=(False, True))
    solver = FEMSolver(domain, options={'R_norm_tol': 1e-8, 'max_iter': 20, 'print_progress': True})
    solver.equations.add(HANS)
    solver.equations.add(HANS_WALL_STRESS)

    fields = solver.fields
    x = fields.get_field('x_physical')
    fields.add_field('h', 2e-5 - 1e-5 * x / 0.02)
    fields.add_field('U_bot', 1.)
    fields.add_field('U_top', 0.)
    fields.add_field('V_bot', 0.)
    fields.add_field('V_top', 0.)
    fields.add_field('dt', 1.)

    models = solver.models
    models.set_custom_function('rho', rho)

    fluid = NewtonianParabolicFlowFluidGap(rheology=NewtonianRheology(rho_of_p=rho, mu=eta))
    gap = SlipGap(fluid, bot=None, top=SlipLengthSlip(Ls, MU0))
    # SlipGap.register_custom_functions is WIP (references undefined `slip_length` diagnostic);
    # call the base-class method directly.
    gap.register_custom_functions(models, theta=0.)

    for side in ('W', 'E'):
        solver.bcs.set('p', side, 'D', 1e5)
        solver.bcs.set('jx', side, 'N', 0.)
        solver.bcs.set('jy', side, 'N', 0.)
    for dof, value in (('p', 1e5), ('jx', 0.), ('jy', 0.)):
        fields.set_field(dof, value)

    solver.link()
    models.describe()
    for _ in range(3):
        solver.advance()
    return x[:, 0], {key: fields.get_field(key, grid='Q1')[:, 0] for key in PLOTS}


# %%
# =============================================================================
# Plot
# =============================================================================

PLOTS = {'p': ('pressure [MPa]', 1e-6),
         'jx': (r'mass flux $j_x$ [kg/(m$^2$ s)]', 1.),
         'tau_xz_bot': (r'wall stress $\tau_{xz,\mathrm{bot}}$ [kPa]', 1e-3),
         'slip_length_top': (r'slip length $L_s$ [$\mu$m]', 1e6)
         }

LS_VALUES = [1e-6, 1e-4]
runners = {'plugin': (run_plugin, '-'), 'ref': (run_ref, '--')}

fig, axes = plt.subplots(len(LS_VALUES), len(PLOTS), figsize=(10, 4 * len(LS_VALUES)), sharex=True)

for row, Ls in enumerate(LS_VALUES):
    for case, (runner, ls) in runners.items():
        x, values = runner(Ls)
        for col, (key, (ylabel, scale)) in enumerate(PLOTS.items()):
            ax = axes[row, col]
            ax.plot(x * 1e3, values[key] * scale, label=case, ls=ls)
            ax.set_ylabel(ylabel)
            ax.set_title(rf'$L_s = {Ls:.0e}$ m')
    for col in range(len(PLOTS)):
        axes[row, col].set_xlabel('x [mm]')
        axes[row, col].legend()

plt.tight_layout()
plt.show()
