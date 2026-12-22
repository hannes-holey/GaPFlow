from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from jax import lax

from GaPFlow import FEMSolver
from GaPFlow.parallel import DomainDecomposition
from GaPFlow.solver_implicit.physics.term_lib import HANS, HANS_WALL_STRESS

from GaPFlow.models.continuum_wall_stress_nested.fluidgap import NewtonianParabolicFlowFluidGap, NewtonianRheology

def rho(p):
    """Dowson-Higginson."""
    return 850. * (5.9e8 + 1.34 * p) / (5.9e8 + p)


def eta(p):
    return 0.039

def run(case):
    domain = DomainDecomposition(Nx=100, Ny=1, Lx=0.02, Ly=1., periodic=(False, True))
    solver = FEMSolver(domain, options={'R_norm_tol': 1e-8, 'max_iter': 20, 'print_progress': True})
    solver.equations.add(HANS)
    solver.equations.add(HANS_WALL_STRESS)
    solver.equations.describe()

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

    match case:
        case 'plugin':
            gap = NewtonianParabolicFlowFluidGap(rheology=NewtonianRheology(rho_of_p=rho, mu=eta))
            gap.register_custom_functions(models, theta=0.) # We have no cavitation so we need to predefine theta
        case 'ref':
            def delta_tau_xz(p, jx, h, U_bot, U_top):
                """tau_top - tau_bot of the parabolic velocity profile (Newtonian, no slip)."""
                return 12. * eta(0) * ((U_bot + U_top) / 2. - jx / rho(p)) / h

            def delta_tau_yz(p, jy, h, V_bot, V_top):
                return 12. * eta(0) * ((V_bot + V_top) / 2. - jy / rho(p)) / h

            models.set_custom_function('delta_tau_xz', delta_tau_xz)
            models.set_custom_function('delta_tau_yz', delta_tau_yz)
        case _:
            raise ValueError(f'Unknown case {case}')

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
    return x, {key: fields.get_field(key, grid='Q1') for key in PLOTS}


PLOTS = {'p': ('pressure [MPa]', 1e-6),
         'jx': (r'mass flux $j_x$ [kg/(m$^2$ s)]', 1.),
         # 'tau_xz_bot': (r'wall stress $\tau_{xz,\mathrm{bot}}$ [kPa]', 1e-3),
         # 'slip_length': (r'slip length $L_s$ [$\mu$m]', 1e6)
         }

lns = ['-', '--']

fig, ax = plt.subplots(2, 2, figsize=(10, 7))
for case, ls in zip(['plugin', 'ref'], lns):
    label = case
    x, values = run(case)
    for a, (key, (ylabel, scale)) in zip(ax.flat, PLOTS.items()):
        a.plot(x * 1e3, values[key] * scale, label=label, ls=ls)
        a.set_ylabel(ylabel)
    for a in ax.flat:
        a.set_xlabel('x [mm]')
        a.legend()
    plt.show()
