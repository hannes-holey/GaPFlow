"""Height-averaged Navier-Stokes (HANS) without an input file: inclined slider.

The solver is assembled by hand: grid, equations from the term library, fields, models, boundary conditions and
initial condition. A `Problem` with a YAML input does the same internally.
"""
import matplotlib.pyplot as plt

from GaPFlow import FEMSolver
from GaPFlow.parallel import DomainDecomposition
from GaPFlow.solver_implicit.physics.term_lib import HANS, HANS_WALL_STRESS

# one node in the periodic y direction: a 1D problem
domain = DomainDecomposition(Nx=100, Ny=1, Lx=0.02, Ly=1., periodic=(False, True))
solver = FEMSolver(domain, options={'R_norm_tol': 1e-8, 'max_iter': 20, 'print_progress': True})


# =============================================================================
# Equations
# =============================================================================

solver.equations.add(HANS)              # mass and momentum balance, DOFs jx, jy, p
solver.equations.add(HANS_WALL_STRESS)  # wall shear stress: models delta_tau_xz, delta_tau_yz
solver.equations.describe()


# =============================================================================
# Fields: all inputs of terms and models that are neither DOFs nor models
# =============================================================================

fields = solver.fields
x = fields.get_field('x_norm')
fields.add_field('h', 2e-5 - 1e-5 * x)  # rigid walls: the gap height is a field, not a model
fields.add_field('U_bot', 1.)
fields.add_field('U_top', 0.)
fields.add_field('V_bot', 0.)
fields.add_field('V_top', 0.)
fields.add_field('dt', 1.)


# =============================================================================
# Models: JAX-differentiable, arguments linked by name
# =============================================================================

eta = 0.039


def rho(p):
    """Dowson-Higginson."""
    return 850. * (5.9e8 + 1.34 * p) / (5.9e8 + p)


def delta_tau_xz(p, jx, h, U_bot, U_top):
    """tau_top - tau_bot of the parabolic velocity profile (Newtonian, no slip)."""
    return 12. * eta * ((U_bot + U_top) / 2. - jx / rho(p)) / h


def delta_tau_yz(p, jy, h, V_bot, V_top):
    return 12. * eta * ((V_bot + V_top) / 2. - jy / rho(p)) / h


models = solver.models
models.set_custom_function('rho', rho)
models.set_custom_function('delta_tau_xz', delta_tau_xz)
models.set_custom_function('delta_tau_yz', delta_tau_yz)


# =============================================================================
# Boundary conditions and initial condition
# =============================================================================

# per side either the pressure or the normal flux is prescribed
bcs = solver.bcs
for side in ('W', 'E'):
    bcs.set('p', side, 'D', 1e5)
    bcs.set('jx', side, 'N', 0.)
    bcs.set('jy', side, 'N', 0.)

fields.set_field('p', 1e5)
fields.set_field('jx', 0.)
fields.set_field('jy', 0.)


# =============================================================================
# Run
# =============================================================================

solver.link()
models.describe()

# without inertia, every time step reaches the steady state of its input
for _ in range(3):
    solver.advance()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(x * 20, fields.get_field('p') / 1e6)
ax[1].plot(x * 20, fields.get_field('jx', grid='Q1'))
ax[0].set_ylabel('pressure [MPa]')
ax[1].set_ylabel(r'mass flux $j_x$ [kg/(m$^2$ s)]')
for a in ax:
    a.set_xlabel('x [mm]')
plt.show()
