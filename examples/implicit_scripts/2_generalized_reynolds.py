"""Generalized Reynolds equation with cavitation, without an input file: parabolic slider.

The generalized Reynolds equation takes its flow coefficients from two models:

    d/dt(rho_eff h (1 - theta)) - div(epsilon grad p) + div(U_m rho_eff h (1 - theta)) = 0

Here epsilon = rho h^3 / (12 eta) with a pressure-dependent viscosity (Barus). Upwind Petrov-Galerkin (UPG)
stabilizes the transport of theta in the cavitated zone.
"""
import jax.numpy as jnp
import matplotlib.pyplot as plt

from GaPFlow import FEMSolver
from GaPFlow.parallel import DomainDecomposition
from GaPFlow.solver_implicit.physics.term_lib import GEN_REY, GEN_REY_UPG

domain = DomainDecomposition(Nx=200, Ny=1, Lx=0.02, Ly=1., periodic=(False, True))
solver = FEMSolver(domain, options={'R_norm_tol': 1e-8, 'max_iter': 10, 'print_progress': True})


# =============================================================================
# Equations
# =============================================================================

solver.equations.add(GEN_REY)      # DOFs p and theta (cavity fraction)
solver.equations.add(GEN_REY_UPG)  # without it, theta oscillates from node to node
solver.equations.describe()


# =============================================================================
# Fields
# =============================================================================

fields = solver.fields
x = fields.get_field('x_norm')
fields.add_field('h', 1e-5 + 1e-5 * (2. * x - 1.)**2)
fields.add_field('U_bot', 1.)
fields.add_field('U_top', 0.)
fields.add_field('V_bot', 0.)
fields.add_field('V_top', 0.)
fields.add_field('dt', 1.)
fields.add_field('p_cav', 2e4)     # cavitation pressure
fields.add_field('fb_p_ref', 1e5)  # pressure scale of the cavitation condition


# =============================================================================
# Models
# =============================================================================

def rho(p):
    """Dowson-Higginson."""
    return 850. * (5.9e8 + 1.34 * p) / (5.9e8 + p)


def eta(p):
    """Barus."""
    return 0.039 * jnp.exp(2e-8 * p)


def epsilon(p, h):
    return rho(p) * h**3 / (12. * eta(p))


def tau_upg(U_bot, U_top):
    """UPG coefficient: half an element length, upwind."""
    return 0.5 * domain.dx * jnp.sign(U_bot + U_top)


models = solver.models
models.set_custom_function('rho_eff', rho)
models.set_custom_function('epsilon', epsilon)
models.set_custom_function('tau_upg', tau_upg, differentiate=False)  # frozen in the Jacobian


# =============================================================================
# Boundary conditions and initial condition
# =============================================================================

bcs = solver.bcs
for side in ('W', 'E'):
    bcs.set('p', side, 'D', 1e5)
    bcs.set('theta', side, 'D', 0.)

fields.set_field('p', 1e5)
fields.set_field('theta', 0.)


# =============================================================================
# Run
# =============================================================================

solver.link()
models.describe()

# with cavitation, Newton stalls at a residual of about 1e-4; the solution converges over the time steps
for _ in range(6):
    solver.advance()

fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].plot(x * 20, fields.get_field('p') / 1e6)
ax[1].plot(x * 20, fields.get_field('theta'))
ax[0].set_ylabel('pressure [MPa]')
ax[1].set_ylabel(r'cavity fraction $\theta$')
for a in ax:
    a.set_xlabel('x [mm]')
plt.show()
