"""Lid-driven cavity: HANS in a gap of constant height, without wall friction.

With a flat gap and without wall stress, the height-averaged equations with inertia and in-plane viscous stresses
are the 2D Navier-Stokes equations of a compressible fluid. All sides are walls (jx = jy = 0, pressure Neumann); at
the north side the lid moves with U_lid, faded out towards the corners.
"""
import matplotlib.pyplot as plt
import numpy as np

from GaPFlow import FEMSolver
from GaPFlow.parallel import DomainDecomposition
from GaPFlow.solver_implicit.physics.term_lib import HANS, HANS_INERTIA, HANS_VISCOUS

U_LID = 0.01
TAPER_W = 0.1  # lid velocity faded out within this normalized distance from the corners

domain = DomainDecomposition(Nx=50, Ny=50, Lx=1., Ly=1., periodic=(False, False))
solver = FEMSolver(domain, options={'R_norm_tol': 1e-6, 'max_iter': 20, 'print_progress': True})


# =============================================================================
# Equations: no wall stress
# =============================================================================

solver.equations.add(HANS)
solver.equations.add(HANS_INERTIA)  # convection
solver.equations.add(HANS_VISCOUS)  # in-plane viscous stresses
solver.equations.describe()


# =============================================================================
# Fields and models
# =============================================================================

fields = solver.fields
fields.add_field('h', 1.)
fields.add_field('dt', 100.)  # large: the steady state after a few steps


def rho(p):
    """Power law, rho_0 = P_0 = 1: almost an isothermal ideal gas."""
    return p ** (1. - 5e-4)


def eta(p):
    return 0.5


solver.models.set_custom_function('rho', rho)
solver.models.set_custom_function('eta', eta)


# =============================================================================
# Boundary conditions and initial condition
# =============================================================================

# Dirichlet values enter without derivative: through rho(p), the lid value lags one Newton iteration behind
def jx_lid(p, x_norm):
    taper = 0.5 * (1. - np.cos(np.pi * np.clip(np.minimum(x_norm, 1. - x_norm) / TAPER_W, 0., 1.)))
    return rho(p) * U_LID * taper


bcs = solver.bcs
for side in ('W', 'E', 'S', 'N'):
    bcs.set('p', side, 'N', 0.)
    bcs.set('jx', side, 'D', 0.)
    bcs.set('jy', side, 'D', 0.)
bcs.set('jx', 'N', 'D', jx_lid)

fields.set_field('p', 1.)
fields.set_field('jx', 0.)
fields.set_field('jy', 0.)


# =============================================================================
# Run
# =============================================================================

solver.link()
solver.models.describe()

for _ in range(5):
    solver.advance()

x, y = fields.get_field('x_physical')[:, 0], fields.get_field('y_physical')[0]
p, r = fields.get_field('p'), fields.get_field('rho')
u, v = fields.get_field('jx', grid='Q1') / r, fields.get_field('jy', grid='Q1') / r

fig, axes = plt.subplots(2, 2, figsize=(10, 8.5), sharex=True, sharey=True)
panels = [(np.hypot(u, v), r'velocity magnitude $|\mathbf{u}|$', 'viridis'),
          (p - p.mean(), r'pressure $p - \bar{p}$', 'RdBu_r'),
          (u, r'velocity $u$', 'RdBu_r'),
          (v, r'velocity $v$', 'RdBu_r')]
for ax, (values, title, cmap) in zip(axes.flat, panels):
    limits = {} if cmap == 'viridis' else {'vmin': -np.abs(values).max(), 'vmax': np.abs(values).max()}
    im = ax.pcolormesh(x, y, values.T, cmap=cmap, shading='gouraud', **limits)
    fig.colorbar(im, ax=ax)
    ax.set(title=title, aspect='equal', xlim=(x[0], x[-1]), ylim=(y[0], y[-1]))
axes[0, 0].streamplot(x, y, u.T, v.T, color='white', linewidth=0.7)
for ax in axes[-1]:
    ax.set_xlabel('x')
for ax in axes[:, 0]:
    ax.set_ylabel('y')
plt.show()
