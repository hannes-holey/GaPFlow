"""HANS with a nonlinear slip law at the lower wall: inclined slider.

The wall stress comes from gap objects with one interface, `wall_stress(state)`: a fluid gap (Newtonian, parabolic
velocity profile) and a slip gap that wraps a fluid gap and puts slip laws at the walls. With slip, the fluid
velocities at the walls are unknown (x and y at both walls); they follow from the balance of fluid shear stress and
slip-law friction at every quadrature point. `jax.lax.custom_root` solves this balance with Newton and provides the
derivatives by the implicit function theorem, so the wall stress is a model like any other.

Diagnostic models, evaluated only when read with `get_field`: the wall stress `tau_xz_bot` and the slip length
`slip_length` at the lower wall.
"""
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from jax import lax

from GaPFlow import FEMSolver
from GaPFlow.parallel import DomainDecomposition
from GaPFlow.solver_implicit.physics.term_lib import HANS, HANS_WALL_STRESS


# =============================================================================
# Gap models
# =============================================================================

class State(NamedTuple):
    p: float
    rho: float
    theta: float
    jx: float
    jy: float
    h: float
    wall_velocities: jax.Array  # [[U_bot, V_bot], [U_top, V_top]]


class FluidGap:
    """Newtonian fluid with a parabolic velocity profile, no slip; `eta(p)`."""

    def __init__(self, eta: Callable):
        self.eta = eta

    def fluid_wall_velocities(self, s: State) -> jax.Array:
        return s.wall_velocities

    def wall_stress(self, s: State) -> jax.Array:
        """[[tau_xz_bot, tau_yz_bot], [tau_xz_top, tau_yz_top]]"""
        u_mean = jnp.array([s.jx, s.jy]) / (s.rho * (1. - s.theta))
        bot, top = s.wall_velocities
        shear_rate = jnp.stack([2. / s.h * (3. * u_mean - 2. * bot - top),
                                2. / s.h * (bot + 2. * top - 3. * u_mean)])
        return self.eta(s.p) * (1. - s.theta) * shear_rate


class Slip:
    """Isotropic slip law: friction stress from the magnitude of the slip velocity."""

    def stress(self, v: float) -> float:
        raise NotImplementedError

    def stress_2D(self, v: jax.Array) -> jax.Array:
        v_abs = jnp.sqrt(v[0]**2 + v[1]**2 + 1e-20)  # regularized at zero slip
        return self.stress(v_abs) * v / v_abs


class SlipLength(Slip):
    def __init__(self, eta: float, Ls: float):
        self.eta, self.Ls = eta, Ls

    def stress(self, v):
        return self.eta / self.Ls * v


class EyringSlip(Slip):
    def __init__(self, tau_c: float, v_c: float):
        self.tau_c, self.v_c = tau_c, v_c

    def stress(self, v):
        return self.tau_c * jnp.arcsinh(v / self.v_c)


class SlipGap:
    """Fluid gap with slip laws at the bottom and top wall (None: no slip)."""

    SIGN = jnp.array([[1.], [-1.]])  # slip velocity: fluid relative to the wall, outward at the top

    def __init__(self, fluid: FluidGap, bot: Slip = None, top: Slip = None, newton_steps: int = 20):
        self.fluid, self.laws, self.newton_steps = fluid, (bot, top), newton_steps

    def _residual(self, vf: jax.Array, s: State) -> jax.Array:
        """Friction minus fluid stress at both walls; vf = wall_velocities at walls without slip."""
        slip = (vf - s.wall_velocities) * self.SIGN
        fluid = self.fluid.wall_stress(s._replace(wall_velocities=vf))
        return jnp.stack([vf[i] - s.wall_velocities[i] if law is None else law.stress_2D(slip[i]) - fluid[i]
                          for i, law in enumerate(self.laws)])

    def _newton(self, f: Callable, vf: jax.Array) -> jax.Array:
        return lax.fori_loop(0, self.newton_steps, lambda _, vf: vf - _linear_solve(jax.jacfwd(f)(vf), f(vf)), vf)

    def fluid_wall_velocities(self, s: State) -> jax.Array:
        return lax.custom_root(lambda vf: self._residual(vf, s), s.wall_velocities, self._newton,
                               lambda g, y: _linear_solve(jax.jacfwd(g)(y), y))

    def wall_stress(self, s: State) -> jax.Array:
        return self.fluid.wall_stress(s._replace(wall_velocities=self.fluid_wall_velocities(s)))


def _linear_solve(J: jax.Array, b: jax.Array) -> jax.Array:
    """J: (2, 2, 2, 2) Jacobian of a (2, 2) function, b: (2, 2)."""
    return jnp.linalg.solve(J.reshape(4, 4), b.reshape(4)).reshape(2, 2)


# =============================================================================
# Solver with the gap model as wall stress (as in 1_hans.py)
# =============================================================================

def rho(p):
    """Dowson-Higginson."""
    return 850. * (5.9e8 + 1.34 * p) / (5.9e8 + p)


def eta(p):
    return 0.039


def run(gap):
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

    def state(p, jx, jy, h, U_bot, U_top, V_bot, V_top):
        return State(p, rho(p), 0., jx, jy, h, jnp.array([[U_bot, V_bot], [U_top, V_top]]))

    def wall_stress(*args):
        return gap.wall_stress(state(*args))

    # define custom functions for the solver models
    def delta_tau_xz(p, jx, jy, h, U_bot, U_top, V_bot, V_top):
        tau = wall_stress(p, jx, jy, h, U_bot, U_top, V_bot, V_top)
        return tau[1, 0] - tau[0, 0]

    def delta_tau_yz(p, jx, jy, h, U_bot, U_top, V_bot, V_top):
        tau = wall_stress(p, jx, jy, h, U_bot, U_top, V_bot, V_top)
        return tau[1, 1] - tau[0, 1]

    # diagnostics - only evaluated when calling get_field
    def tau_xz_bot(p, jx, jy, h, U_bot, U_top, V_bot, V_top):
        return wall_stress(p, jx, jy, h, U_bot, U_top, V_bot, V_top)[0, 0]

    def slip_length(p, jx, jy, h, U_bot, U_top, V_bot, V_top):
        """Navier: tau = eta / Ls * u_slip."""
        s = state(p, jx, jy, h, U_bot, U_top, V_bot, V_top)
        u_slip = gap.fluid_wall_velocities(s)[0, 0] - U_bot
        return eta(p) * u_slip / gap.wall_stress(s)[0, 0]

    models = solver.models
    models.set_custom_function('rho', rho)
    models.set_custom_function('delta_tau_xz', delta_tau_xz)
    models.set_custom_function('delta_tau_yz', delta_tau_yz)
    models.set_custom_function('tau_xz_bot', tau_xz_bot)
    models.set_custom_function('slip_length', slip_length)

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


# =============================================================================
# No slip vs. Eyring slip at the moving lower wall
# =============================================================================

PLOTS = {'p': ('pressure [MPa]', 1e-6),
         'jx': (r'mass flux $j_x$ [kg/(m$^2$ s)]', 1.),
         'tau_xz_bot': (r'wall stress $\tau_{xz,\mathrm{bot}}$ [kPa]', 1e-3),
         'slip_length': (r'slip length $L_s$ [$\mu$m]', 1e6)}

fluid = FluidGap(eta)
gaps = {'no slip': fluid,
        'Eyring slip, lower wall': SlipGap(fluid, bot=EyringSlip(tau_c=1e3, v_c=0.1))}

fig, ax = plt.subplots(2, 2, figsize=(10, 7))
for label, gap in gaps.items():
    x, values = run(gap)
    for a, (key, (ylabel, scale)) in zip(ax.flat, PLOTS.items()):
        a.plot(x * 1e3, values[key] * scale, label=label)
        a.set_ylabel(ylabel)
for a in ax.flat:
    a.set_xlabel('x [mm]')
    a.legend()
plt.show()
