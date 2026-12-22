
import functools
from typing import NamedTuple, Callable

import jax
import jax.numpy as jnp
from jax import vmap, grad, jit, lax
from jax import Array


# from jax_autovmap import autovmap
# from soldis.newton import NewtonSolver, NewtonSolverOptions
# from GaPFlow import scalar_solver
from ._core import Gap, HANSState
from .fluidgap import FluidGap


class SlipGap(Gap):
    """Fluid gap with slip laws at the bottom and top wall (None: no slip)."""
    State = HANSState
    SIGN = jnp.array([[1.], [-1.]])  # slip velocity: fluid relative to the wall, outward at the top

    def __init__(self, fluid: FluidGap, bot: Slip = None, top: Slip = None, newton_steps: int = 20):
        self.fluid, self.laws, self.newton_steps = fluid, (bot, top), newton_steps

    def _residual(self, vf: jax.Array, s: State) -> jax.Array:
        """Friction minus fluid stress at both walls; vf = wall_velocities at walls without slip."""
        slip = (vf - s.wall_velocities) * self.SIGN
        fluid = self.fluid.wall_stress(s.replace(wall_velocities=vf))
        return jnp.stack([vf[i] - s.wall_velocities[i] if law is None else law.stress_2D(slip[i]) - fluid[i]
                          for i, law in enumerate(self.laws)])

    def _newton(self, f: Callable, vf: jax.Array) -> jax.Array:
        return lax.fori_loop(0, self.newton_steps, lambda _, vf: vf - _linear_solve(jax.jacfwd(f)(vf), f(vf)), vf)

    def fluid_wall_velocities(self, s: State) -> jax.Array:
        return lax.custom_root(lambda vf: self._residual(vf, s), s.wall_velocities, self._newton,
                               lambda g, y: _linear_solve(jax.jacfwd(g)(y), y))

    def fluid_state(self, s: State):
        return s.replace(wall_velocities=self.fluid_wall_velocities(s))

    def wall_stress(self, s: State) -> jax.Array:
        return self.fluid.wall_stress(self.fluid_state(s))

    def slip_lengths(self, s: State):
        fs = self.fluid_state(s)

        slip = jnp.linalg.norm((fs.wall_velocities - s.wall_velocities) * self.SIGN, axis=-1)

        gam = jnp.linalg.norm(self.fluid.wall_shear_rates(fs), axis=-1)

        return slip / gam

    def slip_length_bot(self, s: State):
        return self.slip_lengths(s)[0]

    def slip_length_top(self, s: State):
        return self.slip_lengths(s)[1]

    def register_custom_functions(self, models, **defaults):
        super().register_custom_functions(models, **defaults)
        models.set_custom_function('slip_length_bot',  self.Params.wrap_args(self.slip_length_bot, **defaults))
        models.set_custom_function('slip_length_top', self.Params.wrap_args(self.slip_length_top, **defaults))


def _linear_solve(J: jax.Array, b: jax.Array) -> jax.Array:
    """J: (2, 2, 2, 2) Jacobian of a (2, 2) function, b: (2, 2)."""
    return jnp.linalg.solve(J.reshape(4, 4), b.reshape(4)).reshape(2, 2)



###### Slip laws
def sinhc(x):
    x = jnp.asarray(x)
    safe_x = jnp.where(x == 0, 1.0, x)
    return jnp.where(x == 0, 1.0, jnp.sinh(safe_x) / safe_x)


def compute_slip(fluid_wall_velocities:     Array, wall_velocities: Array):
    return (fluid_wall_velocities - wall_velocities) * jnp.array([[1], [-1]])

class Slip:
    def stress(self, slip_velocity: float) -> float:
        raise NotImplementedError

    def stress_2D(self, v: Array):
        # Regularised magnitudes (avoids 0/0 at zero slip; 1e-20 is negligible vs physical speeds)
        slip_velocity = jnp.sqrt(v[0] ** 2 + v[1] ** 2 + 1e-20)
        stress =  self.stress(slip_velocity)
        return  stress * v / slip_velocity


class SlipLengthSlip(Slip):
    def __init__(self, slip_length, viscosity):
        self.slip_length = slip_length
        self.viscosity  = viscosity

    def stress(self, slip_velocity: float) -> float:
        return self.viscosity / self.slip_length * slip_velocity

    def slip_vel_from_stress(self, stress: float):
        return self.slip_length / self.viscosity  * stress


class EyringSlip(Slip):
    def __init__(self, tc:float, vc: float):
        self.tc = tc
        self.vc = vc

    def stress(self, slip_velocity: float):
        """

        :param slip_velocity:
        :return:
        """

        v = slip_velocity / self.vc
        return jnp.arcsinh(v) * self.tc