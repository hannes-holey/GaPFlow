
import functools
from typing import NamedTuple, Callable

import jax
import jax.numpy as jnp
from jax import vmap, grad, jit, lax
from jax import Array


from jax_autovmap import autovmap
from soldis.newton import NewtonSolver, NewtonSolverOptions
from GaPFlow import scalar_solver
from ._core import Gap



class SlipGap(Gap):

    def __init__(
            self,
            fluidgap: Gap,
            slip_law_bot: Slip,
            slip_law_top: Slip,
            *,
            tol: float = 1e-8,
            maxiter: int = 20,
            verbose: bool = False,
    ):
        self.fluidgap = fluidgap
        self.slip_law_top = slip_law_top
        self.slip_law_bot = slip_law_bot


        @jit
        def ws_residual(fluid_wall_velocities_flat, params: SlipGap.Params):
            p = params
            fluid_wall_velocities = fluid_wall_velocities_flat.reshape(2, 2)
            slip_velocities = compute_slip(fluid_wall_velocities, p.wall_velocities)

            slip_stresses = jnp.vstack([self.slip_law_bot.stress_2D(slip_velocities[0]),
                                        self.slip_law_top.stress_2D(slip_velocities[1])])


            params_fluid = params._replace(wall_velocities=fluid_wall_velocities)

            return (slip_stresses - self.fluidgap.wall_stress(params_fluid)).reshape(-1)

        solver = NewtonSolver(
            ws_residual,
            # lin_solver # default lin_solver is direct
            tangent_lin_solver=lambda mv, b: jnp.linalg.solve(jax.jacfwd(mv)(jnp.zeros_like(b)), b),
            # % This is cheap because the matrix is just 2x2. The default would be GMRES
            options=NewtonSolverOptions(tol=tol, maxiter=maxiter, verbose=verbose, symmetric=False),
        )

        # @autovmap(fluid_wall_velocities=2, params=0)
        def root(fluid_wall_velocities, params: SlipGap.Params):
            return solver.root(fluid_wall_velocities.reshape(-1),  # initial guess
                               # parameters passed to the residual:
                               params
                               # wall_velocities, pressure_gradient, height, viscosity
                               ).value.reshape(2, 2)

        self._solve_fluid_wall_velocities = root

    # @autovmap(params=0)
    def wall_stress(self, params: Gap.Params):
        # initial_guess_fluid_wall_velocities = jnp.broadcast_to(params.wall_velocities, params.jx.shape + (2, 2))
        vf = self._solve_fluid_wall_velocities(params.wall_velocities, params)

        return self.fluidgap.wall_stress(params._replace(wall_velocities=vf))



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

    @autovmap(v=1, self=None)
    def stress_2D(self, v: Array):
        # Regularised magnitudes (avoids 0/0 at zero slip; 1e-20 is negligible vs physical speeds)
        slip_velocity = jnp.sqrt(v[0] ** 2 + v[1] ** 2 + 1e-20)
        stress =  self.stress(slip_velocity)
        return  stress * v / slip_velocity


class SlipLengthSlip(Slip):
    def __init__(self, slip_length, viscosity):
        self.slip_length = slip_length
        self.viscosity  = viscosity # TODO: here eta should be as argument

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
        vsðτ; pÞ 1⁄4 v0ðpÞsinh τ  τ0ðpÞ  �

        :param slip_velocity:
        :return:
        """

        v = slip_velocity / self.vc
        return jnp.arcsinh(v) * self.tc