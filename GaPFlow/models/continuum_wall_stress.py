import functools
from typing import NamedTuple, Callable

import jax
import jax.numpy as jnp
from jax import vmap, grad, jit, lax
from jax import Array


from jax_autovmap import autovmap
from soldis.newton import NewtonSolver, NewtonSolverOptions
from GaPFlow import scalar_solver

def accept_gap_params(method):
    """Allow Gap methods to be called with a Gap.Params instance or unfolded scalars.

    Accepted calling conventions:
      method(params)                                    — Gap.Params instance
      method(rho, theta, jx, jy, h, dh_dx, dh_dy,
             U_bot, U_top, V_bot, V_top)               — 11 positional scalars
      method(rho, theta, ..., U_bot=.., U_top=..,
             V_bot=.., V_top=..)                       — kwargs for wall velocities
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        if len(args) == 1 and isinstance(args[0], Gap.Params) and not kwargs:
            params = args[0]
        elif len(args) == 11:
            rho, theta, jx, jy, h, dh_dx, dh_dy, U_bot, U_top, V_bot, V_top = args
            params = Gap.Params(rho, theta, jx, jy, h, dh_dx, dh_dy,
                                jnp.array([[U_bot, V_bot], [U_top, V_top]]))
        elif {'U_bot', 'U_top', 'V_bot', 'V_top'} <= kwargs.keys():
            U_bot, U_top = kwargs.pop('U_bot'), kwargs.pop('U_top')
            V_bot, V_top = kwargs.pop('V_bot'), kwargs.pop('V_top')
            params = Gap.Params(*args, wall_velocities=jnp.array([[U_bot, V_bot], [U_top, V_top]]), **kwargs)
        else:
            params = Gap.Params(*args, **kwargs)
        return method(self, params)
    return wrapper


class Gap:
    """
    Important ! This class should be treated as immutable, or at least its parameters used in the jited functions !

    """
    class Params(NamedTuple):
        rho: float
        theta: float
        jx: float
        jy: float
        h: float
        dh_dx: float
        dh_dy: float

        wall_velocities: jnp.ndarray


    # def __init__(self):
    #
    #
    #     self._step = 0
    #     # Simulation time getter for the history output, set by the Problem
    #     self.clock = lambda: float('nan')
    #     self.__solution = wrap_field(fc.get_real_field('solution'))
    #     self.__topo = wrap_field(fc.get_real_field('topography'))
    #     self.__extra = wrap_field(fc.get_real_field('extra'))
    #
    # I will probably need all the internal fields storage machinery analogous to the one in the GaussianProcess surogate and the WallStress classes
    #
    # Along with it a update method



    def wall_stress(self, params: Gap.Params) -> Array:
        raise NotImplementedError


    def _tau_xz(self, params: Gap.Params):
        return self._tau_xz_top(params) - self._tau_xz_bot(params)


    def _tau_yz(self, params: Gap.Params):
        return self._tau_yz_top(params) - self._tau_yz_bot(params)


    def _tau_xz_bot(self, params: Gap.Params):
        return self.wall_stress(params)[0, 0]


    def _tau_yz_bot(self, params: Gap.Params):
        return self.wall_stress(params)[0, 1]


    def _tau_xz_top(self, params: Gap.Params):
        return self.wall_stress(params)[1, 0]


    def _tau_yz_top(self, params: Gap.Params):
        return self.wall_stress(params)[1, 1]

    def build_grad(self, ) -> None:
        vmap2 = lambda f: jit(vmap(vmap(f)))

        # Converts the list of arguments provided by GaPFlow to the named tuple expected in these functions
        def wrap(fun):
            @functools.wraps(fun)
            def mapped_fun(*args):
                rho, theta, jx, jy, h, dh_dx, dh_dy, U_bot, U_top, V_bot, V_top = args
                params = Gap.Params(rho, theta, jx, jy, h, dh_dx, dh_dy,
                                    jnp.array([[U_bot, V_bot], [U_top, V_top]]))
                return fun(params)

            return mapped_fun

        for direction in ['xz', 'yz']:
            for flag in '', '_bot', '_top':
                setattr(self, f'tau_{direction}{flag}', vmap2(wrap(getattr(self, f'_tau_{direction}{flag}'))))


        for argnum, var in enumerate(['rho', 'theta', 'jx', 'jy', 'h', 'dh_dx', 'dh_dy', 'U_bot' , 'U_top', 'V_bot', 'V_top']):

            for direction in ['xz', 'yz']:
                setattr(self, f'dtau_{direction}_d{var}', vmap2(grad(wrap(getattr(self, f'_tau_{direction}')), argnums=argnum)))
                setattr(self, f'dtau_{direction}_bot_d{var}', vmap2(grad(wrap(getattr(self, f'_tau_{direction}_bot')), argnums=argnum)))
                setattr(self, f'dtau_{direction}_top_d{var}', vmap2(grad(wrap(getattr(self, f'_tau_{direction}_top')), argnums=argnum)))


class ParabolicFlowFluidGap(Gap):

    @staticmethod
    def _shear_rates_2D(params: Gap.Params):
        p=params
        u_mean_x = p.jx / (p.rho * (1.0 - p.theta))
        u_mean_y = p.jy / (p.rho * (1.0 - p.theta))

        U_bot = p.wall_velocities[0, 0]
        U_top = p.wall_velocities[1, 0]
        V_bot = p.wall_velocities[0, 1]
        V_top = p.wall_velocities[1, 1]

        gam_bot_x = 2.0 / p.h * (3.0 * u_mean_x - 2.0 * U_bot - U_top)
        gam_top_x = 2.0 / p.h * (U_bot + 2.0 * U_top - 3.0 * u_mean_x)
        gam_bot_y = 2.0 / p.h * (3.0 * u_mean_y - 2.0 * V_bot - V_top)
        gam_top_y = 2.0 / p.h * (V_bot + 2.0 * V_top - 3.0 * u_mean_y)

        return jnp.array([[gam_bot_x, gam_bot_y] , [gam_top_x,  gam_top_y]])

    @staticmethod
    def velocity_profile_function(params: Gap.Params):
        p=params
        u_mean_x = p.jx / (p.rho * (1.0 - p.theta))
        u_mean_y = p.jy / (p.rho * (1.0 - p.theta))

        U_bot = p.wall_velocities[0, 0]
        U_top = p.wall_velocities[1, 0]
        V_bot = p.wall_velocities[0, 1]
        V_top = p.wall_velocities[1, 1]


        def velocity(z):
            couette_x = U_bot + z / p.h * (U_top - U_bot)
            couette_y = V_bot + z / p.h * (V_top - V_bot)

            #                                       v mean velocity of the poiseulle term = total mean - couette mean
            poiseulle_x = z * (p.h- z) * 6 / p.h ** 2 * (u_mean_x - 0.5 * (U_bot + U_top) * (1 - p.theta))
            poiseulle_y = z * (p.h- z) * 6 / p.h ** 2 * (u_mean_y - 0.5 * (V_bot + V_top) * (1 - p.theta))

            return poiseulle_x + couette_x, poiseulle_y + couette_y

        return velocity

class IsoviscousParabolicFlowFluidGap(ParabolicFlowFluidGap):
    def __init__(self, mu0):
        self.mu0= mu0


    def wall_stress(self, params: Gap.Params) -> Array:
        etapt_cav = self.mu0 * (1.0 - params.theta)
        return etapt_cav * IsoviscousParabolicFlowFluidGap._shear_rates_2D(params)

class NewtonianParabolicFlowFluidGap(ParabolicFlowFluidGap):
    def __init__(self, eta_of_p: Callable[[float], float], rho_of_p: Callable[[float], float],
                 p_ini: float =  1., solver_options:  dict | None = None):
        self.eta_of_p = eta_of_p
        self.rho_of_p = rho_of_p
        _solver_options = {'maxit': 100, 'tol': 1e-10 * self.rho_of_p(p_ini), "relax": 1., "verbose":False}
        if solver_options is not None:
            _solver_options |= solver_options

        # Inverting rho of p to p of rho
        @jit
        def residual(p, rho):
            return self.rho_of_p(p) - rho

        self.p_of_rho = lambda rho, p0 = p_ini: scalar_solver.solve_newton(lambda p: residual(p, rho), x0 =p0, **_solver_options)

    def wall_stress(self, params: Gap.Params) -> Array:
        p = self.p_of_rho(params.rho)
        etapt = self.eta_of_p(p)
        etapt_cav = etapt * (1.0 - params.theta)
        return etapt_cav * IsoviscousParabolicFlowFluidGap._shear_rates_2D(params)


class SlipGap(Gap):


    def __init__(self, fluidgap: Gap, slip_law_bot: Slip, slip_law_top: Slip, ):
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
            options=NewtonSolverOptions(tol=1e-8, maxiter=20, verbose=False, symmetric=False),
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

# class TTSlip(Slip):
#     """Thompson-Troian slip law."""
#
#     def __init__(self, tc=10, vc=10):
#         self.tc = tc
#         self.vc = vc
#
#     def stress(self, slip_velocity: float):
#         v = slip_velocity / self.vc
#         return 2 * self.tc * (jnp.sqrt(1 + v ** 2) - jnp.abs(v)) * v



################################## Generalized Reynolds.

