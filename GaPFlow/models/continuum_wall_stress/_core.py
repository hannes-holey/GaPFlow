import functools
from typing import NamedTuple

import jax.numpy as jnp
from jax import vmap, grad, jit
from jax import Array


class Gap:
    """
    Important ! This class should be treated as immutable, or at least its parameters used in the jited functions !

    """


    class Params(NamedTuple): # Note: maybe this should be called macrostate, or average quantities, or so
        rho: float
        theta: float
        jx: float
        jy: float
        h: float
        dh_dx: float
        dh_dy: float

        wall_velocities: jnp.ndarray

        # No annotation, so NamedTuple treats it as a plain class attribute, not a field.
        ARGS = ('rho', 'theta', 'jx', 'jy', 'h', 'dh_dx', 'dh_dy',
                'U_bot', 'U_top', 'V_bot', 'V_top')

        @staticmethod
        def from_args(*args):
            rho, theta, jx, jy, h, dh_dx, dh_dy, U_bot, U_top, V_bot, V_top = args
            return Gap.Params(rho, theta, jx, jy, h, dh_dx, dh_dy, jnp.array([[U_bot, V_bot], [U_top, V_top]]))

        @property
        def U_bot(self):
            return self.wall_velocities[0, 0]

        @property
        def V_bot(self):
            return self.wall_velocities[0, 1]

        @property
        def U_top(self):
            return self.wall_velocities[1, 0]

        @property
        def V_top(self):
            return self.wall_velocities[1, 1]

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

    def _parse_args_to_params(self, *args):
        return Gap.Params.from_args(*args)

    def build_grad(self, ) -> None:
        vmap2 = lambda f: jit(vmap(vmap(f)))

        # Converts the list of arguments provided by GaPFlow to the named tuple expected in these functions
        def wrap(fun):
            @functools.wraps(fun)
            def mapped_fun(*args):
                # rho, theta, jx, jy, h, dh_dx, dh_dy, U_bot, U_top, V_bot, V_top = args
                params = self._parse_args_to_params(*args)
                return fun(params)

            return mapped_fun

        for direction in ['xz', 'yz']:
            for flag in '', '_bot', '_top':
                setattr(self, f'tau_{direction}{flag}', vmap2(wrap(getattr(self, f'_tau_{direction}{flag}'))))


        for argnum, var in enumerate(self.Params.ARGS):

            for direction in ['xz', 'yz']:
                setattr(self, f'dtau_{direction}_d{var}', vmap2(grad(wrap(getattr(self, f'_tau_{direction}')), argnums=argnum)))
                setattr(self, f'dtau_{direction}_bot_d{var}', vmap2(grad(wrap(getattr(self, f'_tau_{direction}_bot')), argnums=argnum)))
                setattr(self, f'dtau_{direction}_top_d{var}', vmap2(grad(wrap(getattr(self, f'_tau_{direction}_top')), argnums=argnum)))

