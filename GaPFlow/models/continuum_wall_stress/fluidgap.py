import functools
from typing import NamedTuple, Callable

import jax
import jax.numpy as jnp
import quadax
from jax import vmap, grad, jit, lax
from jax import Array


from jax_autovmap import autovmap
from soldis.newton import NewtonSolver, NewtonSolverOptions
from GaPFlow import scalar_solver
from ._core import Gap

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

def sinhc(x):
    x = jnp.asarray(x)
    safe_x = jnp.where(x == 0, 1.0, x)
    return jnp.where(x == 0, 1.0, jnp.sinh(safe_x) / safe_x)



class Rheology():
    def __init__(self, rho_of_p: Callable[[float], float], p_ini=1., solver_options = None):
        self.rho_of_p: Callable[[float], float] = rho_of_p

        # Inverting rho of p to p of rho
        @jit
        def residual(p, rho):
            return self.rho_of_p(p) - rho
        _solver_options = {'maxit': 100, 'tol': 1e-10 * self.rho_of_p(p_ini), "relax": 1., "verbose":False}
        if solver_options is not None:
            _solver_options |= solver_options

        self.p_of_rho = lambda rho, p0=p_ini: scalar_solver.solve_newton(lambda p: residual(p, rho), x0=p0,
                                                                         **_solver_options)

    def shear_rate_from_stress(self, tau, p):
        pass

    def inverse_viscosity(self, tau, p):
        pass




class NewtonianRheology(Rheology):
    def __init__(self, rho_of_p: Callable[[float], float], mu: float | Callable[[float], float], *args, **kwargs):

        self.mu: Callable[[float], float]
        if callable(mu):
            self.mu = mu
        else:
            self.mu = lambda *args, **kwargs: mu

        super().__init__(rho_of_p, *args, **kwargs)

    def shear_rate_from_stress(self, tau, p):
        return tau / self.mu(p)

    def inverse_viscosity(self, tau, p):
        return 1 / self.mu(p)

class EyringRheology(Rheology):
    def __init__(self, rho_of_p: Callable[[float], float],
                 mu0: float | Callable[[float], float], tauE: float, *args, **kwargs):
        self.mu0: Callable[[float], float]
        if callable(mu0):
            self.mu0 = mu0
        else:
            self.mu0 = lambda *args, **kwargs: mu0
        self.tauE = tauE
        self.rho_of_p = rho_of_p

        super().__init__(rho_of_p, *args, **kwargs)


    def shear_rate_from_stress(self, tau, p):
        mu0 = self.mu0(p)
        return (self.tauE / mu0) * jnp.sinh(tau / self.tauE)

    def inverse_viscosity(self, tau, p):
        return sinhc(tau / self.tauE) / self.mu0(p)


class PowerLawRheology(Rheology):
    def __init__(self, rho_of_p: Callable[[float], float], phi: float, n: float,
                 eps: float = 1e-8, *args, **kwargs):
        r"""Power-law rheology relating stress to shear rate.

        .. math::

            \tau = \phi \dot{\gamma}^n

        Parameters
        ----------
        phi : float
            Prefactor.
        n : float
            Exponent. Values below 1 give shear-thinning; above 1 give
            shear-thickening.
        eps : float, optional
            Regularization parameter for the sqrt-smoothed absolute value,
            ``|x| → sqrt(x² + eps²)``. Eliminates derivative singularities at
            zero shear rate / stress. Default is 1e-8.

        Examples
        --------
        .. plot::

            import numpy as np
            import matplotlib.pyplot as plt
            from GaPFlow.models.continuum_wall_stress.fluidgap import PowerLawRheology

            gamma = np.linspace(-2, 2, 300)
            fig, ax = plt.subplots()
            for n, ls in zip([0.5, 0.8, 1.5], ["-", "--", "-."]):
                rh = PowerLawRheology(lambda p: p, phi=1.0, n=n)
                ax.plot(gamma, rh.stress_from_shear_rate(gamma, 1.0),
                        linestyle=ls, label=fr"$n={n}$")
            ax.set_xlabel(r"$\dot{\gamma}$")
            ax.set_ylabel(r"$\tau$")
            ax.legend()
            ax.set_title(r"Power-law: $\tau = \phi\,\dot{\gamma}^n$,  $\phi=1$")
            plt.tight_layout()
        """
        self.phi = phi
        self.n = n
        self.eps = eps
        super().__init__(rho_of_p, *args, **kwargs)

    def stress_from_shear_rate(self, gamma, p):
        return self.phi * gamma * (gamma**2 + self.eps**2) ** ((self.n - 1) / 2)

    def shear_rate_from_stress(self, tau, p):
        phi_inv = 1.0 / self.phi
        return tau * phi_inv * (tau**2 * phi_inv**2 + self.eps**2) ** ((1/self.n - 1) / 2)

    def inverse_viscosity(self, tau, p):
        return (tau**2 + self.eps**2) ** ((1/self.n - 1) / 2) * self.phi ** (-1/self.n)



class NonParabolicFluidGap(Gap):
    """
    computes the wall stress for a non-parabolic fluid gap for given pressure gradients

    """
    class Params(NamedTuple): # Note: maybe this should be called macrostate, or average quantities, or so
        p: float
        rho: float # Temporary, later , only p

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

    def _parse_args_to_params(self, *args):
        rho, theta, jx, jy, h, dh_dx, dh_dy, U_bot, U_top, V_bot, V_top = args
        p = self.thinning_model.p_of_rho(rho)
        return NonParabolicFluidGap.Params(p, rho, theta, jx, jy, h, dh_dx, dh_dy,
                                               jnp.array([[U_bot, V_bot], [U_top, V_top]]))

    def __init__(self, thinning_model : Rheology, Nz: int = 5,
                 *,
                 tol: float = 1e-8,
                 maxiter: int = 2000,
                 verbose: bool = False,
                 eps_tau_mag: float = 1e-12
                 ):
        self.Nz : int = Nz
        self.thinning_model = thinning_model
        self.eps_tau_mag = eps_tau_mag

        @jax.jit
        def residual(ukn: Array, params: NonParabolicFluidGap.Params) -> Array:

            # isotropic shear thinning: only shear stress magnitude matters
            z = jnp.linspace(0, 1, self.Nz)
            dz = z[1] - z[0]

            # For now: isothermal
            rho_z = self.thinning_model.rho_of_p(params.p) * jnp.ones_like(z)

            u_z, v_z = self._velocity_profile(ukn, params)

            du_residual = u_z[-1] - params.U_top
            dv_residual = v_z[-1] - params.V_top

            # This ensures that we are exact in the newtonian, parabolic case, so that
            # the generalized model is not worse than the newtonian model.
            jx_residual = quadax.simpson(u_z * rho_z, dx = dz) - params.jx
            jy_residual = quadax.simpson(v_z * rho_z, dx = dz) - params.jy

            return jnp.array([du_residual, dv_residual, jx_residual, jy_residual])
            # applied_shear_rate_y = (params.V_top - params.V_bot ) / params.h

        self._stress_coeffs_residual = residual

        solver = NewtonSolver(
            residual,
            # lin_solver # default lin_solver is direct
            tangent_lin_solver=lambda mv, b: jnp.linalg.solve(jax.jacfwd(mv)(jnp.zeros_like(b)), b),
            # % This is cheap because the matrix is just 2x2. The default would be GMRES
            options=NewtonSolverOptions(tol=tol, maxiter=maxiter, verbose=verbose, symmetric=False),
        )

        # @autovmap(fluid_wall_velocities=2, params=0)
        def root(ukn, params: NonParabolicFluidGap.Params):
            return solver.root(ukn,  # initial guess
                               # parameters passed to the residual:
                               params
                               ).value
        self._solve_linear_stress_coeffs = root

    def z(self, h):
        return jnp.linspace(0, 1, self.Nz) * h

    def wall_stress(self, params: NonParabolicFluidGap.Params, initial_guess = jnp.zeros(4)) -> Array:

        taux_0, tauy_0, dp_dx, dp_dy = self._solve_linear_stress_coeffs(initial_guess, params)
        taux_h = taux_0 + dp_dx * params.h
        tauy_h = tauy_0 + dp_dy * params.h

        return jnp.array([[taux_0, tauy_0], [taux_h, tauy_h]])


    def _velocity_profile(self, linear_stress_coeffs: Array, params: Gap.Params, z : Array | None =None):
        taux_0, tauy_0, dp_dx, dp_dy = linear_stress_coeffs

        # isotropic shear thinning: only shear stress magnitude matters
        if z is None:
            z = jnp.linspace(0, 1, self.Nz) * params.h

        taux_z = taux_0 + dp_dx * z
        tauy_z = tauy_0 + dp_dy * z

        tau_mag_z = jnp.sqrt(taux_z ** 2 + tauy_z ** 2 + self.eps_tau_mag)

        ieta_z = self.thinning_model.inverse_viscosity(tau_mag_z, params.p)
        shear_rate_x_z = taux_z * ieta_z
        shear_rate_y_z = tauy_z * ieta_z

        u_z = quadax.cumulative_trapezoid(shear_rate_x_z, x=z, axis=-1, initial=0) + params.U_bot
        v_z = quadax.cumulative_trapezoid(shear_rate_y_z, x=z, axis=-1, initial=0) + params.V_bot
        return u_z, v_z

    def velocity_profile(self, params: NonParabolicFluidGap.Params, z : Array | None =None, initial_guess_stress_coeffs: Array = jnp.zeros(4)):
        linear_stress_coeffs = self._solve_linear_stress_coeffs(initial_guess_stress_coeffs, params)
        return self._velocity_profile(linear_stress_coeffs, params, z)