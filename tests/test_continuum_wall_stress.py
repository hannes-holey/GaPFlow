import pytest
import jax
jax.config.update("jax_enable_x64", True)
from GaPFlow.models.continuum_wall_stress.fluidgap import Gap, NonParabolicFluidGap, ParabolicFlowFluidGap, \
    NewtonianRheology, PowerLawRheology
import jax.numpy as jnp
import numpy as np

@pytest.fixture
def gap_params():
    return Gap.Params()

P = NonParabolicFluidGap.Params


@pytest.mark.parametrize("h", [1., 2.])
@pytest.mark.parametrize("Nz", [4, 100])
@pytest.mark.parametrize("params", [
    # This should be exact because we do trapezoidal integral on actually linear profiles
    P(1.,1., 0.,  0. , 0., 1. , 0. , 0., jnp.array([[0., 0],[0, 0]])),
        P(1., 1., 0., 0.5, 0., 1., 0., 0., jnp.array([[1., 0], [0, 0]])),
        P(1., 1., 0., 0, 0.5, 1., 0., 0., jnp.array([[0., 1.], [0, 0]])),
        P(1., 1., 0., 0.5, 0., 1., 0., 0., jnp.array([[0., 0], [1., 0]])),
        P(1., 1., 0., 0, 0.5, 1., 0., 0., jnp.array([[0, 0], [0, 1.]])),
    # Here we need to discretize better because the profile is not linear
    P(1.,1., 0., 0., 0., 1., 0., 0., jnp.array([[0, 1.], [0, 0]])),
    P(1.,1., 0., 0., 0., 1., 0., 0., jnp.array([[1., 0], [0, 0]])),
    P(1.,1., 0., 0., 0., 1., 0., 0., jnp.array([[0, 0], [1., 0]])),
    P(1.,1., 0., 0., 0., 1., 0., 0., jnp.array([[0, 0], [0, 1.]])),
    P(1.,1., 0., 1., 0., 1., 0., 0., jnp.array([[0, 0],[0, 0.]]) ),
    P(1.,1., 0., 0., 1., 1., 0., 0., jnp.array([[0, 0],[0, 0.]]) ),
])
def test_generalized_velocity_profile_against_parabolic(params: NonParabolicFluidGap.Params, Nz, h):
    params = params._replace(h=h)
    model = NonParabolicFluidGap(NewtonianRheology(rho_of_p=lambda p: 1. + (p -1)/ 100, mu=1.), Nz = Nz, verbose=True)

    vx_test, vy_test = model.velocity_profile(params)

    z = model.z(params.h)

    vx_ref, vy_ref = ParabolicFlowFluidGap.velocity_profile_function(params)(z)

    np.testing.assert_allclose(vx_test, vx_ref, rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(vy_test, vy_ref, rtol=1e-4, atol=1e-8)



@pytest.mark.parametrize("n", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("phi", [0.1, 1.0, 5.0])
@pytest.mark.parametrize("gamma", [0.1, 1.0, 10.0, -0.1, 1., 10.])
def test_powerlaw_stress_shear_rate_roundtrip(gamma, phi, n):
    """shear_rate_from_stress is the inverse of stress_from_shear_rate."""
    rho_of_p = lambda p: 1.0
    rheology = PowerLawRheology(rho_of_p=rho_of_p, phi=phi, n=n)
    p = 1.0
    tau = rheology.stress_from_shear_rate(gamma, p)
    gamma_recovered = rheology.shear_rate_from_stress(tau, p)
    np.testing.assert_allclose(gamma_recovered, gamma, rtol=1e-10)


@pytest.mark.parametrize("n", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("phi", [0.1, 1.0, 5.0])
@pytest.mark.parametrize("tau", [0.1, 1.0, 10.0, -0.1, 1., 10.])
def test_powerlaw_shear_rate_stress_roundtrip(tau, phi, n):
    """stress_from_shear_rate is the inverse of shear_rate_from_stress."""
    rho_of_p = lambda p: 1.0
    rheology = PowerLawRheology(rho_of_p=rho_of_p, phi=phi, n=n)
    p = 1.0
    gamma = rheology.shear_rate_from_stress(tau, p)
    tau_recovered = rheology.stress_from_shear_rate(gamma, p)
    np.testing.assert_allclose(tau_recovered, tau, rtol=1e-10)


@pytest.mark.parametrize("n", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("phi", [0.1, 1.0, 5.0])
@pytest.mark.parametrize("tau",  [0.1, 1.0, 10.0, -0.1, 1., 10.])
def test_powerlaw_inverse_viscosity_consistent_with_shear_rate(tau, phi, n):
    """inverse_viscosity(tau) * tau == shear_rate_from_stress(tau), i.e. 1/eta = gamma/tau."""
    rho_of_p = lambda p: 1.0
    rheology = PowerLawRheology(rho_of_p=rho_of_p, phi=phi, n=n)
    p = 1.0
    gamma = rheology.shear_rate_from_stress(tau, p)
    inv_visc_times_tau = rheology.inverse_viscosity(tau, p) * tau
    np.testing.assert_allclose(inv_visc_times_tau, gamma, rtol=1e-10)


def test_generalized_velocity_profile_powerlaw():
    """

    Test velocity profiles and resulting pressure profiles

    Returns
    -------

    """