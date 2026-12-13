import pytest
import jax
jax.config.update("jax_enable_x64", True)
from GaPFlow.models.continuum_wall_stress.fluidgap import Gap, NonParabolicFluidGap, ParabolicFlowFluidGap, \
    NewtonianRheology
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
