from GaPFlow.models.continuum_wall_stress.fluidgap import NonParabolicFluidGap, NewtonianRheology, PowerLawRheology
import matplotlib.pyplot as plt
import jax.numpy as jnp
import pandas as pd
import jax


jax.config.update("jax_debug_nans", True)
jax.config.update("jax_disable_jit", True)

jax.config.update("jax_enable_x64", True)


Nz = 100



prop_cycle = plt.rcParams['axes.prop_cycle']
colors = ["tab:blue", "tab:orange", "tab:green"]# prop_cycle.by_key()['color']


P = NonParabolicFluidGap.Params

U = 1.

rho = 1.
h=1.

# kinematics
params = P(
    p=1.,
    rho=rho,
    theta=0.,
    jx=1.,
    jy = 0.,
    h = h ,
    dh_dx = 0.,
    dh_dy = 0.,
    wall_velocities = jnp.array([[U, 0. ], [0.,0.]])
)

colors_it = iter(colors)

fig, ax = plt.subplots()
import _06_hans_paper_ref_data

phi = 1.
for n in  0.5, 1.,1.5 :
    c = next(colors_it)

    model = NonParabolicFluidGap(PowerLawRheology(rho_of_p=lambda p: 1. + (p - 1) / 100, phi=phi, n=n), Nz=Nz, verbose=True)
    vx_test, vy_test = model.velocity_profile(params._replace(jx = 0.8 * U),
                                              # Here it is important to provide a nonzero initial guess because the derivatives
                                              # of the power-law rheology are are ill defined at zero shear rate / stress
                                              # initial_guess_stress_coeffs=jnp.array([-1., 0. , -0.5 , 0.])
                                              )
    ax.plot(vx_test, model.z(h), label=f'n={n}', color=c, ls='-')
    vx_test, vy_test = model.velocity_profile(params._replace(jx = 0.4 * U),
                                              # initial_guess_stress_coeffs=jnp.array([-1., 0. , -0.5 , 0.])
                                              )
    ax.plot(vx_test, model.z(h), label=f'n={n}', color=c, ls='--')

df = pd.DataFrame(_06_hans_paper_ref_data._0_8_0_5)
ax.plot(df.X, df.Y, '+', c= colors[0])
df = pd.DataFrame(_06_hans_paper_ref_data._0_8_1_5)
ax.plot(df.X, df.Y, '+', c=colors[2])

fig.show()
