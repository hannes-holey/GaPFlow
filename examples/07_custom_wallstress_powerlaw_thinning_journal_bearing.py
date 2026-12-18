from GaPFlow.models.continuum_wall_stress.fluidgap import NonParabolicFluidGap, NewtonianRheology, PowerLawRheology
import matplotlib.pyplot as plt
import jax.numpy as jnp
import pandas as pd
from GaPFlow.config_utils import build_config
from GaPFlow.models.pressure import rho_of_p_dh


import io
import numpy as np
from pathlib import Path

from GaPFlow.io import read_yaml_input
from GaPFlow import Problem

base_config = """
options:
    output: /tmp/journal_bearing
    write_freq: 1
    save_output: False
    print_config: True

grid:
    Lx: 1.  
    Ly: 1. 
    Nx: 100
    Ny: 1
    xE: ['P', 'P', 'P']
    xW: ['P', 'P', 'P']
    yS: ['P', 'P', 'P']
    yN: ['P', 'P', 'P']

geometry:
    type: journal
    CR: 1.e-2
    eps: 0.7
    U: 0.1
    V: 0.

numerics:
    solver: implicit
    dt: 0.01
    tol: 1e-12
    max_it: 50000

properties:
    EOS: DH
    shear: 0.0794
    bulk: 0.
    P0: 101325
    rho_ref: 1.1853 
    T0: 323.15
    C1: 2.22e9
    C2: 1.66

implicit_solver:
    newton_relax: 1.0
    tol_abs_resnorm: 1e-06
    max_it: 10
    linear_solver: direct


"""

Nz = 30



prop_cycle = plt.rcParams['axes.prop_cycle']
colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"] # prop_cycle.by_key()['color']

# colors = prop_cycle.by_key()['color']
P = NonParabolicFluidGap.Params

eccentricity = 0.6
Rb = 1e-3 / (2 * jnp.pi)
CR = 0.01

U = 5 # m / s

config = build_config(base_config,
                      **{'geometry.CR': CR,
                         'geometry.eps': eccentricity,
                         'grid.Lx': Rb * 2 * jnp.pi ,
                         'geometry.U': U})

phi = 0.0794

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

for n in  (0.8,
           # 0.9, 1.,
           # 1.1
           ):
    c = next(colors_it)
    with io.StringIO(config) as ymlfile:
        inp = read_yaml_input(ymlfile)
    gap = NonParabolicFluidGap(
        PowerLawRheology(rho_of_p=lambda p: rho_of_p_dh(p, **{k: inp['properties'][k] for k in ['rho_ref', 'P0', 'C1', 'C2']}), phi=phi, n=n),
        Nz=Nz, verbose=False,
        tol=1e-12,
        maxiter=2000,
    )

    problem = Problem(options=inp['options'],
                      grid=inp['grid'],
                      numerics=inp['numerics'],
                      prop=inp['properties'],
                      geo=inp['geometry'],
                      fem_solver=inp['fem_solver'],
                      energy_spec=inp['energy_spec'],
                      custom_models=dict(wall_stress=gap),
                      )
    # vx_test, vy_test = model.velocity_profile(params._replace(jx = 0.8 * U),
    #                                           # Here it is important to provide a nonzero initial guess because the derivatives
    #                                           # of the power-law rheology are are ill defined at zero shear rate / stress
    #                                           initial_guess_stress_coeffs=jnp.array([-1., 0. , -0.5 , 0.]))
    # ax.plot(vx_test, model.z(h), label=f'n={n}', color=c, ls='-')
    # vx_test, vy_test = model.velocity_profile(params._replace(jx = 0.4 * U),
    #                                           initial_guess_stress_coeffs=jnp.array([-1., 0. , -0.5 , 0.]))
    # ax.plot(vx_test, model.z(h), label=f'n={n}', color=c, ls='--')
    #
    #

    problem.run()

    norm_factor = (CR * Rb / U) ** n  * (CR * Rb) / (2 * jnp.pi * Rb * phi)
    ax.plot(problem.topo.xx_norm[1:-1, 1], (problem.pressure.pressure[1:-1, 1] - problem.prop['P0']) * norm_factor, c=c, label = str(n))




ref_df = pd.read_csv(Path(__file__).parent / '_07_ref_data.csv', sep=';', header=[0, 1])
n_to_color = {n: c for n, c in zip((0.8, 0.9, 1., 1.1), colors)}
for n_val, col_offset in [(1.1, 0), (1.0, 2), (0.9, 4), (0.8, 6)]:
    xd = ref_df.iloc[:, col_offset].dropna().values
    yd = ref_df.iloc[:, col_offset + 1].dropna().values
    ax.plot(xd, yd, '+', ms = 1., c=n_to_color[n_val])



ax.legend()
# df = pd.DataFrame(_06_hans_paper_ref_data._0_8_0_5)
# ax.plot(df.X, df.Y, '+', c= colors[0])
# df = pd.DataFrame(_06_hans_paper_ref_data._0_8_1_5)
# ax.plot(df.X, df.Y, '+', c=colors[2])

fig.show()


# %%
from GaPFlow.viz.quadfield import evaluate_quadfield_on_nodes
figstress, axstress = plt.subplots()

axstress.plot(problem.topo.xx_norm[1:-1, 1], evaluate_quadfield_on_nodes(problem, 'tau_xz_bot')[:,0], c='k', label='GaPFlow')

figstress.show()