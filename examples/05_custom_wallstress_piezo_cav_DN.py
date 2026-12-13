



import io
import pytest
import numpy as np

from GaPFlow.io import read_yaml_input
from GaPFlow import Problem
from GaPFlow.config_utils import build_config
import matplotlib.pyplot as plt
# import tol_colors as tc

from GaPFlow.models.viscosity import piezoviscosity
from GaPFlow.models.pressure import rho_of_p_dh


config = """
options:
    output: data/journal
    write_freq: 1000
    silent: False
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
    hmin: 1.
    hmax: 2.
    U: 1.
    V: 0.
numerics:
    solver: implicit
    dt: 1.0
    tol: 1e-3
    max_it: 10000

properties:
    EOS: DH
    rho0: 1.
    P0: 0.001 # the pressure unit is viscosity * velocity / hmin # Here we set this value to 1. as anb example, but we will update later to give physically more meaningful values.
    C1: 345423.1433506045  # Which is the classical valye 3.5e10 / the classical P0 value of 101325
    C2: 1.23
    shear: 1. # This together with the velocity determines the pressure unit
    bulk: 0.0
    piezo:
      name: Roelands
      mu_inf: 6.315e-05
      pR: 100000000.0
      zR: 0.51
implicit_solver:
    linear_solver: direct
    newton_relax: 0.5
    p_init: 1.
    equations:
        cavitation: True
    max_iter: 100
    stabilization:
        upg: true
        upg_factor: 1.0
"""


from GaPFlow.models.continuum_wall_stress import NewtonianParabolicFlowFluidGap, SlipGap, SlipLengthSlip






viscosity = 1.
P0 = 1.

fig, [ax1, ax2, ax3] = plt.subplots(3, 1 , sharex=True, sharey=False, figsize=np.array((7, 12)) * 0.9)
U =1

for pR in [0.1, 0.5]:

    # gap = SlipGap(fluidgap,
    #               SlipLengthSlip(0.0001, viscosity=viscosity),  # Reference has slip only on the top
    #               SlipLengthSlip(Ls, viscosity=viscosity))
    _config = build_config(config, **{'properties.shear': viscosity,
                                      'properties.p0': P0,
                                      'properties.piezo.p_ref': pR,
                                      'properties.piezo.mu_inf': viscosity * 0.5,
                                      'geometry.U': U,
    'grid.xE': ['D', 'N', 'N'],
    'grid.xW': ['D', 'N', 'N'],
    'grid.xE_P': 0,
    'grid.xW_P': 0.01,
                                      })

    with io.StringIO(_config) as ymlfile:
        inp = read_yaml_input(ymlfile)

    problem = Problem(options=inp['options'],
                       grid=inp['grid'],
                       numerics=inp['numerics'],
                       prop=inp['properties'],
                       geo=inp['geometry'],
                       fem_solver=inp['fem_solver'],
                       energy_spec=inp['energy_spec'],
                       # custom_models=dict(wall_stress=gap),
                      )

    # problem.viscosity.

    fluidgap = NewtonianParabolicFlowFluidGap(eta_of_p=lambda p : piezoviscosity(p, problem.prop['shear'], problem.prop['piezo']),
                                              rho_of_p=lambda p : rho_of_p_dh(p, **{k: problem.prop[k] for k in ['rho_ref', 'P0', 'C1', 'C2']}),
                                              solver_options=dict(verbose=False))
    problem.custom_models = dict(wall_stress=fluidgap)
    problem.run()

    # %%

    ref_problem = Problem.from_string(build_config(_config, ))
    ref_problem.run()


    ax1.plot(ref_problem.pressure.pressure[1:-1, 1], '-k', )

    ax1.plot(problem.pressure.pressure[1:-1, 1], '.', label=f'pR: {pR}')


    ax2.plot(ref_problem.q[0][1:-1, 1], '-k', )

    ax2.plot(problem.q[0][1:-1, 1], '.', label=f'U: {U}')



    ax3.plot(ref_problem.viscosity.eta[1:-1, 1], '-k', )

    ax3.plot(fluidgap.eta_of_p(problem.pressure.pressure[1:-1, 1]), '.', label=f'U: {U}')


ax1.legend()
ax1.set_xlabel("x")
ax1.set_ylabel("pressure")

ax1.legend()
ax1.set_xlabel("x")



fig.show()

# %%
fig, ax = plt.subplots()
p = np.linspace(0, 15)
ax.plot(p, piezoviscosity(p, problem.prop['shear'], problem.prop['piezo']))
# ax.plot(p, piezoviscosity(p, 1., dict(mu_inf=1.e-2, p_ref=0.05, z=0.68, name="Roelands")))

fig.show()