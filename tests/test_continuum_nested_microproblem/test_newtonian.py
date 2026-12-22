import numpy as np
import pytest

from GaPFlow import FEMSolver
from GaPFlow.parallel import DomainDecomposition
from GaPFlow.solver_implicit.physics.term_lib import HANS, HANS_WALL_STRESS
from GaPFlow.models.continuum_wall_stress_nested.fluidgap import (
    NewtonianParabolicFlowFluidGap,
    NewtonianRheology,
)

FIELDS = ('p', 'jx')


def rho(p):
    return 850. * (5.9e8 + 1.34 * p) / (5.9e8 + p)


def eta(_p):
    return 0.039


def _run(case):
    domain = DomainDecomposition(Nx=100, Ny=1, Lx=0.02, Ly=1., periodic=(False, True))
    solver = FEMSolver(domain, options={'R_norm_tol': 1e-8, 'max_iter': 20, 'print_progress': False})
    solver.equations.add(HANS)
    solver.equations.add(HANS_WALL_STRESS)

    fields = solver.fields
    x = fields.get_field('x_physical')
    fields.add_field('h', 2e-5 - 1e-5 * x / 0.02)
    fields.add_field('U_bot', 1.)
    fields.add_field('U_top', 0.)
    fields.add_field('V_bot', 0.)
    fields.add_field('V_top', 0.)
    fields.add_field('dt', 1.)

    models = solver.models
    models.set_custom_function('rho', rho)

    if case == 'plugin':
        gap = NewtonianParabolicFlowFluidGap(rheology=NewtonianRheology(rho_of_p=rho, mu=eta))
        gap.register_custom_functions(models, theta=0.)
    else:
        def delta_tau_xz(p, jx, h, U_bot, U_top):
            return 12. * eta(0) * ((U_bot + U_top) / 2. - jx / rho(p)) / h

        def delta_tau_yz(p, jy, h, V_bot, V_top):
            return 12. * eta(0) * ((V_bot + V_top) / 2. - jy / rho(p)) / h

        models.set_custom_function('delta_tau_xz', delta_tau_xz)
        models.set_custom_function('delta_tau_yz', delta_tau_yz)

    for side in ('W', 'E'):
        solver.bcs.set('p', side, 'D', 1e5)
        solver.bcs.set('jx', side, 'N', 0.)
        solver.bcs.set('jy', side, 'N', 0.)
    for dof, value in (('p', 1e5), ('jx', 0.), ('jy', 0.)):
        fields.set_field(dof, value)

    solver.link()
    for _ in range(3):
        solver.advance()

    return {key: np.array(fields.get_field(key, grid='Q1')) for key in FIELDS}


@pytest.fixture(scope='module')
def plugin_vs_ref():
    return _run('plugin'), _run('ref')


@pytest.mark.parametrize('field', FIELDS)
def test_plugin_matches_ref(plugin_vs_ref, field):
    plugin, ref = plugin_vs_ref
    np.testing.assert_allclose(
        plugin[field], ref[field], rtol=1e-6,
        err_msg=f"Plugin and reference disagree on field '{field}'"
    )
