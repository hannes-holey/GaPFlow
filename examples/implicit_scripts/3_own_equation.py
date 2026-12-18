"""Own equation: transport of a concentration c in a flat gap, without an input file.

    d/dt(h c) + d/dx(h c U_m) = 0,    U_m = (U_bot + U_top) / 2

The solver holds only this equation: the new DOF `c` with its residual `tracer` and two own terms. The advection
term takes the velocity U_m from a model, linked by its name like a field. The same terms can be added to any other
solver, e.g. the one of `1_hans.py`.
"""
import matplotlib.pyplot as plt

from GaPFlow import FEMSolver
from GaPFlow.parallel import DomainDecomposition
from GaPFlow.solver_implicit.terms import Dof, term

domain = DomainDecomposition(Nx=200, Ny=1, Lx=0.02, Ly=1., periodic=(False, True))
solver = FEMSolver(domain, options={'R_norm_tol': 1e-10, 'max_iter': 10, 'print_progress': True})


# =============================================================================
# Terms: function and its derivatives w.r.t. the DOFs (and h, for elastic walls)
# =============================================================================

storage = term(
    name='tracer.storage', res='tracer', pde='d/dt(h c)', label='Storage',
    fun=lambda h, c, h_prev, c_prev, dt: (h * c - h_prev * c_prev) / dt,
    der={'c': lambda h, dt: h / dt,
         'h': lambda c, dt: c / dt})

# integrated by parts: test function dN/dx, the solver adds the boundary flux
advection = term(
    name='tracer.advection_x', res='tracer', pde='d/dx(h c U_m)', label='Advection',
    test_deriv='x', ibp=True,
    fun=lambda h, c, U_m: -h * c * U_m,
    der={'c': lambda h, U_m: -h * U_m,
         'h': lambda c, U_m: -c * U_m})

solver.equations.add_dof(Dof('c', grid='Q1', res='tracer'))
solver.equations.add_term(storage)
solver.equations.add_term(advection)
solver.equations.describe()


# =============================================================================
# Model, fields, boundary conditions, initial condition
# =============================================================================


def U_m(U_bot, U_top):
    return (U_bot + U_top) / 2


solver.models.set_custom_function('U_m', U_m)

fields = solver.fields
fields.add_field('h', 1e-5)
fields.add_field('U_bot', 1.)
fields.add_field('U_top', 0.)
fields.add_field('dt', 1e-3)

solver.bcs.set('c', 'W', 'D', 1.)  # inflow
solver.bcs.set('c', 'E', 'N', 0.)  # outflow
fields.set_field('c', 0.)


# =============================================================================
# Run
# =============================================================================

solver.link()
solver.models.describe()

x = fields.get_field('x_physical')
fig, ax = plt.subplots(figsize=(6, 3.5))
for n in range(1, 41):
    solver.advance()
    if n % 10 == 0:
        ax.plot(x * 1e3, fields.get_field('c'), label=f't = {solver.t * 1e3:.0f} ms')
ax.set_xlabel('x [mm]')
ax.set_ylabel('concentration c')
ax.legend()
plt.show()
