#
# Copyright 2026 Christoph Huber
#
# ### MIT License
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
"""Output of a `Problem` with the implicit solver: copies the solution into the fields of the problem, and collects the
values for the screen and the history file."""
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from .logging import get_logger
from .parallel import MPI

if TYPE_CHECKING:
    from .models.stress import WallStress
    from .problem import Problem

logger = get_logger("gapflow.run")

NDArray = npt.NDArray[np.floating]


# -----------------------------------------------------------------------------
# Fields
# -----------------------------------------------------------------------------

def update_fields(problem: "Problem") -> None:
    """Copy the solution, pressure, gap height and stresses into the fields of the problem."""
    solver = problem.fem_solver
    fields, variables = solver.fields, solver.variables

    _update_topography(problem)
    for i, name in enumerate(problem.solution_keys):  # zero for DOFs that were removed after loading
        problem.q[i] = fields.get(name, 'node') if name == 'rho' or name in variables else 0.
    if 'p' in variables:
        problem.pressure.pressure[:] = fields.get('p_zz', 'node')
    if problem.pressure.is_gp_model:
        problem.pressure.update(residuals=problem.residual_buffer)
    if problem.is_anisotropic:
        for stress in (problem.lateral_stress_xx, problem.lateral_stress_yy):
            stress.update(residuals=problem.residual_buffer)

    if {'jx', 'jy'} <= set(variables) & set(problem.solution_keys):
        for stress in (problem.wall_stress_xz, problem.wall_stress_yz):
            stress.update(residuals=problem.residual_buffer)
            if not stress.is_gp_model:
                _set_wall_stress(problem, stress)
        problem.bulk_stress.update()


def _set_wall_stress(problem: "Problem", stress: "WallStress") -> None:
    """Copy the shear stresses at both walls from the models, if they exist."""
    solver = problem.fem_solver
    tau_bot, delta_tau = f'tau_{stress.name}_bot', f'delta_tau_{stress.name}'
    if {tau_bot, delta_tau} <= set(solver.models.models):
        stress.set_walls(solver.fields.get(tau_bot, 'node'), solver.fields.get(delta_tau, 'node'))


def undeformed_height(problem: "Problem") -> NDArray:
    fields = problem.fem_solver.fields
    return fields.get_field('h_init', padded=True) + fields.get_field('h_rigid', padded=True)


def _update_topography(problem: "Problem") -> None:
    h = problem.fem_solver.fields.get_field('h', padded=True)
    if problem.topo.elastic:
        problem.topo.deformation = h - undeformed_height(problem)
    set_topography(problem, h)


def set_topography(problem: "Problem", h: NDArray) -> None:
    """Set the gap height if it has changed, otherwise the given slopes are kept."""
    topo = problem.topo
    changed = not np.array_equal(h[1:-1, 1:-1], topo.h[1:-1, 1:-1])
    if problem.decomp.comm.allreduce(changed, op=MPI.LOR):
        topo.h = h


# -----------------------------------------------------------------------------
# Screen and history file
# -----------------------------------------------------------------------------

def print_status_header(problem: "Problem") -> None:
    if problem.options.get('print_progress') and problem.decomp.rank == 0:
        logger.info(78 * '-')
        logger.info(f"{'Step':<6s} {'Timestep':<12s} {'Time':<12s} "
                    f"{'Iter':<6s} {'Conv. Time':<12s} {'Residual':<12s} {'|R| Newton':<14s}")
        logger.info(78 * '-')


def print_status(problem: "Problem") -> None:
    """
    Log the current status line, if enabled.
    """
    if problem.options.get('print_progress') and problem.decomp.rank == 0:
        status = problem.fem_solver.status()
        logger.info(f"{problem.step:<6d} {problem.dt:<12.4e} {problem.simtime:<12.4e} "
                    f"{status['iterations']:<6d} "
                    f"{status['walltime']:<12.4e} {problem.residual:<12.4e} {status['R_norm']:<14.4e}")


def status_record(problem: "Problem") -> dict:
    """
    Scalar values recorded to history.csv for the current step.
    """
    status = problem.fem_solver.status()
    return {
        "step": problem.step,
        "dt": problem.dt,
        "time": problem.simtime,
        "inner_iterations": status['iterations'],
        "time_inner": status['walltime'],
        "residual": problem.residual,
        "R_newton": status['R_norm'],
    }


def physical_record(problem: "Problem") -> dict:
    """
    Physical quantities recorded to history.csv for the current step: the maximum sound
    velocity and domain integrals, globally reduced across MPI ranks.
    """
    solver = problem.fem_solver
    fields = solver.fields
    fields.update_quad_fields()
    q = lambda name: fields.get(name, 'quad')

    rho, h = q('rho'), q('h')
    one_minus_theta = 1. - q('theta') if 'theta' in solver.variables else 1.
    rho_mass = q('rho_eff') if 'rho_eff' in fields.quad_fields else rho

    integrands = {
        "mass": rho_mass * one_minus_theta * h,
        "load": q('p_zz'),
    }
    if 'jx' in solver.variables:
        jx, jy = q('jx'), q('jy')
        integrands["ekin"] = h * one_minus_theta * (jx**2 + jy**2) / rho / 2.

    for d in ('x', 'y') if problem.grid['Ny'] > 1 else ('x',):
        if f'delta_tau_{d}z' in fields.quad_fields:
            tau_bot = q(f'tau_{d}z_bot')
            integrands[f'friction_{d}_bot'] = tau_bot
            integrands[f'friction_{d}_top'] = q(f'delta_tau_{d}z') + tau_bot

    record = {name: solver.integrate(values) for name, values in integrands.items()}
    record["vsound"] = problem.decomp.comm.allreduce(float(problem.v_sound), op=MPI.MAX)
    return record
