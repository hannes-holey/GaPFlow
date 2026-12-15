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
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

# flake8: noqa: W503
"""Taylor-Hood Q2Q1 FEM Solver.

Wires GridIndexManager, QuadFieldManager, Assembly, and linear solver into a
Newton iteration loop.
"""

import time
from functools import cached_property
from typing import Callable, List, Optional, Tuple, Union, TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from ..parallel import MPI
from .elements import TaylorHoodQ2Q1
from .grid_index import GridIndexManager
from .model_registry import ModelRegistry
from .quad_fields import QuadFieldManager
from .assembly import Assembly
from .callbacks import CallbackContext, CallbackList
from .fieldspec import FieldSpec, VAR_GRID, RES_GRID
from .scipy_system import ScipySystem

from ..bc import (GhostUpdater, BoundarySpec, BND_IDX, sample_bc_spec,
                  translate_bc_rho_to_p, resolve_pressure_bcs)
from ..implicit_setup import add_standard_fields, set_standard_models
from ..models.pressure import eos_rho
from .solution_guards import clamp_solution
from .terms import get_active_terms
from .scaling import build_scaling, build_scaling_from_blocks
from . import checkpoint
from ..logging import get_logger

logger = get_logger("gapflow.run")

if TYPE_CHECKING:
    from ..problem import Problem

NDArray = npt.NDArray[np.floating]


class ImplicitSolver:
    """FEM Solver for 2D Taylor-Hood Q2Q1 problems.

    Parameters
    ----------
    fem_spec : dict
        fem_solver config block from the Problem.
    problem : Problem
        Problem instance.
    """

    def __init__(self, fem_spec: dict, problem: "Problem") -> None:

        self.fem_spec = fem_spec
        self.problem = problem
        self.R_norm_history: List[List[float]] = []
        self.rank = problem.decomp.rank
        self.models = ModelRegistry()
        self.callbacks = CallbackList()
        self.models.callbacks = self.callbacks
        self.elastic_Green = None

        self._build_variable_and_residual_lists()

        if self.cavitation and 'rho_l' not in problem.prop:
            problem.prop['rho_l'] = float(eos_rho(problem.prop['p_cav'], problem.prop))

        self.elements = TaylorHoodQ2Q1(problem.grid['dx'], problem.grid['dy'])
        self.grid_idx = GridIndexManager(problem.decomp, self)

        self._get_active_terms()
        self._init_quad_mgr()

    def _build_variable_and_residual_lists(self) -> None:
        """Check active equations and build lists."""

        p = self.problem
        if p.fem_solver['equations']['energy']:
            raise NotImplementedError("the energy equation is currently not supported by the implicit solver")
        self.cavitation = p.fem_solver['equations']['cavitation']
        self.oss = p.fem_solver['stabilization']['oss']
        self.reynolds = p.fem_solver['equations']['reynolds']

        if self.reynolds:
            self.variables = ['p']
            self.residuals = ['mass']
        else:
            self.variables = ['jx', 'jy', 'p']
            self.residuals = ['mom_x', 'mom_y', 'mass']

        self.add_fields = []

        if self.cavitation:
            self.variables.append('theta')
            self.residuals.append('compl')
            self.add_fields.append('theta')
        if self.cavitation and self.oss and not self.reynolds:
            self.variables.append('xi')
            self.residuals.append('oss_proj')
            self.add_fields.append('xi')

        self.var_specs = [FieldSpec(name=v, grid=VAR_GRID[v], idx=i)
                          for i, v in enumerate(self.variables)]
        self.res_specs = [FieldSpec(name=r, grid=RES_GRID[r], idx=i)
                          for i, r in enumerate(self.residuals)]

        nb_inner = {
            'P1': np.prod(p.decomp.nb_subdomain_grid_pts),
            'P2': np.prod(p.decomp.nb_subdomain_grid_pts_P2),
        }
        self.res_size = sum(nb_inner[spec.grid] for spec in self.res_specs)

    # =========================================================================
    # Boundary conditions
    # =========================================================================

    def _apply_bc_callbacks(self, var_name, bc_type):
        """Override bc_type/bc_functions at boundaries with a registered
        problem.set_bc_function callback."""
        callbacks = self.problem._bc_callbacks.get(var_name, {})
        bc_type = list(bc_type)
        bc_functions = [None] * 4
        for bnd, fn in callbacks.items():
            idx = BND_IDX[bnd]
            bc_type[idx] = 'F'
            bc_functions[idx] = fn
        return bc_type, bc_functions

    def build_boundary_conditions(self):
        """Build the list of BoundarySpec objects for BC application.
        Note: bc_spec needs to be sampled in the same order as variables."""

        resolve_pressure_bcs(self.problem.grid, self.problem.prop, problem=self.problem)
        specs = []
        no_fun = [None] * 4

        if 'jx' in self.variables:
            field = self.quad_mgr.nodal_fields['jx']
            jx_bc_type, jx_bc_vals = sample_bc_spec(self.problem.grid, 1)
            jx_bc_type, jx_bc_fun = self._apply_bc_callbacks('jx', jx_bc_type)
            specs.append(BoundarySpec(field, 'P2', jx_bc_type,
                                      jx_bc_vals, jx_bc_fun, self.problem.decomp))

        if 'jy' in self.variables:
            field = self.quad_mgr.nodal_fields['jy']
            jy_bc_type, jy_bc_vals = sample_bc_spec(self.problem.grid, 2)
            jy_bc_type, jy_bc_fun = self._apply_bc_callbacks('jy', jy_bc_type)
            specs.append(BoundarySpec(field, 'P2', jy_bc_type,
                                      jy_bc_vals, jy_bc_fun, self.problem.decomp))

        field = self.quad_mgr.nodal_fields['p']
        rho_bc_type, rho_bc_vals = sample_bc_spec(self.problem.grid, 0)
        p_bc_vals = translate_bc_rho_to_p(rho_bc_type, rho_bc_vals, self.problem)
        rho_bc_type, rho_bc_fun = self._apply_bc_callbacks('rho', rho_bc_type)
        specs.append(BoundarySpec(field, 'P1', rho_bc_type,
                                  p_bc_vals, rho_bc_fun, self.problem.decomp))

        if self.cavitation:
            field = self.quad_mgr.nodal_fields['theta']
            specs.append(BoundarySpec(field, 'P1', rho_bc_type,
                                      [0, 0, 0, 0], no_fun, self.problem.decomp))

        if self.cavitation and self.oss and not self.reynolds:
            field = self.quad_mgr.nodal_fields['xi']
            specs.append(BoundarySpec(field, 'P1', ['D', 'D', 'D', 'D'],
                                      [0, 0, 0, 0], no_fun, self.problem.decomp))

        self.ghost_updater = GhostUpdater(
            decomp=self.problem.decomp,
            problem=self.problem,
            specs=specs
        )

        self.bc_specs = specs

    # =========================================================================
    # Initialisation
    # =========================================================================

    @property
    def _res_slices(self):
        return self.assembly._res_slices

    @property
    def _sol_slices(self):
        return self.assembly._sol_slices

    @property
    def nb_sol(self):
        return len(self.variables)

    def _get_active_terms(self) -> None:
        self.terms = get_active_terms(self.fem_spec)

    def _init_quad_mgr(self) -> None:
        self.quad_mgr = QuadFieldManager(
            problem=self.problem,
            cavitation=self.cavitation,
            variables=self.variables,
            add_fields=self.add_fields,
            elements=self.elements,
            decomp=self.problem.decomp,
            terms=self.terms,
            models=self.models,
        )
        self.fields = self.quad_mgr

    def _link_models(self) -> None:
        self.models.link(self.quad_mgr.quad_field_keys)

    def _build_assembly(self) -> None:
        self.assembly = Assembly(
            grid_idx=self.grid_idx,
            element=self.elements,
            var_specs=self.var_specs,
            res_specs=self.res_specs,
            terms=self.terms,
        )

    def _build_jit_functions(self) -> None:
        p = self.problem
        p.pressure.build_grad()
        p.wall_stress_xz.build_grad()
        p.wall_stress_yz.build_grad()

    def _build_terms(self) -> None:
        def make_getter(name):
            return lambda: self.quad_mgr.get_quad_sq(name)

        ctx = {name: make_getter(name) for name in self.quad_mgr.quad_field_keys}
        for term in self.terms:
            term.build(ctx)

    def _init_linear_solver(self) -> None:
        petsc_info = self.assembly.get_petsc_info(res_size=self.res_size)
        solver_type = self.problem.fem_solver['linear_solver']
        backend = self.problem.fem_solver['linear_backend']

        try:
            from .. import HAS_PETSC
        except ImportError:
            HAS_PETSC = False

        if backend == 'petsc' and not HAS_PETSC:
            raise RuntimeError("linear_backend 'petsc' requested, but petsc4py is not installed.")
        use_petsc = HAS_PETSC if backend == 'auto' else backend == 'petsc'

        if use_petsc:
            from .petsc_system import PETScSystem
            self.linear_solver = PETScSystem(petsc_info,
                                             solver_type=solver_type,
                                             print_mumps_diagnostics=self.problem.fem_solver.get(
                                                 'print_mumps_diagnostics', False))
        else:
            if MPI.COMM_WORLD.size > 1:
                raise RuntimeError(
                    "PETSc required for parallel execution (the SciPy linear_backend is serial only).")
            self.linear_solver = ScipySystem(petsc_info,
                                             solver_type=solver_type,
                                             assembly=self.assembly)

        self.scaling = build_scaling(
            self.problem, False, self.variables, self.assembly,
            cavitation=self.cavitation)

    # =========================================================================
    # Quadrature field update
    # =========================================================================

    def update_quad(self) -> dict:
        """Update models and quadrature fields for the current solution guess."""
        self.quad_mgr.sync_to_problem()
        self.quad_mgr.update_quad_fields()
        return self.quad_mgr.collect_quad_fields()

    def update_prev_quad(self) -> None:
        """Update 'previous' quadrature fields for time-dependent terms."""
        self.quad_mgr.store_prev_values()

    # =========================================================================
    # Newton scatter / gather
    # =========================================================================

    def get_q_nodal(self) -> NDArray:
        """Gather inner nodal values into a flat solution vector."""
        q = np.zeros(self.res_size)
        for var in self.variables:
            q[self._sol_slices[var]] = self.quad_mgr.get_nodal_sol_val(var)
        return q

    def update_q_nodal(self, q: NDArray) -> None:
        """Scatter flat solution vector back to nodal fields and update ghosts."""
        for var in self.variables:
            self.quad_mgr.set_nodal_sol_val(var, q[self._sol_slices[var]])
        self.ghost_updater.update()

    # =========================================================================
    # Assembly
    # =========================================================================

    def get_M(self, qf: dict = None) -> NDArray:
        """Assemble Jacobian COO values."""
        if qf is None:
            qf = self.quad_mgr.collect_quad_fields()
        return self.assembly.assemble_matrix(qf)

    def get_M_dense(self) -> NDArray:
        """Debug/test helper: assemble Jacobian as a dense (res_size, res_size) matrix in block ordering."""
        coo = self.get_M()
        n_nnz = len(coo)
        block_rows = np.empty(n_nnz, dtype=np.int64)
        block_cols = np.empty(n_nnz, dtype=np.int64)

        for (res, var), block in self.assembly.block_order.items():
            s = block['nnz_idx_start']
            n = block['nb_nnz']
            row_off = self.assembly._res_slices[res].start
            col_off = self.assembly._sol_slices[var].start
            block_rows[s:s + n] = row_off + self.assembly.nnz_local_to[s:s + n]
            block_cols[s:s + n] = col_off + self.assembly.nnz_local_from[s:s + n]

        M = np.zeros((self.res_size, self.res_size), dtype=np.float64)
        np.add.at(M, (block_rows, block_cols), coo)
        return M

    def get_R_(self, qf: dict = None) -> NDArray:
        """Assemble residual vector."""
        if qf is None:
            qf = self.quad_mgr.collect_quad_fields()
        return self.assembly.assemble_rhs(qf)

    # =========================================================================
    # Solver step
    # =========================================================================

    def update_quad_and_assemble(self) -> Tuple[NDArray, NDArray]:
        """Update models, quadrature fields, and assemble M and R."""
        qf = self.update_quad()
        M = self.get_M(qf)
        R = self.get_R_(qf).copy()
        return M, R

    def get_R(self, q_guess: NDArray) -> float:
        """Compute the local residual vector for a given solution guess."""
        self.update_q_nodal(q_guess)
        qf = self.update_quad()
        R = self.get_R_(qf).copy()
        return R

    def get_R_norm_global(self, R: NDArray) -> float:
        """Compute the L2 norm of the global residual vector."""
        p = self.problem
        comm = p.decomp._mpi_comm
        R_norm_local_sq = float(np.linalg.norm(R) ** 2)
        R_norm_global_sq = comm.allreduce(R_norm_local_sq, op=MPI.SUM)
        R_norm_global = float(np.sqrt(R_norm_global_sq))
        return R_norm_global

    # =========================================================================
    # Output helpers
    # =========================================================================

    def update_gp_models(self) -> None:
        """GP training and active learning, once per time step on the previous converged
        solution. Rebuilds the JIT functions of retrained models, since they capture the
        GP state at build time."""
        p = self.problem
        retrained = False
        for model in (p.pressure, p.wall_stress_xz, p.wall_stress_yz):
            if model.is_gp_model:
                gp_before = model.gp
                model.update(residuals=p.residual_buffer, predictor=True)
                if model.gp is not gp_before:
                    model.build_grad()
                    retrained = True
        if retrained:
            for key in self.models.models:
                self.models.recompile_custom_function(key)

    def update_output_fields(self) -> None:
        """Update gap height and stress models to ensure output fields are up to date before writing."""
        p = self.problem
        self._update_topography()
        self.quad_mgr.sync_to_problem()
        p.pressure.update(residuals=p.residual_buffer)
        if 'jx' in self.variables:
            p.wall_stress_xz.update(residuals=p.residual_buffer)
        if 'jy' in self.variables:
            p.wall_stress_yz.update(residuals=p.residual_buffer)
        if hasattr(p, 'bulk_stress') and 'jx' in self.variables and 'jy' in self.variables:
            p.bulk_stress.update()

    def init_topography(self) -> None:
        """Set the undeformed gap height in `problem.topo`, before the models are initialized."""
        self._set_topography(self._undeformed_height())

    def _undeformed_height(self) -> NDArray:
        return self.fields.get_field('h_init', padded=True) + self.fields.get_field('h_rigid', padded=True)

    def _update_topography(self) -> None:
        """Copy gap height and deformation to `problem.topo`."""
        h = self.fields.get_field('h', padded=True)
        if self.problem.topo.elastic:
            self.problem.topo.deformation = h - self._undeformed_height()
        self._set_topography(h)

    def _set_topography(self, h: NDArray) -> None:
        """Set the gap height if it has changed, otherwise the given slopes are kept."""
        topo = self.problem.topo
        changed = not np.array_equal(h[1:-1, 1:-1], topo.h[1:-1, 1:-1])
        if self.problem.decomp._mpi_comm.allreduce(changed, op=MPI.LOR):
            topo.h = h

    # =========================================================================
    # Callbacks and elastic Jacobian
    # =========================================================================

    def add_callback(self, fn: Callable, stage: Union[str, List[str]], name: Optional[str] = None) -> None:
        """Call `fn(ctx)` at fixed stages of every time step, on all ranks.

        Parameters
        ----------
        fn : Callable
            Function of a `CallbackContext` (`stage`, `it`, `step`, `t`, `dt`, `alpha`, `fields`). An object with
            methods `get_state() -> dict` and `set_state(dict)` is saved in checkpoints; the state of rank 0 is used,
            possible values: numbers, strings, arrays, lists of numbers and dicts of these.
        stage : str or list of str
            'pre_run': once, after the initial condition is set and before the first evaluation of the models
            'step_start': before the models with `update='step'`
            'iteration_start': before the models are evaluated
            'iteration_end': after the Newton update
            'step_end': after the last iteration
        name : str, optional
            Name in checkpoints and in `models.describe()`, by default the name of the function or class.
        """
        self.callbacks.add(fn, stage, name)

    def run_callbacks(self, stage: str, it: int = 0) -> None:
        p = self.problem
        dt = p.numerics['dt']
        running = stage != 'pre_run'
        self.callbacks.run(CallbackContext(
            stage=stage, it=it, step=p.step + running, t=p.simtime + running * dt, dt=dt,
            alpha=self.alpha, fields=self.fields))

    def set_elastic_Green(self, G3: NDArray, wrt: str = 'p') -> None:
        """Add the derivative of the gap height with respect to the pressure to the Jacobian (EINM).

        Parameters
        ----------
        G3 : NDArray
            Change of `h` around a node with unit pressure, shape (3, 3), see `make_elastic_deformation`.
        wrt : str, optional
            Pressure that deforms the gap: the DOF `p` or a model, whose derivative `d{wrt}_dp` is then included.
        """
        self.elastic_Green = (G3, None if wrt == 'p' else f'd{wrt}_dp')
        self.models.elastic_wrt = wrt

    # =========================================================================
    # Pre-run setup
    # =========================================================================

    def pre_run(self) -> None:
        """Initialize assembly, jit functions, and solver. Load initial state and
        update quadrature fields. Fetch solver parameters."""

        p = self.problem

        self.tol = p.fem_solver['R_norm_tol']
        self.alpha = p.fem_solver['newton_relax']
        self.max_iter = p.fem_solver['max_iter']

        add_standard_fields(p, self.quad_mgr)
        set_standard_models(p, self)
        green, dwrt_dp = self.elastic_Green or (None, None)
        self.quad_mgr.init_quad_fields(extra_keys=[dwrt_dp] if dwrt_dp else [])
        self._link_models()
        self._build_assembly()
        self._build_jit_functions()

        self.build_boundary_conditions()
        self._build_terms()
        self.assembly.build_assembly_templates()
        if green is not None:
            self.assembly.build_elastic_templates(green, dwrt_dp)
        self._init_linear_solver()

        self.quad_mgr.sync_from_problem_q()

        self.run_callbacks('pre_run')
        self.quad_mgr.init_models()
        self.update_prev_quad()
        self.update_output_fields()

        self.time_inner = 0.0
        self.inner_iterations = 0

    # =========================================================================
    # Time step
    # =========================================================================

    def check_residual(self, R: NDArray, it: int) -> float:
        """Check residual norm and return True if converged."""
        R_norm = self.get_R_norm_global(R)
        if self.rank == 0:
            self.R_norm_history[-1].append(R_norm)
        if R_norm < self.tol and it > 0:
            return True
        return False

    def post_solve(self, q: NDArray, dq: NDArray) -> None:
        """Post-process obtained solution update: Newton step and cavitation clamping."""
        q = q + self.alpha * dq
        q = clamp_solution(q, self)
        return q

    def wrap_up_timestep(self, it: int, tic: float) -> None:
        """Wrap up the finished timstep."""

        toc = time.time()
        self.time_inner = toc - tic
        self.inner_iterations = it + 1

    def update(self) -> None:
        """Perform one time step with Newton iteration."""

        p = self.problem
        tic = time.time()

        self.quad_mgr.set_field('dt', p.numerics['dt'])
        self.update_prev_quad()
        self.update_gp_models()
        self.run_callbacks('step_start')
        self.quad_mgr.update_step_models()
        q = self.get_q_nodal().copy()

        if self.rank == 0:
            self.R_norm_history.append([])

        # Inner Newton loop
        for it in range(self.max_iter):

            self.run_callbacks('iteration_start', it)
            M, R = self.update_quad_and_assemble()
            if self.check_residual(R, it):
                break
            dq, M_scaled = self.solve_linear_system(M, R, it)
            q = self.post_solve(q, dq)
            self.update_q_nodal(q)
            self.run_callbacks('iteration_end', it)

        self.wrap_up_timestep(it, tic)
        self.update_output_fields()
        self.run_callbacks('step_end', it)
        p._post_update()

    def solve_linear_system(self, M: NDArray, R: NDArray, it: int = 0) -> tuple:
        """Scale the system, solve for dq, and unscale. Returns M_scaled for debugging.

        Returns
        -------
        dq : ndarray
            Unscaled Newton update.
        M_scaled : ndarray
            The matrix passed to the linear solver (M itself if scaling is off).
        """
        fem_solver = self.problem.fem_solver
        if fem_solver['scaling']:
            scale_interval = fem_solver['scaling_update_interval']
            step = self.problem.step
            if (it == 0
                    and (step == 0 or step % scale_interval == 0)):
                self.scaling = build_scaling_from_blocks(
                    M, self.variables, self.residuals, self.assembly,
                    n_iter=fem_solver['scaling_ruiz_iter'])
            M_scaled, R_scaled = self.scaling.scale_system(M, R)
            self.linear_solver.assemble(M_scaled, R_scaled)
            dq = self.scaling.unscale_solution(self.linear_solver.solve())
        else:
            M_scaled = M
            self.linear_solver.assemble(M, R)
            dq = self.linear_solver.solve()

        return dq, M_scaled

    # =========================================================================
    # Checkpointing (warm restart)
    # =========================================================================

    def save_state(self, path: str, problem_state: Optional[dict] = None) -> None:
        """Save a checkpoint of the solver, see `checkpoint.py`. Used by `Problem.save_state`."""
        checkpoint.save_state(self, path, problem_state)

    def load_state(self, path: str) -> dict:
        """Restore a checkpoint into the initialized solver and return `problem_state`. Used by `Problem.load_state`."""
        return checkpoint.load_state(self, path)

    # =========================================================================
    # Status / diagnostics
    # =========================================================================

    def print_status_header(self) -> None:
        p = self.problem
        if p.options.get('print_progress') and p.decomp.rank == 0:
            logger.info(78 * '-')
            logger.info(f"{'Step':<6s} {'Timestep':<12s} {'Time':<12s} "
                        f"{'Iter':<6s} {'Conv. Time':<12s} {'Residual':<12s} {'|R| Newton':<14s}")
            logger.info(78 * '-')
        self.print_status()
        if p.options.get('save_output'):
            p.write()

    def print_status(self) -> None:
        """
        Log the current status line, if enabled.
        """
        p = self.problem
        if p.options.get('print_progress') and p.decomp.rank == 0:
            history = self.R_norm_history
            R_newton = history[-1][-1] if history and history[-1] else float('nan')
            logger.info(f"{p.step:<6d} {p.dt:<12.4e} {p.simtime:<12.4e} "
                        f"{self.inner_iterations:<6d} "
                        f"{self.time_inner:<12.4e} {p.residual:<12.4e} {R_newton:<14.4e}")

    def status_record(self) -> dict:
        """
        Scalar values recorded to history.csv for the current step.
        """
        p = self.problem
        history = self.R_norm_history
        R_newton = history[-1][-1] if history and history[-1] else float('nan')
        return {
            "step": p.step,
            "dt": p.dt,
            "time": p.simtime,
            "inner_iterations": self.inner_iterations,
            "time_inner": self.time_inner,
            "residual": p.residual,
            "R_newton": R_newton,
        }

    def physical_record(self) -> dict:
        """
        Physical quantities recorded to history.csv for the current step: the maximum sound
        velocity and domain integrals, globally reduced across MPI ranks. Integrated at the quadrature points with weights
        w_q * sum_i N_i(x_q) * dx * dy, where the sum runs over the inner P1 corner nodes
        of each square (partition of unity). Every node is inner on exactly one rank, so
        squares shared with neighbouring ranks or with periodic images are counted once.
        """
        p = self.problem
        qm = self.quad_mgr
        qm.update_quad_fields()
        q = qm.get_quad_sq

        rho, h = q('rho'), q('h')
        one_minus_theta = 1. - q('theta') if 'theta' in qm.quad_fields else 1.
        rho_mass = q('rho_eff') if 'rho_eff' in qm.quad_fields else rho

        integrands = {
            "mass": rho_mass * one_minus_theta * h,
            "load": q('p'),
        }
        if 'jx' in qm.quad_fields:
            jx, jy = q('jx'), q('jy')
            integrands["ekin"] = h * one_minus_theta * (jx**2 + jy**2) / rho / 2.

        for d in ('x', 'y') if p.grid['Ny'] > 1 else ('x',):
            if f'delta_tau_{d}z' in qm.quad_fields:
                tau_bot = self.models.evaluate(f'tau_{d}z_bot', 'quad')[f'tau_{d}z_bot']
                integrands[f'friction_{d}_bot'] = tau_bot
                integrands[f'friction_{d}_top'] = q(f'delta_tau_{d}z') + tau_bot

        w = self._integration_weights
        comm = p.decomp._mpi_comm
        record = {k: comm.allreduce(float(np.sum(v * w)), op=MPI.SUM) for k, v in integrands.items()}
        record["vsound"] = comm.allreduce(float(p.pressure.v_sound), op=MPI.MAX)
        return record

    @cached_property
    def _integration_weights(self) -> NDArray:
        """Quadrature weights for domain integrals, shape (nb_sq, nb_quad_sq)."""
        inner = (self.grid_idx.sq_TO_inner_P1 >= 0).astype(float)
        weights = self.elements.Quadrature.weights
        dA = self.problem.grid['dx'] * self.problem.grid['dy']
        return inner @ self.elements.Q1.N.T * weights[None, :] * dA
