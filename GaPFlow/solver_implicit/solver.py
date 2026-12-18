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

from ..logging import get_logger
from ..parallel import MPI
from .elements import TaylorHoodQ2Q1
from .grid_index import GridIndexManager
from .model_registry import ModelRegistry
from .quad_fields import QuadFieldManager
from .assembly import Assembly
from .boundary import BoundaryConditions, BoundaryTerms
from .callbacks import CallbackContext, CallbackList
from .equations import Equations
from .scipy_system import ScipySystem

from .solution_guards import clamp_solution
from .terms import Term
from .scaling import build_scaling_from_blocks
from . import checkpoint

if TYPE_CHECKING:
    from ..parallel import DomainDecomposition

NDArray = npt.NDArray[np.floating]

logger = get_logger("gapflow.run")


class FEMSolver:
    """FEM Solver for 2D Taylor-Hood Q2Q1 problems.

    Set up `equations`, `fields`, `models`, `bcs` and the initial condition (`fields.set_field`), then call `link` once
    and `advance` for every time step.

    Parameters
    ----------
    domain : DomainDecomposition
        Grid, with `Q2=True`.
    options : dict, optional
        Settings as in the YAML section `implicit_solver`, see `OPTIONS` for names and defaults. Missing ones are added.
    """

    OPTIONS = {
        'R_norm_tol': 1e-6,
        'max_iter': 100,
        'newton_relax': 1.0,
        'linear_solver': 'direct',
        'linear_backend': 'auto',
        'print_mumps_diagnostics': False,
        'scaling': True,
        'scaling_update_interval': 100,
        'scaling_ruiz_iter': 10,
        'print_progress': False,
    }

    def __init__(self, domain: "DomainDecomposition", options: Optional[dict] = None) -> None:

        self.domain = domain
        self.options = {} if options is None else options
        for name, default in self.OPTIONS.items():
            self.options.setdefault(name, default)

        self.t = 0.
        self.step = 0
        self.R_norm_history: List[List[float]] = []
        self.converged = False
        self.inner_iterations = 0
        self.time_inner = 0.
        self.models = ModelRegistry()
        self.callbacks = CallbackList()
        self.models.callbacks = self.callbacks
        self.elastic_Green = None

        self.elements = TaylorHoodQ2Q1(domain.dx, domain.dy)
        self.fields = QuadFieldManager(self.elements, domain, self.models)
        self.equations = Equations(self.fields)
        self.bcs = BoundaryConditions(self.fields)
        self.grid_idx = GridIndexManager(domain)

    @property
    def variables(self) -> List[str]:
        return self.equations.variables

    @property
    def residuals(self) -> List[str]:
        return self.equations.residuals

    @property
    def terms(self) -> List[Term]:
        return self.equations.terms

    # =========================================================================
    # Initialisation
    # =========================================================================

    @property
    def _res_slices(self):
        return self.assembly._res_slices

    @property
    def _sol_slices(self):
        return self.assembly._sol_slices

    def _link_models(self) -> None:
        self.models.link(self.fields.quad_field_keys)

    def _build_assembly(self) -> None:
        self.assembly = Assembly(
            grid_idx=self.grid_idx,
            element=self.elements,
            dofs=self.equations.dofs,
            terms=self.terms,
        )
        self.res_size = self.assembly.res_size

    def _build_terms(self) -> None:
        def make_getter(name):
            return lambda: self.fields.get_quad_sq(name)

        ctx = {name: make_getter(name) for name in self.fields.quad_field_keys}
        for term in self.terms:
            term.build(ctx)

    def _init_linear_solver(self) -> None:
        petsc_info = self.assembly.get_petsc_info(res_size=self.res_size)
        solver_type = self.options['linear_solver']
        backend = self.options['linear_backend']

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
                                             print_mumps_diagnostics=self.options['print_mumps_diagnostics'])
        else:
            if MPI.COMM_WORLD.size > 1:
                raise RuntimeError(
                    "PETSc required for parallel execution (the SciPy linear_backend is serial only).")
            self.linear_solver = ScipySystem(petsc_info,
                                             solver_type=solver_type,
                                             assembly=self.assembly)

        self.scaling = None  # set at the first solve

    # =========================================================================
    # Quadrature field update
    # =========================================================================

    def update_quad(self) -> dict:
        """Update models and quadrature fields for the current solution guess."""
        self.fields.update_quad_fields()
        self.boundary_terms.clear()
        return self.fields.collect_quad_fields()

    def update_prev_quad(self) -> None:
        """Update 'previous' quadrature fields for time-dependent terms."""
        self.fields.store_prev_values()

    # =========================================================================
    # Newton scatter / gather
    # =========================================================================

    def get_q_nodal(self) -> NDArray:
        """Gather inner nodal values into a flat solution vector."""
        q = np.zeros(self.res_size)
        for var in self.variables:
            q[self._sol_slices[var]] = self.fields.get_nodal_sol_val(var)
        return q

    def update_q_nodal(self, q: NDArray) -> None:
        """Scatter flat solution vector back to nodal fields, write the Dirichlet values and update ghosts."""
        for var in self.variables:
            self.fields.set_nodal_sol_val(var, q[self._sol_slices[var]])
        self.bcs.apply()

    # =========================================================================
    # Assembly
    # =========================================================================

    def get_M(self, qf: dict = None) -> NDArray:
        """Assemble Jacobian COO values, incl. the boundary parts, without the Dirichlet rows."""
        if qf is None:
            qf = self.fields.collect_quad_fields()
        M = self.assembly.assemble_matrix(qf)
        self.boundary_terms.add_to_matrix(self.assembly._nnz_buf)
        return M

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
        """Assemble residual vector, incl. the boundary parts, without the Dirichlet rows."""
        if qf is None:
            qf = self.fields.collect_quad_fields()
        R = self.assembly.assemble_rhs(qf)
        self.boundary_terms.add_to_residual(self.assembly._rhs_buf)
        return R

    # =========================================================================
    # Solver step
    # =========================================================================

    def update_quad_and_assemble(self) -> Tuple[NDArray, NDArray]:
        """Update models, quadrature fields, and assemble M and R."""
        qf = self.update_quad()
        M = self.get_M(qf)
        R = self.get_R_(qf).copy()
        self.bcs.clear_rows(R)
        return M, R

    def get_R(self, q_guess: NDArray) -> float:
        """Compute the local residual vector for a given solution guess."""
        self.update_q_nodal(q_guess)
        qf = self.update_quad()
        R = self.get_R_(qf).copy()
        self.bcs.clear_rows(R)
        return R

    def get_R_norm_global(self, R: NDArray) -> float:
        """Compute the L2 norm of the global residual vector."""
        R_norm_local_sq = float(np.linalg.norm(R) ** 2)
        R_norm_global_sq = self.domain.comm.allreduce(R_norm_local_sq, op=MPI.SUM)
        R_norm_global = float(np.sqrt(R_norm_global_sq))
        return R_norm_global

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
        running = stage != 'pre_run'
        self.callbacks.run(CallbackContext(
            stage=stage, it=it, step=self.step + running, t=self.t + running * self.dt, dt=self.dt,
            alpha=self.alpha, fields=self.fields))

    def set_elastic_Green(self, G3: NDArray, factor: Optional[str] = None) -> None:
        """Add the derivative of the gap height with respect to the pressure to the Jacobian (EINM).

        Parameters
        ----------
        G3 : NDArray
            Change of `h` around a node with unit pressure, shape (3, 3), see `make_elastic_deformation`.
        factor : str, optional
            Field or model output multiplied with `G3`: derivative of the pressure that deforms the gap with respect to
            the DOF `p`, see `make_einm_factor`. Not needed if the gap is deformed by `p`.
        """
        self.elastic_Green = (G3, factor)
        self.models.elastic_jacobian = f'G3 * {factor}' if factor else 'G3'

    # =========================================================================
    # Pre-run setup
    # =========================================================================

    def link(self) -> None:
        """Connect equations, fields, models and boundary conditions and evaluate the models for the initial
        condition. Afterwards the equations and the types of the boundary conditions are fixed."""

        self.tol = self.options['R_norm_tol']
        self.alpha = self.options['newton_relax']
        self.max_iter = self.options['max_iter']
        if 'dt' not in self.fields.added_fields:
            raise ValueError("the field 'dt' (time step) is missing")

        self.equations.link()
        self.bcs.link(self.equations.dofs)
        green, factor = self.elastic_Green or (None, None)
        term_keys = {key for term in self.terms for key in term.dep_vals}
        self.fields.init_quad_fields(term_keys | ({factor} if factor else set()), self.bcs.args())
        self._link_models()
        self._build_assembly()
        self._build_terms()
        self.assembly.build_assembly_templates()
        if green is not None:
            self.assembly.build_elastic_templates(green, factor)
        self.bcs.link_rows(self.assembly, self.equations.dofs)
        self.boundary_terms = BoundaryTerms(self.bcs, self.assembly, self.terms, self.equations.dofs)
        self._init_linear_solver()

        self.run_callbacks('pre_run')
        self.fields.init_prev_values()
        self.fields.init_models()
        self.update_prev_quad()
        self.bcs.start_step()

    # =========================================================================
    # Time step
    # =========================================================================

    @property
    def dt(self) -> float:
        """Time step, the value of the field `dt`."""
        return float(self.fields.nf('dt').flat[0])

    def check_residual(self, R: NDArray, it: int) -> float:
        """Check residual norm and return True if converged."""
        R_norm = self.get_R_norm_global(R)
        self.R_norm_history[-1].append(R_norm)
        if R_norm < self.tol and it > 0:
            return True
        return False

    def post_solve(self, q: NDArray, dq: NDArray) -> None:
        """Post-process obtained solution update: Newton step and cavitation clamping."""
        q = q + self.alpha * dq
        q = clamp_solution(q, self)
        return q

    def advance(self, dt: Optional[float] = None) -> dict:
        """Perform one time step with Newton iteration.

        Parameters
        ----------
        dt : float, optional
            Time step, by default the value of the field `dt`.

        Returns
        -------
        dict
            See `status`. A step that is not converged raises no error.
        """
        tic = time.time()

        self.update_prev_quad()
        if dt is not None:
            self.fields.set_field('dt', dt)
        t = self.t + self.dt
        self.fields.set_field('t', t)
        self.run_callbacks('step_start')
        self.fields.update_step_models()
        self.bcs.start_step()
        self.bcs.apply()
        q = self.get_q_nodal()

        self.R_norm_history.append([])
        self.converged = False

        # Inner Newton loop
        for it in range(self.max_iter):

            self.run_callbacks('iteration_start', it)
            M, R = self.update_quad_and_assemble()
            self.converged = self.check_residual(R, it)
            if self.converged:
                break
            dq, M_scaled = self.solve_linear_system(M, R, it)
            q = self.post_solve(q, dq)
            self.update_q_nodal(q)
            q = self.get_q_nodal()
            self.run_callbacks('iteration_end', it)

        self.run_callbacks('step_end', it)
        self.step += 1
        self.t = t
        self.inner_iterations = it + 1
        self.time_inner = time.time() - tic
        if self.options['print_progress'] and self.domain.rank == 0:
            self._print_status()
        return self.status()

    def _print_status(self) -> None:
        if self.step == 1:
            logger.info(64 * '-')
            logger.info(f"{'Step':<6s} {'Timestep':<12s} {'Time':<12s} {'Iter':<6s} {'Conv. Time':<12s} "
                        f"{'|R| Newton':<12s}")
            logger.info(64 * '-')
        status = self.status()
        logger.info(f"{self.step:<6d} {self.dt:<12.4e} {self.t:<12.4e} {status['iterations']:<6d} "
                    f"{status['walltime']:<12.4e} {status['R_norm']:<12.4e}")

    def reset_time(self) -> None:
        """Start again at `t = 0` and `step = 0` from the current solution."""
        self.t = 0.
        self.step = 0
        self.fields.set_field('t', 0.)
        self.R_norm_history = []
        self.converged = False
        self.inner_iterations = 0
        self.time_inner = 0.

    def solve_linear_system(self, M: NDArray, R: NDArray, it: int = 0) -> tuple:
        """Scale the system, solve for dq, and unscale. Returns M_scaled for debugging.

        Returns
        -------
        dq : ndarray
            Unscaled Newton update.
        M_scaled : ndarray
            The matrix passed to the linear solver (M itself if scaling is off).
        """
        if self.options['scaling']:
            scale_interval = self.options['scaling_update_interval']
            if self.scaling is None or (it == 0 and self.step % scale_interval == 0):
                self.scaling = build_scaling_from_blocks(
                    M, self.variables, self.residuals, self.assembly,
                    n_iter=self.options['scaling_ruiz_iter'])
            M_scaled, R_scaled = self.scaling.scale_system(M, R)
            self.bcs.set_rows(M_scaled)
            self.linear_solver.assemble(M_scaled, R_scaled)
            dq = self.scaling.unscale_solution(self.linear_solver.solve())
        else:
            M_scaled = M.copy()
            self.bcs.set_rows(M_scaled)
            self.linear_solver.assemble(M_scaled, R)
            dq = self.linear_solver.solve()

        return dq, M_scaled

    # =========================================================================
    # Checkpointing (warm restart)
    # =========================================================================

    def save_state(self, path: str, problem_state: Optional[dict] = None) -> None:
        """Save a checkpoint (collective), see `checkpoint.py`. `problem_state` is used by `Problem.save_state`."""
        checkpoint.save_state(self, path, problem_state)

    def load_state(self, path: str) -> dict:
        """Restore a checkpoint into the initialized solver (collective) and return `problem_state`."""
        return checkpoint.load_state(self, path)

    # =========================================================================
    # Status / diagnostics
    # =========================================================================

    def status(self) -> dict:
        """Number of finished time steps, time, and for the last time step: Newton convergence, number of iterations,
        residual norm and wall time in seconds."""
        history = self.R_norm_history
        return {'step': self.step, 't': self.t, 'converged': self.converged, 'iterations': self.inner_iterations,
                'R_norm': history[-1][-1] if history and history[-1] else float('nan'), 'walltime': self.time_inner}

    def integrate(self, values: Union[str, NDArray]) -> float:
        """Integral over the domain, summed over all ranks (collective).

        Parameters
        ----------
        values : str or NDArray
            Key of a field or model, or values at the quad points as from `fields.get(key, 'quad')`.

        Notes
        -----
        Integrated at the quadrature points with weights w_q * sum_i N_i(x_q) * dx * dy, where the sum runs over the
        inner P1 corner nodes of each square (partition of unity). Every node is inner on exactly one rank, so
        squares shared with neighbouring ranks or with periodic images are counted once.
        """
        if isinstance(values, str):
            values = self.fields.get(values, 'quad')
        return self.domain.comm.allreduce(float(np.sum(values * self._integration_weights)), op=MPI.SUM)

    @cached_property
    def _integration_weights(self) -> NDArray:
        """Quadrature weights for domain integrals, shape (nb_sq, nb_quad_sq)."""
        inner = (self.grid_idx.sq_TO_inner_P1 >= 0).astype(float)
        weights = self.elements.Quadrature.weights
        dA = self.domain.dx * self.domain.dy
        return inner @ self.elements.Q1.N.T * weights[None, :] * dA
