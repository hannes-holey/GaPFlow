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
"""Load control: moves the surfaces (field `h_rigid`) until the film carries the target force."""
from typing import TYPE_CHECKING

import numpy as np

from ....parallel import MPI

if TYPE_CHECKING:
    from ...callbacks import CallbackContext
    from ....parallel import DomainDecomposition


class ForceBalance:
    """Callback that adjusts `h_rigid` once per time step.

    All ranks hold the same controller state.

    Parameters
    ----------
    domain : DomainDecomposition
        Domain.
    force : float
        Target force, positive.
    ambient_pressure : float, optional
        Subtracted from the pressure `p_zz` (with negative values set to zero) for the film force.
    force_tol : float, optional
        Relative tolerance of the force.
    h_min_step_divisor : float, optional
        First phase: steps of minimum gap height / divisor.
    hold_tol : float, optional
        No change of `h_rigid` while the underrelaxed gap height differs by more than this value (relative) from the
        computed one. 0: never hold.
    relaxation_factor : float, optional
        Relaxation factor of the model `h`, needed for `hold_tol`.
    """

    STAGES = ['step_start', 'iteration_start', 'iteration_end', 'step_end']

    def __init__(self,
                 domain: "DomainDecomposition",
                 force: float,
                 ambient_pressure: float = 0.,
                 force_tol: float = 0.01,
                 h_min_step_divisor: float = 50.,
                 hold_tol: float = 0.,
                 relaxation_factor: float = 1.) -> None:
        self.domain = domain
        self.force = force
        self.ambient_pressure = ambient_pressure
        self.hold_tol = hold_tol
        self.relaxation_factor = relaxation_factor
        self.controller = BisectionForceController(force_tol, h_min_step_divisor)
        self.active = True
        self.h_discrepancy = 0.

    @property
    def converged(self) -> bool:
        return self.controller.converged

    def __call__(self, ctx: "CallbackContext") -> None:
        if ctx.stage == 'step_start':
            if self.active:
                self._update(ctx)
        elif ctx.stage == 'iteration_start':
            self._h_old = ctx.fields.get_field('h')
        elif ctx.stage == 'iteration_end':
            self.controller.accumulate(ctx.alpha)
        elif ctx.stage == 'step_end':
            self.h_discrepancy = self._discrepancy(ctx)

    def _discrepancy(self, ctx: "CallbackContext") -> float:
        """max |h - h_computed| / h of the last iteration: h - h_old = a (h_computed - h_old)"""
        a = self.relaxation_factor
        h = ctx.fields.get_field('h')
        local = (1 - a) / a * float(np.max(np.abs(h - self._h_old) / h))
        return self.domain._mpi_comm.allreduce(local, op=MPI.MAX)

    def _update(self, ctx: "CallbackContext") -> None:
        log = print if self.domain.rank == 0 else lambda *args: None
        if 0. < self.hold_tol < self.h_discrepancy:
            log(f"  [ForceBalance] on hold: h_discrepancy={self.h_discrepancy:.3e} > tol={self.hold_tol:.3e}")
            return

        fields, comm = ctx.fields, self.domain._mpi_comm
        dA = self.domain.grid['dx'] * self.domain.grid['dy']
        p = np.maximum(fields.get_field('p_zz'), 0.) - self.ambient_pressure
        force = comm.allreduce(float(np.sum(p)) * dA, op=MPI.SUM)
        h_min = comm.allreduce(float(np.min(fields.get_field('h'))), op=MPI.MIN)

        was_converged = self.converged
        dh = self.controller.update(force / self.force - 1., h_min)
        if dh != 0.:
            fields.set_field('h_rigid', fields.get_field('h_rigid', padded=True) + dh, padded=True)

        info = f"Current: {force:8.2e} N/m, min. gap height: {h_min:8.2e} m"
        if (ctx.step - 1) % 100 == 0:
            log(f"[ForceBalance] Step {ctx.step:6d}: Target: {self.force:8.2e} N/m, {info}")
        if self.converged and not was_converged:
            log(f"[ForceBalance] Step {ctx.step:6d}: load reached, {info}")

    def get_state(self) -> dict:
        return {'h_discrepancy': self.h_discrepancy, 'controller': self.controller.get_state()}

    def set_state(self, state: dict) -> None:
        self.h_discrepancy = state['h_discrepancy']
        self.controller.set_state(state['controller'])


class BisectionForceController:
    """Two-phase bisection controller for rigid-height-variation force balance.

    Phase 1 ("descent"): starting from the initial h0 (film force too low),
    decrease h0 in h_min/h_min_step_divisor-sized steps until the film force
    first exceeds the imposed force. That overshoot ends phase 1.

    Phase 2 ("bisect"): step h0 by a fixed magnitude `step` (initialised to
    half the last phase-1 step) in whichever direction reduces the residual.
    `step` is only halved when the residual's sign flips relative to the
    previous applied step (i.e. on overshoot), not on every iteration.

    Each proposed h0 change is only trusted/applied once at least 5
    effective-relaxation-equivalent Newton iterations (`sum(alpha)`) have
    accumulated since the last change, via `accumulate()`, called after every
    iteration. This approximates "the Newton solve
    has settled enough to trust the force reading" for this
    pseudo-timestepping / quasi-steady-state setup.
    """

    SETTLE_THRESHOLD = 5.0
    _STATE = ('phase', 'step', 'last_dh0', 'last_residual_sign', 'sum_alpha', 'converged')

    def __init__(self, force_tol: float, h_min_step_divisor: float) -> None:
        self.force_tol = force_tol
        self.h_min_step_divisor = h_min_step_divisor
        self.restart_for_new_target()

    def accumulate(self, alpha: float) -> None:
        self.sum_alpha += alpha

    def reset(self) -> None:
        self.sum_alpha = 0.0

    def is_trustworthy(self) -> bool:
        return self.sum_alpha > self.SETTLE_THRESHOLD

    def restart_for_new_target(self) -> None:
        """Reset all controller state to start bisecting toward a new imposed force.

        Use after changing `ForceBalance.force` mid-run (e.g. a force
        sweep): the previous target's converged phase/step/sign history is not
        valid for a different target force.
        """
        self.phase = 'descent'
        self.step = None
        self.last_dh0 = None
        self.last_residual_sign = None
        self.sum_alpha = 0.0
        self.converged = False

    def get_state(self) -> dict:
        state = {key: getattr(self, key) for key in self._STATE}
        return {key: value for key, value in state.items() if value is not None}

    def set_state(self, state: dict) -> None:
        for key in self._STATE:
            setattr(self, key, state.get(key))

    def update(self, residual: float, h_min: float) -> float:
        """Change of h0 for the current residual of the force (relative)."""
        if self.phase == 'descent':
            return self._update_descent(residual, h_min)
        return self._update_bisect(residual)

    def _update_descent(self, residual: float, h_min: float) -> float:
        if residual > 0.:
            # First overshoot: end phase 1, seed phase 2's step from the last
            # phase-1 step. Do not move h0 further this call.
            self.phase = 'bisect'
            self.step = (abs(self.last_dh0) / 2. if self.last_dh0 is not None
                         else h_min / self.h_min_step_divisor / 2.)
            self.last_residual_sign = float(np.sign(residual))
            return 0.

        dh0 = -h_min / self.h_min_step_divisor
        self.last_dh0 = dh0
        self.reset()
        return dh0

    def _update_bisect(self, residual: float) -> float:
        if not self.is_trustworthy():
            return 0.

        if abs(residual) <= self.force_tol:
            self.converged = True
            return 0.

        residual_sign = float(np.sign(residual))
        if self.last_residual_sign is not None and residual_sign != self.last_residual_sign:
            self.step /= 2.
        self.last_residual_sign = residual_sign

        # residual > 0 -> force too high -> increase h0 (larger gap)
        dh0 = self.step if residual > 0. else -self.step
        self.reset()
        return dh0
