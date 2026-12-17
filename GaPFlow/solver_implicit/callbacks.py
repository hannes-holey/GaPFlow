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
"""User functions that are called at fixed stages of a time step."""
from dataclasses import dataclass
from typing import Callable, Dict, Hashable, List, Optional, Union, TYPE_CHECKING

if TYPE_CHECKING:
    from .quad_fields import QuadFieldManager

STAGES = ('pre_run', 'step_start', 'iteration_start', 'iteration_end', 'step_end')


@dataclass(frozen=True)
class CallbackContext:
    """Argument of a callback.

    stage: name of the stage
    it: Newton iteration, starting at 0
    step: number of the time step, starting at 1 (0 in 'pre_run')
    t: time at the end of the time step (initial time in 'pre_run')
    dt: time step
    alpha: relaxation of the Newton update
    fields: fields and models, `get_field` and `set_field`
    """
    stage: str
    it: int
    step: int
    t: float
    dt: float
    alpha: float
    fields: "QuadFieldManager"


@dataclass(frozen=True)
class Callback:
    fn: Callable
    stages: tuple
    name: str

    @property
    def has_state(self) -> bool:
        return hasattr(self.fn, 'get_state')


class CallbackList:
    """The callbacks of a solver, called in the order in which they were added."""

    def __init__(self) -> None:
        self._callbacks: List[Callback] = []

    def add(self, fn: Callable, stage: Union[str, List[str]], name: Optional[str] = None) -> None:
        """See `FEMSolver.add_callback`. The same function for the same stages is not added again."""
        stages = (stage,) if isinstance(stage, str) else tuple(stage)
        unknown = [s for s in stages if s not in STAGES]
        if unknown:
            raise ValueError(f"unknown stage {unknown}, possible: {STAGES}")
        callback = Callback(fn, stages, name or getattr(fn, '__qualname__', type(fn).__qualname__))
        if callback.has_state and callback.name in self.stateful:
            raise ValueError(f"there is already a callback '{callback.name}' with a state, use another `name`")
        if isinstance(fn, Hashable) and callback in self._callbacks:  # objects with variable state are never equal
            return
        self._callbacks.append(callback)

    def run(self, ctx: CallbackContext) -> None:
        for callback in self._callbacks:
            if ctx.stage in callback.stages:
                callback.fn(ctx)

    def names(self, stage: str) -> List[str]:
        return [callback.name for callback in self._callbacks if stage in callback.stages]

    @property
    def stateful(self) -> Dict[str, Callable]:
        """Callbacks with `get_state` and `set_state`, saved in checkpoints."""
        return {callback.name: callback.fn for callback in self._callbacks if callback.has_state}
