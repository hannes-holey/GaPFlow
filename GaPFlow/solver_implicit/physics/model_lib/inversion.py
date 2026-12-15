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
"""Numerical inversion for models that are only given implicitly, e.g. rho(p) from p(rho)."""
from typing import Callable

from jax import grad, lax


def invert(f: Callable, y: float, x_init: float, n_steps: int = 10) -> float:
    """Solve f(x) = y with a fixed number of Newton steps. Differentiable with respect to `y` and to
    everything that `f` captures (implicit function theorem, only f' is needed)."""
    df = grad(f)

    def step(x, _):
        return x - (f(x) - y) / df(x), None

    x = lax.stop_gradient(lax.scan(step, x_init, None, length=n_steps)[0])
    return x - (f(x) - y) / lax.stop_gradient(df(x))
