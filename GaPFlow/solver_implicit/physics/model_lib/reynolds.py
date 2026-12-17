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
"""Coefficient of the generalized Reynolds equation: epsilon = rho h^3 / (12 eta).

The default of `rho_eff` is the density itself, see `eos.py`.
"""
from typing import Callable, Optional

from .arguments import insert_functions
from .viscosity import make_eta_inside


def make_epsilon(prop: dict, rho: Callable, eta: Optional[Callable] = None) -> Callable:
    """`rho`, `eta`: functions as set for these models, by default `eta` from `prop`."""
    def epsilon(rho, eta, h):
        return rho * h ** 3 / (12.0 * eta)
    return insert_functions(epsilon, rho=rho, eta=eta or make_eta_inside(prop))
