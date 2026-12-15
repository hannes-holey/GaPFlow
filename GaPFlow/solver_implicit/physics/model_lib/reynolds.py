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

The default of `rho_eff` is the density itself, see `eos.py`. `make_epsilon_invert` is for an EoS
that is only given as p(rho, h) (user function or GP).
"""
from typing import Callable

from jax import lax

from .inversion import invert
from ....models.pressure import eos_rho
from ....models.viscous import get_shear_viscosity


def _epsilon(prop, rho, h, *viscosity_args):
    eta = get_shear_viscosity(prop, *viscosity_args)
    if prop['viscosity']['freeze_gradient']:
        eta = lax.stop_gradient(eta)
    return rho * h ** 3 / (12.0 * eta)


def make_epsilon(prop: dict) -> Callable:
    def epsilon(p, d_dx_p, d_dy_p, h, U_bot, V_bot, U_top, V_top):
        return _epsilon(prop, eos_rho(p, prop), h, p, d_dx_p, d_dy_p, h, U_bot, V_bot, U_top, V_top)
    return epsilon


def make_epsilon_invert(prop: dict, p_of_rho: Callable) -> Callable:
    def epsilon(p, d_dx_p, d_dy_p, h, U_bot, V_bot, U_top, V_top, rho_prev):
        rho = invert(lambda r: p_of_rho(r, h), p, rho_prev)
        return _epsilon(prop, rho, h, p, d_dx_p, d_dy_p, h, U_bot, V_bot, U_top, V_top)
    return epsilon
