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
"""Shear viscosity eta (piezoviscosity and shear thinning)."""
from typing import Callable

from jax import lax

from ....models.viscous import get_shear_viscosity


def make_eta(prop: dict) -> Callable:
    def eta(p, d_dx_p, d_dy_p, h, U_bot, V_bot, U_top, V_top):
        return get_shear_viscosity(prop, p, d_dx_p, d_dy_p, h, U_bot, V_bot, U_top, V_top)
    return eta


def make_eta_inside(prop: dict) -> Callable:
    """Viscosity inside another model, frozen in its derivatives if `freeze_gradient` is set."""
    def eta(p, d_dx_p, d_dy_p, h, U_bot, V_bot, U_top, V_top):
        value = get_shear_viscosity(prop, p, d_dx_p, d_dy_p, h, U_bot, V_bot, U_top, V_top)
        return lax.stop_gradient(value) if prop['viscosity']['freeze_gradient'] else value
    return eta
