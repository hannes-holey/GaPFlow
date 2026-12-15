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
"""Wall shear stresses, all functions return (bottom, top).

The models `delta_tau_xz` = top - bottom and `tau_xz_bot` are built from them with `compose`.
`rho_of(p, h, rho_prev)` is the density from any EoS, `f_walls` the point function of a GP or of the user.
"""
from typing import Callable

import jax.numpy as jnp

from .viscosity import eta_inside
from ....models.viscous import stress_bottom_xz, stress_bottom_yz, stress_top_xz, stress_top_yz


def make_wall_stress_xz(prop: dict, rho_of: Callable) -> Callable:
    def wall_stress_xz(p, d_dx_p, d_dy_p, h, theta, jx, U_bot, V_bot, U_top, V_top, Ls, rho_prev):
        rho = rho_of(p, h, rho_prev)
        eta = eta_inside(prop, p, d_dx_p, d_dy_p, h, U_bot, V_bot, U_top, V_top) * (1.0 - theta)
        q = jnp.array([rho * (1.0 - theta), jx, 0.0])
        args = (q, jnp.array([h, 0.0]), U_bot, V_bot, U_top, V_top, eta, prop['bulk'], 0.0, Ls)
        return stress_bottom_xz(*args), stress_top_xz(*args)
    return wall_stress_xz


def make_wall_stress_xz_gp(f_walls: Callable, rho_of: Callable) -> Callable:
    def wall_stress_xz(p, h, jx, rho_prev):
        return f_walls(rho_of(p, h, rho_prev), jx, h)
    return wall_stress_xz


def make_wall_stress_xz_user(f_walls: Callable, rho_of: Callable) -> Callable:
    def wall_stress_xz(p, h, theta, jx, U_bot, U_top, rho_prev):
        return f_walls(rho_of(p, h, rho_prev), theta, jx, h, U_bot, U_top)
    return wall_stress_xz


def make_wall_stress_yz(prop: dict, rho_of: Callable) -> Callable:
    def wall_stress_yz(p, d_dx_p, d_dy_p, h, theta, jy, U_bot, V_bot, U_top, V_top, Ls, rho_prev):
        rho = rho_of(p, h, rho_prev)
        eta = eta_inside(prop, p, d_dx_p, d_dy_p, h, U_bot, V_bot, U_top, V_top) * (1.0 - theta)
        q = jnp.array([rho * (1.0 - theta), 0.0, jy])
        args = (q, jnp.array([h, 0.0]), U_bot, V_bot, U_top, V_top, eta, prop['bulk'], 0.0, Ls)
        return stress_bottom_yz(*args), stress_top_yz(*args)
    return wall_stress_yz


def make_wall_stress_yz_gp(f_walls: Callable, rho_of: Callable) -> Callable:
    def wall_stress_yz(p, h, jy, rho_prev):
        return f_walls(rho_of(p, h, rho_prev), jy, h)
    return wall_stress_yz


def make_wall_stress_yz_user(f_walls: Callable, rho_of: Callable) -> Callable:
    def wall_stress_yz(p, h, theta, jy, V_bot, V_top, rho_prev):
        return f_walls(rho_of(p, h, rho_prev), theta, jy, h, V_bot, V_top)
    return wall_stress_yz
