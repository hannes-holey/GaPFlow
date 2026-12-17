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
"""Wall shear stresses: `tau_xz_bot`, `tau_xz_top`, `delta_tau_xz` = top - bottom, and the same for yz.

`rho` and `eta` are functions as set for these models, with any fields as arguments. By default `eta` is taken from
`prop`. `gp` is a `WallStress` with the point functions `f_bot`, `f_top`.
"""
from typing import TYPE_CHECKING, Callable, Optional

import jax.numpy as jnp

from .arguments import insert_functions
from .viscosity import make_eta_inside
from ....models.viscous import stress_bottom_xz, stress_bottom_yz, stress_top_xz, stress_top_yz

if TYPE_CHECKING:
    from ....models.stress import WallStress


def _stress_args(prop, rho, eta, h, theta, jx, jy, U_bot, V_bot, U_top, V_top, Ls) -> tuple:
    """Arguments of `stress_bottom_*` and `stress_top_*`."""
    q = jnp.array([rho * (1.0 - theta), jx, jy])
    return q, jnp.array([h, 0.0]), U_bot, V_bot, U_top, V_top, eta * (1.0 - theta), prop['bulk'], 0.0, Ls


def make_tau_xz_bot(prop: dict, rho: Callable, eta: Optional[Callable] = None) -> Callable:
    def tau_xz_bot(rho, eta, h, theta, jx, U_bot, V_bot, U_top, V_top, Ls):
        args = _stress_args(prop, rho, eta, h, theta, jx, 0.0, U_bot, V_bot, U_top, V_top, Ls)
        return stress_bottom_xz(*args)
    return insert_functions(tau_xz_bot, rho=rho, eta=eta or make_eta_inside(prop))


def make_tau_xz_top(prop: dict, rho: Callable, eta: Optional[Callable] = None) -> Callable:
    def tau_xz_top(rho, eta, h, theta, jx, U_bot, V_bot, U_top, V_top, Ls):
        args = _stress_args(prop, rho, eta, h, theta, jx, 0.0, U_bot, V_bot, U_top, V_top, Ls)
        return stress_top_xz(*args)
    return insert_functions(tau_xz_top, rho=rho, eta=eta or make_eta_inside(prop))


def make_delta_tau_xz(prop: dict, rho: Callable, eta: Optional[Callable] = None) -> Callable:
    def delta_tau_xz(rho, eta, h, theta, jx, U_bot, V_bot, U_top, V_top, Ls):
        args = _stress_args(prop, rho, eta, h, theta, jx, 0.0, U_bot, V_bot, U_top, V_top, Ls)
        return stress_top_xz(*args) - stress_bottom_xz(*args)
    return insert_functions(delta_tau_xz, rho=rho, eta=eta or make_eta_inside(prop))


def make_tau_yz_bot(prop: dict, rho: Callable, eta: Optional[Callable] = None) -> Callable:
    def tau_yz_bot(rho, eta, h, theta, jy, U_bot, V_bot, U_top, V_top, Ls):
        args = _stress_args(prop, rho, eta, h, theta, 0.0, jy, U_bot, V_bot, U_top, V_top, Ls)
        return stress_bottom_yz(*args)
    return insert_functions(tau_yz_bot, rho=rho, eta=eta or make_eta_inside(prop))


def make_tau_yz_top(prop: dict, rho: Callable, eta: Optional[Callable] = None) -> Callable:
    def tau_yz_top(rho, eta, h, theta, jy, U_bot, V_bot, U_top, V_top, Ls):
        args = _stress_args(prop, rho, eta, h, theta, 0.0, jy, U_bot, V_bot, U_top, V_top, Ls)
        return stress_top_yz(*args)
    return insert_functions(tau_yz_top, rho=rho, eta=eta or make_eta_inside(prop))


def make_delta_tau_yz(prop: dict, rho: Callable, eta: Optional[Callable] = None) -> Callable:
    def delta_tau_yz(rho, eta, h, theta, jy, U_bot, V_bot, U_top, V_top, Ls):
        args = _stress_args(prop, rho, eta, h, theta, 0.0, jy, U_bot, V_bot, U_top, V_top, Ls)
        return stress_top_yz(*args) - stress_bottom_yz(*args)
    return insert_functions(delta_tau_yz, rho=rho, eta=eta or make_eta_inside(prop))


def make_tau_xz_bot_gp(gp: "WallStress", rho: Callable) -> Callable:
    def tau_xz_bot(rho, h, jx):
        return gp.f_bot(rho, jx, h)
    return insert_functions(tau_xz_bot, rho=rho)


def make_tau_xz_top_gp(gp: "WallStress", rho: Callable) -> Callable:
    def tau_xz_top(rho, h, jx):
        return gp.f_top(rho, jx, h)
    return insert_functions(tau_xz_top, rho=rho)


def make_delta_tau_xz_gp(gp: "WallStress", rho: Callable) -> Callable:
    def delta_tau_xz(rho, h, jx):
        return gp.f_top(rho, jx, h) - gp.f_bot(rho, jx, h)
    return insert_functions(delta_tau_xz, rho=rho)


def make_tau_yz_bot_gp(gp: "WallStress", rho: Callable) -> Callable:
    def tau_yz_bot(rho, h, jy):
        return gp.f_bot(rho, jy, h)
    return insert_functions(tau_yz_bot, rho=rho)


def make_tau_yz_top_gp(gp: "WallStress", rho: Callable) -> Callable:
    def tau_yz_top(rho, h, jy):
        return gp.f_top(rho, jy, h)
    return insert_functions(tau_yz_top, rho=rho)


def make_delta_tau_yz_gp(gp: "WallStress", rho: Callable) -> Callable:
    def delta_tau_yz(rho, h, jy):
        return gp.f_top(rho, jy, h) - gp.f_bot(rho, jy, h)
    return insert_functions(delta_tau_yz, rho=rho)
