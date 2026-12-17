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
"""Stabilization coefficients, frozen in the Jacobian (`differentiate=False`)."""
from typing import Callable

import jax.numpy as jnp

from .arguments import insert_functions


# -----------------------------------------------------------------------------
# OSS: advection velocity a_vec = rho_l (U_m, V_m) and tau_a = oss_alpha * tau * a_vec
# -----------------------------------------------------------------------------

def make_a_vec_x(rho_l: float) -> Callable:
    def a_vec_x(U_bot, U_top):
        return rho_l * (U_bot + U_top) / 2
    return a_vec_x


def make_a_vec_y(rho_l: float) -> Callable:
    def a_vec_y(V_bot, V_top):
        return rho_l * (V_bot + V_top) / 2
    return a_vec_y


def _tau_oss(a_x, a_y, alpha, h_elem):
    return alpha * h_elem / (2.0 * jnp.maximum(jnp.hypot(a_x, a_y), 0.1))


def make_tau_a_x(rho_l: float, alpha: float, h_elem: float) -> Callable:
    def tau_a_x(U_bot, U_top, V_bot, V_top):
        a_x, a_y = rho_l * (U_bot + U_top) / 2, rho_l * (V_bot + V_top) / 2
        return _tau_oss(a_x, a_y, alpha, h_elem) * a_x
    return tau_a_x


def make_tau_a_y(rho_l: float, alpha: float, h_elem: float) -> Callable:
    def tau_a_y(U_bot, U_top, V_bot, V_top):
        a_x, a_y = rho_l * (U_bot + U_top) / 2, rho_l * (V_bot + V_top) / 2
        return _tau_oss(a_x, a_y, alpha, h_elem) * a_y
    return tau_a_y


# -----------------------------------------------------------------------------
# Flux capturing: proportional to the strong residual of the mass equation
# -----------------------------------------------------------------------------

def make_fc_tau(rho: Callable, beta: float, h_elem: float) -> Callable:
    """`rho`: function as set for the model `rho`."""
    def fc_tau(rho, theta, jx, jy, h, d_dx_jx, d_dy_jy, d_dx_theta, d_dy_theta, d_dx_h, d_dy_h,
               rho_prev, theta_prev, dt):
        flux = ((1 - theta) * (d_dx_jx + d_dy_jy) - jx * d_dx_theta - jy * d_dy_theta
                + (1 - theta) / h * (d_dx_h * jx + d_dy_h * jy))
        storage = (rho * (1 - theta) - rho_prev * (1 - theta_prev)) / dt
        return h_elem ** 2 / 2.0 * beta * jnp.abs(flux + storage) * 1e05
    return insert_functions(fc_tau, rho=rho)


# -----------------------------------------------------------------------------
# UPG: shift of the test function, upwind in the direction of the flux or of the wall velocity
# -----------------------------------------------------------------------------

def make_f_x_flux(alpha: float, dx: float) -> Callable:
    def f_x(jx):
        return 0.5 * alpha * dx * jnp.sign(jx)
    return f_x


def make_f_y_flux(alpha: float, dy: float) -> Callable:
    def f_y(jy):
        return 0.5 * alpha * dy * jnp.sign(jy)
    return f_y


def make_f_x_velocity(alpha: float, dx: float) -> Callable:
    """Also used as `tau_upg` (Reynolds)."""
    def f_x(U_bot, U_top):
        return 0.5 * alpha * dx * jnp.sign(U_bot + U_top)
    return f_x


def make_f_y_velocity(alpha: float, dy: float) -> Callable:
    def f_y(V_bot, V_top):
        return 0.5 * alpha * dy * jnp.sign(V_bot + V_top)
    return f_y
