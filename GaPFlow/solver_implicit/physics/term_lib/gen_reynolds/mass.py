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

"""Generalized Reynolds equation with Elrod-Adams cavitation (DOFs p, theta).

    d/dt(rho_eff h (1-theta)) = div(epsilon grad p) - div(rho_eff h (1-theta) U_m)

epsilon(p, h) and rho_eff(p, h) are models, see `physics/model_lib/reynolds.py`
(default: rho h^3/(12 eta) and rho). rho_eff is the height-averaged density, used
consistently in storage and Couette transport. Poiseuille and Couette terms in IBP form.
"""
from ....terms import term

POISEUILLE = 'div(epsilon grad(p))'
COUETTE = '-div((U_m, V_m) rho_eff h (1-theta))'
UPG_COUETTE = 'd/dx(tau_upg U_m d/dx(rho_eff h (1-theta)))'

storage = term(
    name='gen_reynolds.mass.storage', res='mass',
    pde='-d/dt(rho_eff h (1-theta))', label='Storage',
    fun=lambda rho_eff, h, theta, rho_eff_prev, h_prev, theta_prev, dt: (
        -(rho_eff * h * (1 - theta) - rho_eff_prev * h_prev * (1 - theta_prev)) / dt),
    der={
        'p': lambda drho_eff_dp, h, theta, dt: -drho_eff_dp * h * (1 - theta) / dt,
        'theta': lambda rho_eff, h, dt: rho_eff * h / dt,
        'h': lambda rho_eff, h, drho_eff_dh, theta, dt: -(1 - theta) * (rho_eff + h * drho_eff_dh) / dt,
    })

poiseuille_x = term(
    name='gen_reynolds.mass.poiseuille_x', res='mass', test_deriv='x', ibp=True,
    pde=POISEUILLE, label='Poiseuille', part='1/2: x',
    fun=lambda epsilon, d_dx_p: -epsilon * d_dx_p,
    der={
        'd_dx_p': lambda epsilon: -epsilon,
        'p': lambda depsilon_dp, d_dx_p: -depsilon_dp * d_dx_p,
        'h': lambda depsilon_dh, d_dx_p: -depsilon_dh * d_dx_p,
    })

poiseuille_y = term(
    name='gen_reynolds.mass.poiseuille_y', res='mass', test_deriv='y', ibp=True,
    pde=POISEUILLE, label='Poiseuille', part='2/2: y',
    fun=lambda epsilon, d_dy_p: -epsilon * d_dy_p,
    der={
        'd_dy_p': lambda epsilon: -epsilon,
        'p': lambda depsilon_dp, d_dy_p: -depsilon_dp * d_dy_p,
        'h': lambda depsilon_dh, d_dy_p: -depsilon_dh * d_dy_p,
    })

couette_x = term(
    name='gen_reynolds.mass.couette_x', res='mass', test_deriv='x', ibp=True,
    pde=COUETTE, label='Couette', part='1/2: x (IBP)',
    fun=lambda U_bot, U_top, rho_eff, h, theta: (U_bot + U_top) / 2 * rho_eff * h * (1 - theta),
    der={
        'p': lambda U_bot, U_top, drho_eff_dp, h, theta: (U_bot + U_top) / 2 * drho_eff_dp * h * (1 - theta),
        'theta': lambda U_bot, U_top, rho_eff, h: -(U_bot + U_top) / 2 * rho_eff * h,
        'h': lambda U_bot, U_top, rho_eff, h, drho_eff_dh, theta:
            (U_bot + U_top) / 2 * (1 - theta) * (rho_eff + h * drho_eff_dh),
    })

couette_y = term(
    name='gen_reynolds.mass.couette_y', res='mass', test_deriv='y', ibp=True,
    pde=COUETTE, label='Couette', part='2/2: y (IBP)',
    fun=lambda V_bot, V_top, rho_eff, h, theta: (V_bot + V_top) / 2 * rho_eff * h * (1 - theta),
    der={
        'p': lambda V_bot, V_top, drho_eff_dp, h, theta: (V_bot + V_top) / 2 * drho_eff_dp * h * (1 - theta),
        'theta': lambda V_bot, V_top, rho_eff, h: -(V_bot + V_top) / 2 * rho_eff * h,
        'h': lambda V_bot, V_top, rho_eff, h, drho_eff_dh, theta:
            (V_bot + V_top) / 2 * (1 - theta) * (rho_eff + h * drho_eff_dh),
    })

# -----------------------------------------------------------------------------
# UPG companions (x only): test function tau_upg dN/dx, tau_upg = alpha * dx/2 * sign(U_m).
# d2p/dx2 = 0 on Q1, d/dx(epsilon) = depsilon_dp dp/dx + depsilon_dh dh/dx (rho_eff likewise).
# Second derivatives of epsilon and rho_eff are dropped in the Jacobian.
# -----------------------------------------------------------------------------

upg_storage = term(
    name='gen_reynolds.mass.upg_storage', res='mass', test_deriv='x',
    pde='d/dx(tau_upg d/dt(rho_eff h (1-theta)))', label='UPG storage',
    fun=lambda tau_upg, rho_eff, h, theta, rho_eff_prev, h_prev, theta_prev, dt: (
        -tau_upg * (rho_eff * h * (1 - theta) - rho_eff_prev * h_prev * (1 - theta_prev)) / dt),
    der={
        'p': lambda tau_upg, drho_eff_dp, h, theta, dt: -tau_upg * drho_eff_dp * h * (1 - theta) / dt,
        'theta': lambda tau_upg, rho_eff, h, dt: tau_upg * rho_eff * h / dt,
    })

upg_couette_x_theta = term(
    name='gen_reynolds.mass.upg_couette_x_theta', res='mass', test_deriv='x',
    pde=UPG_COUETTE, label='UPG Couette', part='1/3: theta gradient',
    fun=lambda tau_upg, U_bot, U_top, rho_eff, h, d_dx_theta: (
        tau_upg * (U_bot + U_top) / 2 * rho_eff * h * d_dx_theta),
    der={
        'p': lambda tau_upg, U_bot, U_top, drho_eff_dp, h, d_dx_theta:
            tau_upg * (U_bot + U_top) / 2 * drho_eff_dp * h * d_dx_theta,
        'd_dx_theta': lambda tau_upg, U_bot, U_top, rho_eff, h: tau_upg * (U_bot + U_top) / 2 * rho_eff * h,
    })

upg_couette_x_rho = term(
    name='gen_reynolds.mass.upg_couette_x_rho', res='mass', test_deriv='x',
    pde=UPG_COUETTE, label='UPG Couette', part='2/3: rho_eff(p) gradient', note='drho_eff_dp frozen',
    fun=lambda tau_upg, U_bot, U_top, h, theta, drho_eff_dp, d_dx_p: (
        -tau_upg * (U_bot + U_top) / 2 * h * (1 - theta) * drho_eff_dp * d_dx_p),
    der={
        'd_dx_p': lambda tau_upg, U_bot, U_top, h, theta, drho_eff_dp: (
            -tau_upg * (U_bot + U_top) / 2 * h * (1 - theta) * drho_eff_dp),
        'theta': lambda tau_upg, U_bot, U_top, h, drho_eff_dp, d_dx_p:
            tau_upg * (U_bot + U_top) / 2 * h * drho_eff_dp * d_dx_p,
    })

upg_couette_x_h = term(
    name='gen_reynolds.mass.upg_couette_x_h', res='mass', test_deriv='x',
    pde=UPG_COUETTE, label='UPG Couette', part='3/3: h gradient (incl. rho_eff(h))', note='drho_eff_dh frozen',
    fun=lambda tau_upg, U_bot, U_top, rho_eff, h, drho_eff_dh, theta, d_dx_h: (
        -tau_upg * (U_bot + U_top) / 2 * (1 - theta) * (rho_eff + h * drho_eff_dh) * d_dx_h),
    der={
        'p': lambda tau_upg, U_bot, U_top, drho_eff_dp, theta, d_dx_h: (
            -tau_upg * (U_bot + U_top) / 2 * (1 - theta) * drho_eff_dp * d_dx_h),
        'theta': lambda tau_upg, U_bot, U_top, rho_eff, h, drho_eff_dh, d_dx_h:
            tau_upg * (U_bot + U_top) / 2 * (rho_eff + h * drho_eff_dh) * d_dx_h,
    })

upg_poiseuille_x = term(
    name='gen_reynolds.mass.upg_poiseuille_x', res='mass', test_deriv='x',
    pde='-d/dx(tau_upg d/dx(epsilon) d/dx(p))', label='UPG Poiseuille',
    note='depsilon_dp, depsilon_dh frozen',
    fun=lambda tau_upg, depsilon_dp, depsilon_dh, d_dx_h, d_dx_p:
        tau_upg * (depsilon_dp * d_dx_p + depsilon_dh * d_dx_h) * d_dx_p,
    der={'d_dx_p': lambda tau_upg, depsilon_dp, depsilon_dh, d_dx_h, d_dx_p:
         tau_upg * (2 * depsilon_dp * d_dx_p + depsilon_dh * d_dx_h)})
