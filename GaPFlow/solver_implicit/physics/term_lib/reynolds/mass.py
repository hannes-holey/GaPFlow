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

"""No-squeeze Reynolds equation, without (DOF p) and with Elrod-Adams cavitation (DOFs p, theta).

    d/dt(rho h (1-theta)) = div(rho h^3/(12 eta) grad p) - div(U_m rho h (1-theta)),  U_m = (U_bot + U_top)/2
"""
from ....terms import term

POISEUILLE = 'div(rho h^3/(12 eta) grad(p))'
COUETTE = '-div((U_m, V_m) rho h)'
COUETTE_CAV = '-div((U_m, V_m) rho h (1-theta))'
UPG_COUETTE = 'd/dx(tau_upg U_m d/dx(rho h (1-theta)))'
UPG_POISEUILLE = '-d/dx(tau_upg d/dx(rho h^3/(12 eta)) d/dx(p))'

storage = term(
    name='reynolds.mass.storage', res='mass',
    pde='-h d/dt(rho)', label='Storage',
    fun=lambda rho, rho_prev, h_prev, dt: -h_prev * (rho - rho_prev) / dt,
    der={'p': lambda drho_dp, h_prev, dt: -h_prev * drho_dp / dt})

poiseuille_x = term(
    name='reynolds.mass.poiseuille_x', res='mass', test_deriv='x', ibp=True,
    pde=POISEUILLE, label='Poiseuille', part='1/2: x',
    fun=lambda rho, h, eta, d_dx_p: -rho * h ** 3 / (12 * eta) * d_dx_p,
    der={
        'd_dx_p': lambda rho, h, eta: -rho * h ** 3 / (12 * eta),
        'p': lambda rho, drho_dp, h, eta, deta_dp, d_dx_p: (
            -(drho_dp - rho * deta_dp / eta) * h ** 3 / (12 * eta) * d_dx_p),
    })

poiseuille_y = term(
    name='reynolds.mass.poiseuille_y', res='mass', test_deriv='y', ibp=True,
    pde=POISEUILLE, label='Poiseuille', part='2/2: y',
    fun=lambda rho, h, eta, d_dy_p: -rho * h ** 3 / (12 * eta) * d_dy_p,
    der={
        'd_dy_p': lambda rho, h, eta: -rho * h ** 3 / (12 * eta),
        'p': lambda rho, drho_dp, h, eta, deta_dp, d_dy_p: (
            -(drho_dp - rho * deta_dp / eta) * h ** 3 / (12 * eta) * d_dy_p),
    })

couette_x = term(
    name='reynolds.mass.couette_x', res='mass', test_deriv='x', ibp=True,
    pde=COUETTE, label='Couette', part='1/2: x (IBP)',
    fun=lambda U_bot, U_top, rho, h: (U_bot + U_top) / 2 * rho * h,
    der={'p': lambda U_bot, U_top, drho_dp, h: (U_bot + U_top) / 2 * drho_dp * h})

couette_y = term(
    name='reynolds.mass.couette_y', res='mass', test_deriv='y', ibp=True,
    pde=COUETTE, label='Couette', part='2/2: y (IBP)',
    fun=lambda V_bot, V_top, rho, h: (V_bot + V_top) / 2 * rho * h,
    der={'p': lambda V_bot, V_top, drho_dp, h: (V_bot + V_top) / 2 * drho_dp * h})

# -----------------------------------------------------------------------------
# Elrod-Adams cavitation (the Poiseuille terms are the same)
# -----------------------------------------------------------------------------

cav_storage = term(
    name='reynolds.mass.cav_storage', res='mass',
    pde='-d/dt(rho h (1-theta))', label='Storage',
    fun=lambda rho, h, theta, rho_prev, h_prev, theta_prev, dt: (
        -(rho * h * (1 - theta) - rho_prev * h_prev * (1 - theta_prev)) / dt),
    der={
        'p': lambda drho_dp, h, theta, dt: -drho_dp * h * (1 - theta) / dt,
        'theta': lambda rho, h, dt: rho * h / dt,
    })

cav_couette_x_theta = term(
    name='reynolds.mass.cav_couette_x_theta', res='mass',
    pde=COUETTE_CAV, label='Couette', part='1/4: x, theta gradient',
    fun=lambda U_bot, U_top, rho, h, d_dx_theta: (U_bot + U_top) / 2 * rho * h * d_dx_theta,
    der={
        'p': lambda U_bot, U_top, drho_dp, h, d_dx_theta: (U_bot + U_top) / 2 * drho_dp * h * d_dx_theta,
        'd_dx_theta': lambda U_bot, U_top, rho, h: (U_bot + U_top) / 2 * rho * h,
    })

cav_couette_x_rho = term(
    name='reynolds.mass.cav_couette_x_rho', res='mass',
    pde=COUETTE_CAV, label='Couette', part='2/4: x, rho gradient', note='drho_dp frozen',
    fun=lambda U_bot, U_top, h, theta, drho_dp, d_dx_p: (
        -(U_bot + U_top) / 2 * h * (1 - theta) * drho_dp * d_dx_p),
    der={
        'd_dx_p': lambda U_bot, U_top, h, theta, drho_dp: -(U_bot + U_top) / 2 * h * (1 - theta) * drho_dp,
        'theta': lambda U_bot, U_top, h, drho_dp, d_dx_p: (U_bot + U_top) / 2 * h * drho_dp * d_dx_p,
    })

cav_couette_x_h = term(
    name='reynolds.mass.cav_couette_x_h', res='mass',
    pde=COUETTE_CAV, label='Couette', part='3/4: x, h gradient',
    fun=lambda U_bot, U_top, rho, theta, d_dx_h: -(U_bot + U_top) / 2 * rho * (1 - theta) * d_dx_h,
    der={
        'p': lambda U_bot, U_top, drho_dp, theta, d_dx_h: (
            -(U_bot + U_top) / 2 * drho_dp * (1 - theta) * d_dx_h),
        'theta': lambda U_bot, U_top, rho, d_dx_h: (U_bot + U_top) / 2 * rho * d_dx_h,
    })

cav_couette_y = term(
    name='reynolds.mass.cav_couette_y', res='mass', test_deriv='y', ibp=True,
    pde=COUETTE_CAV, label='Couette', part='4/4: y (IBP)',
    fun=lambda V_bot, V_top, rho, h, theta: (V_bot + V_top) / 2 * rho * h * (1 - theta),
    der={
        'p': lambda V_bot, V_top, drho_dp, h, theta: (V_bot + V_top) / 2 * drho_dp * h * (1 - theta),
        'theta': lambda V_bot, V_top, rho, h: -(V_bot + V_top) / 2 * rho * h,
    })

# -----------------------------------------------------------------------------
# UPG companions of the cavitation terms (x only): test function tau_upg dN/dx.
# d2p/dx2 = 0 on Q1 elements, second derivatives of rho are dropped in the Jacobian.
# -----------------------------------------------------------------------------

upg_storage = term(
    name='reynolds.mass.upg_storage', res='mass', test_deriv='x',
    pde='d/dx(tau_upg d/dt(rho h (1-theta)))', label='UPG storage',
    fun=lambda tau_upg, rho, h, theta, rho_prev, h_prev, theta_prev, dt: (
        -tau_upg * (rho * h * (1 - theta) - rho_prev * h_prev * (1 - theta_prev)) / dt),
    der={
        'p': lambda tau_upg, drho_dp, h, theta, dt: -tau_upg * drho_dp * h * (1 - theta) / dt,
        'theta': lambda tau_upg, rho, h, dt: tau_upg * rho * h / dt,
    })

upg_couette_x_theta = term(
    name='reynolds.mass.upg_couette_x_theta', res='mass', test_deriv='x',
    pde=UPG_COUETTE, label='UPG Couette', part='1/3: theta gradient',
    fun=lambda tau_upg, U_bot, U_top, rho, h, d_dx_theta: tau_upg * (U_bot + U_top) / 2 * rho * h * d_dx_theta,
    der={
        'p': lambda tau_upg, U_bot, U_top, drho_dp, h, d_dx_theta:
            tau_upg * (U_bot + U_top) / 2 * drho_dp * h * d_dx_theta,
        'd_dx_theta': lambda tau_upg, U_bot, U_top, rho, h: tau_upg * (U_bot + U_top) / 2 * rho * h,
    })

upg_couette_x_rho = term(
    name='reynolds.mass.upg_couette_x_rho', res='mass', test_deriv='x',
    pde=UPG_COUETTE, label='UPG Couette', part='2/3: rho gradient', note='drho_dp frozen',
    fun=lambda tau_upg, U_bot, U_top, h, theta, drho_dp, d_dx_p: (
        -tau_upg * (U_bot + U_top) / 2 * h * (1 - theta) * drho_dp * d_dx_p),
    der={
        'd_dx_p': lambda tau_upg, U_bot, U_top, h, theta, drho_dp: (
            -tau_upg * (U_bot + U_top) / 2 * h * (1 - theta) * drho_dp),
        'theta': lambda tau_upg, U_bot, U_top, h, drho_dp, d_dx_p:
            tau_upg * (U_bot + U_top) / 2 * h * drho_dp * d_dx_p,
    })

upg_couette_x_h = term(
    name='reynolds.mass.upg_couette_x_h', res='mass', test_deriv='x',
    pde=UPG_COUETTE, label='UPG Couette', part='3/3: h gradient',
    fun=lambda tau_upg, U_bot, U_top, rho, theta, d_dx_h: (
        -tau_upg * (U_bot + U_top) / 2 * rho * (1 - theta) * d_dx_h),
    der={
        'p': lambda tau_upg, U_bot, U_top, drho_dp, theta, d_dx_h: (
            -tau_upg * (U_bot + U_top) / 2 * drho_dp * (1 - theta) * d_dx_h),
        'theta': lambda tau_upg, U_bot, U_top, rho, d_dx_h: tau_upg * (U_bot + U_top) / 2 * rho * d_dx_h,
    })

upg_poiseuille_x_rho = term(
    name='reynolds.mass.upg_poiseuille_x_rho', res='mass', test_deriv='x',
    pde=UPG_POISEUILLE, label='UPG Poiseuille', part='1/3: rho gradient', note='drho_dp frozen',
    fun=lambda tau_upg, h, eta, drho_dp, d_dx_p: tau_upg * h ** 3 / (12 * eta) * drho_dp * d_dx_p ** 2,
    der={'d_dx_p': lambda tau_upg, h, eta, drho_dp, d_dx_p:
         tau_upg * h ** 3 / (12 * eta) * drho_dp * 2 * d_dx_p})

upg_poiseuille_x_h = term(
    name='reynolds.mass.upg_poiseuille_x_h', res='mass', test_deriv='x',
    pde=UPG_POISEUILLE, label='UPG Poiseuille', part='2/3: h gradient',
    fun=lambda tau_upg, rho, h, eta, d_dx_h, d_dx_p: tau_upg * rho * h ** 2 / (4 * eta) * d_dx_h * d_dx_p,
    der={
        'd_dx_p': lambda tau_upg, rho, h, eta, d_dx_h: tau_upg * rho * h ** 2 / (4 * eta) * d_dx_h,
        'p': lambda tau_upg, drho_dp, h, eta, d_dx_h, d_dx_p:
            tau_upg * drho_dp * h ** 2 / (4 * eta) * d_dx_h * d_dx_p,
    })

upg_poiseuille_x_eta = term(
    name='reynolds.mass.upg_poiseuille_x_eta', res='mass', test_deriv='x',
    pde=UPG_POISEUILLE, label='UPG Poiseuille', part='3/3: eta gradient', note='eta, deta_dp, deta_dh frozen',
    fun=lambda tau_upg, rho, h, eta, deta_dp, deta_dh, d_dx_h, d_dx_p: (
        -tau_upg * rho * h ** 3 / (12 * eta ** 2) * (deta_dp * d_dx_p + deta_dh * d_dx_h) * d_dx_p),
    der={
        'd_dx_p': lambda tau_upg, rho, h, eta, deta_dp, deta_dh, d_dx_h, d_dx_p: (
            -tau_upg * rho * h ** 3 / (12 * eta ** 2) * (2 * deta_dp * d_dx_p + deta_dh * d_dx_h)),
        'p': lambda tau_upg, drho_dp, h, eta, deta_dp, deta_dh, d_dx_h, d_dx_p: (
            -tau_upg * drho_dp * h ** 3 / (12 * eta ** 2) * (deta_dp * d_dx_p + deta_dh * d_dx_h) * d_dx_p),
    })
