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

"""Momentum equation in x of the height-averaged Navier-Stokes system."""
from ....terms import term

CONVECTION = '-div(h j jx / rho)/h'
VISCOUS = 'div(eta grad(jx) / rho)'

storage = term(
    name='hans.mom_x.storage', res='mom_x',
    pde='-d/dt(jx)', label='Storage',
    fun=lambda jx, jx_prev, dt: -(jx - jx_prev) / dt,
    der={'jx': lambda dt: -1.0 / dt})

squeeze = term(
    name='hans.mom_x.squeeze', res='mom_x',
    pde='-jx/h dh/dt', label='Squeeze',
    fun=lambda jx, h, h_prev, dt: -jx / h_prev * (h - h_prev) / dt,
    der={
        'jx': lambda h, h_prev, dt: -1 / h_prev * (h - h_prev) / dt,
        'h': lambda jx, h_prev, dt: -jx / h_prev / dt,
    })

pressure = term(
    name='hans.mom_x.pressure', res='mom_x',
    pde='-d/dx(p)', label='Pressure gradient',
    fun=lambda d_dx_p: -d_dx_p,
    der={'d_dx_p': lambda: -1.0})

wall_pressure = term(
    name='hans.mom_x.wall_pressure', res='mom_x',
    pde='-(p - p_zz)/h dh/dx', label='Wall pressure', note='p: lateral pressure',
    fun=lambda p, p_zz, h, d_dx_h: -(p - p_zz) / h * d_dx_h,
    der={
        'p': lambda dp_zz_dp, h, d_dx_h: -(1 - dp_zz_dp) / h * d_dx_h,
        'h': lambda p, p_zz, dp_zz_dh, h, d_dx_h: ((p - p_zz) / h ** 2 + dp_zz_dh / h) * d_dx_h,
        'd_dx_h': lambda p, p_zz, h: -(p - p_zz) / h,
    })

convection_x = term(
    name='hans.mom_x.convection_x', res='mom_x', test_deriv='x', ibp=True,
    pde=CONVECTION, label='Convection', part='1/4: x (IBP)',
    fun=lambda jx, rho: jx * jx / rho,
    der={
        'p': lambda jx, rho, drho_dp: -jx * jx / rho ** 2 * drho_dp,
        'jx': lambda jx, rho: 2 * jx / rho,
    })

convection_y = term(
    name='hans.mom_x.convection_y', res='mom_x', test_deriv='y', ibp=True,
    pde=CONVECTION, label='Convection', part='2/4: y (IBP)',
    fun=lambda jx, jy, rho: jx * jy / rho,
    der={
        'p': lambda jx, jy, rho, drho_dp: -jx * jy / rho ** 2 * drho_dp,
        'jx': lambda jy, rho: jy / rho,
        'jy': lambda jx, rho: jx / rho,
    })

convection_x_h = term(
    name='hans.mom_x.convection_x_h', res='mom_x',
    pde=CONVECTION, label='Convection', part='3/4: x, h gradient',
    fun=lambda h, d_dx_h, jx, rho: -1 / h * d_dx_h * jx * jx / rho,
    der={
        'p': lambda h, d_dx_h, jx, rho, drho_dp: 1 / h * d_dx_h * jx * jx / rho ** 2 * drho_dp,
        'jx': lambda h, d_dx_h, jx, rho: -1 / h * d_dx_h * 2 * jx / rho,
        'h': lambda h, d_dx_h, jx, rho: 1 / h ** 2 * d_dx_h * jx * jx / rho,
    })

convection_y_h = term(
    name='hans.mom_x.convection_y_h', res='mom_x',
    pde=CONVECTION, label='Convection', part='4/4: y, h gradient',
    fun=lambda h, d_dy_h, jx, jy, rho: -1 / h * d_dy_h * jx * jy / rho,
    der={
        'p': lambda h, d_dy_h, jx, jy, rho, drho_dp: 1 / h * d_dy_h * jx * jy / rho ** 2 * drho_dp,
        'jx': lambda h, d_dy_h, jy, rho: -1 / h * d_dy_h * jy / rho,
        'jy': lambda h, d_dy_h, jx, rho: -1 / h * d_dy_h * jx / rho,
        'h': lambda h, d_dy_h, jx, jy, rho: 1 / h ** 2 * d_dy_h * jx * jy / rho,
    })

viscous_x = term(
    name='hans.mom_x.viscous_x', res='mom_x', test_deriv='x', ibp=True,
    pde=VISCOUS, label='In-plane viscous', part='1/2: x', note='h derivative of eta neglected',
    fun=lambda eta, rho, d_dx_jx: -eta * d_dx_jx / rho,
    der={
        'p': lambda eta, deta_dp, rho, drho_dp, d_dx_jx:
            (eta / rho ** 2 * drho_dp - deta_dp / rho) * d_dx_jx,
        'd_dx_jx': lambda eta, rho: -eta / rho,
    })

viscous_y = term(
    name='hans.mom_x.viscous_y', res='mom_x', test_deriv='y', ibp=True,
    pde=VISCOUS, label='In-plane viscous', part='2/2: y', note='h derivative of eta neglected',
    fun=lambda eta, rho, d_dy_jx: -eta * d_dy_jx / rho,
    der={
        'p': lambda eta, deta_dp, rho, drho_dp, d_dy_jx:
            (eta / rho ** 2 * drho_dp - deta_dp / rho) * d_dy_jx,
        'd_dy_jx': lambda eta, rho: -eta / rho,
    })

wall_stress = term(
    name='hans.mom_x.wall_stress', res='mom_x',
    pde='delta_tau_xz/h', label='Wall stress',
    fun=lambda h, delta_tau_xz: 1 / h * delta_tau_xz,
    der={
        'p': lambda h, ddelta_tau_xz_dp: 1 / h * ddelta_tau_xz_dp,
        'jx': lambda h, ddelta_tau_xz_djx: 1 / h * ddelta_tau_xz_djx,
        'h': lambda h, delta_tau_xz, ddelta_tau_xz_dh: -1 / h ** 2 * delta_tau_xz + 1 / h * ddelta_tau_xz_dh,
    })

cav_wall_stress = term(
    name='hans.mom_x.cav_wall_stress', res='mom_x',
    pde='delta_tau_xz/h', label='Wall stress',
    fun=lambda h, delta_tau_xz: 1 / h * delta_tau_xz,
    der={
        'p': lambda h, ddelta_tau_xz_dp: 1 / h * ddelta_tau_xz_dp,
        'jx': lambda h, ddelta_tau_xz_djx: 1 / h * ddelta_tau_xz_djx,
        'theta': lambda h, ddelta_tau_xz_dtheta: 1 / h * ddelta_tau_xz_dtheta,
        'h': lambda h, delta_tau_xz, ddelta_tau_xz_dh: -1 / h ** 2 * delta_tau_xz + 1 / h * ddelta_tau_xz_dh,
    })

body_force = term(
    name='hans.mom_x.body_force', res='mom_x',
    pde='rho force_x', label='Body force',
    fun=lambda rho, force_x: rho * force_x,
    der={'p': lambda drho_dp, force_x: drho_dp * force_x})
