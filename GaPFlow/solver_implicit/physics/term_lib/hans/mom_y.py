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

"""Momentum equation in y of the height-averaged Navier-Stokes system."""
from ....terms import term

CONVECTION = '-div(h j jy / rho)/h'
VISCOUS = 'div(eta grad(jy) / rho)'

storage = term(
    name='hans.mom_y.storage', res='mom_y',
    pde='-d/dt(jy)', label='Storage',
    fun=lambda jy, jy_prev, dt: -(jy - jy_prev) / dt,
    der={'jy': lambda dt: -1.0 / dt})

squeeze = term(
    name='hans.mom_y.squeeze', res='mom_y',
    pde='-jy/h dh/dt', label='Squeeze',
    fun=lambda jy, h, h_prev, dt: -jy / h_prev * (h - h_prev) / dt,
    der={
        'jy': lambda h, h_prev, dt: -1 / h_prev * (h - h_prev) / dt,
        'h': lambda jy, h_prev, dt: -jy / h_prev / dt,
    })

pressure = term(
    name='hans.mom_y.pressure', res='mom_y',
    pde='-d/dy(p)', label='Pressure gradient',
    fun=lambda d_dy_p: -d_dy_p,
    der={'d_dy_p': lambda: -1.0})

wall_pressure = term(
    name='hans.mom_y.wall_pressure', res='mom_y',
    pde='-(p - p_zz)/h dh/dy', label='Wall pressure', note='p: lateral pressure',
    fun=lambda p, p_zz, h, d_dy_h: -(p - p_zz) / h * d_dy_h,
    der={
        'p': lambda dp_zz_dp, h, d_dy_h: -(1 - dp_zz_dp) / h * d_dy_h,
        'h': lambda p, p_zz, dp_zz_dh, h, d_dy_h: ((p - p_zz) / h ** 2 + dp_zz_dh / h) * d_dy_h,
        'd_dy_h': lambda p, p_zz, h: -(p - p_zz) / h,
    })

convection_x = term(
    name='hans.mom_y.convection_x', res='mom_y', test_deriv='x', ibp=True,
    pde=CONVECTION, label='Convection', part='1/4: x (IBP)',
    fun=lambda jx, jy, rho: jx * jy / rho,
    der={
        'p': lambda jx, jy, rho, drho_dp: -jx * jy / rho ** 2 * drho_dp,
        'jx': lambda jy, rho: jy / rho,
        'jy': lambda jx, rho: jx / rho,
    })

convection_y = term(
    name='hans.mom_y.convection_y', res='mom_y', test_deriv='y', ibp=True,
    pde=CONVECTION, label='Convection', part='2/4: y (IBP)',
    fun=lambda jy, rho: jy * jy / rho,
    der={
        'p': lambda jy, rho, drho_dp: -jy * jy / rho ** 2 * drho_dp,
        'jy': lambda jy, rho: 2 * jy / rho,
    })

convection_x_h = term(
    name='hans.mom_y.convection_x_h', res='mom_y',
    pde=CONVECTION, label='Convection', part='3/4: x, h gradient',
    fun=lambda h, d_dx_h, jx, jy, rho: -1 / h * d_dx_h * jx * jy / rho,
    der={
        'p': lambda h, d_dx_h, jx, jy, rho, drho_dp: 1 / h * d_dx_h * jx * jy / rho ** 2 * drho_dp,
        'jx': lambda h, d_dx_h, jy, rho: -1 / h * d_dx_h * jy / rho,
        'jy': lambda h, d_dx_h, jx, rho: -1 / h * d_dx_h * jx / rho,
        'h': lambda h, d_dx_h, jx, jy, rho: 1 / h ** 2 * d_dx_h * jx * jy / rho,
    })

convection_y_h = term(
    name='hans.mom_y.convection_y_h', res='mom_y',
    pde=CONVECTION, label='Convection', part='4/4: y, h gradient',
    fun=lambda h, d_dy_h, jy, rho: -1 / h * d_dy_h * jy * jy / rho,
    der={
        'p': lambda h, d_dy_h, jy, rho, drho_dp: 1 / h * d_dy_h * jy * jy / rho ** 2 * drho_dp,
        'jy': lambda h, d_dy_h, jy, rho: -1 / h * d_dy_h * 2 * jy / rho,
        'h': lambda h, d_dy_h, jy, rho: 1 / h ** 2 * d_dy_h * jy * jy / rho,
    })

viscous_x = term(
    name='hans.mom_y.viscous_x', res='mom_y', test_deriv='x', ibp=True,
    pde=VISCOUS, label='In-plane viscous', part='1/2: x', note='h derivative of eta neglected',
    fun=lambda eta, rho, d_dx_jy: -eta * d_dx_jy / rho,
    der={
        'p': lambda eta, deta_dp, rho, drho_dp, d_dx_jy:
            (eta / rho ** 2 * drho_dp - deta_dp / rho) * d_dx_jy,
        'd_dx_jy': lambda eta, rho: -eta / rho,
    })

viscous_y = term(
    name='hans.mom_y.viscous_y', res='mom_y', test_deriv='y', ibp=True,
    pde=VISCOUS, label='In-plane viscous', part='2/2: y', note='h derivative of eta neglected',
    fun=lambda eta, rho, d_dy_jy: -eta * d_dy_jy / rho,
    der={
        'p': lambda eta, deta_dp, rho, drho_dp, d_dy_jy:
            (eta / rho ** 2 * drho_dp - deta_dp / rho) * d_dy_jy,
        'd_dy_jy': lambda eta, rho: -eta / rho,
    })

wall_stress = term(
    name='hans.mom_y.wall_stress', res='mom_y',
    pde='delta_tau_yz/h', label='Wall stress',
    fun=lambda h, delta_tau_yz: 1 / h * delta_tau_yz,
    der={
        'p': lambda h, ddelta_tau_yz_dp: 1 / h * ddelta_tau_yz_dp,
        'jy': lambda h, ddelta_tau_yz_djy: 1 / h * ddelta_tau_yz_djy,
        'h': lambda h, delta_tau_yz, ddelta_tau_yz_dh: -1 / h ** 2 * delta_tau_yz + 1 / h * ddelta_tau_yz_dh,
    })

cav_wall_stress = term(
    name='hans.mom_y.cav_wall_stress', res='mom_y',
    pde='delta_tau_yz/h', label='Wall stress',
    fun=lambda h, delta_tau_yz: 1 / h * delta_tau_yz,
    der={
        'p': lambda h, ddelta_tau_yz_dp: 1 / h * ddelta_tau_yz_dp,
        'jy': lambda h, ddelta_tau_yz_djy: 1 / h * ddelta_tau_yz_djy,
        'theta': lambda h, ddelta_tau_yz_dtheta: 1 / h * ddelta_tau_yz_dtheta,
        'h': lambda h, delta_tau_yz, ddelta_tau_yz_dh: -1 / h ** 2 * delta_tau_yz + 1 / h * ddelta_tau_yz_dh,
    })

body_force = term(
    name='hans.mom_y.body_force', res='mom_y',
    pde='rho force_y', label='Body force',
    fun=lambda rho, force_y: rho * force_y,
    der={'p': lambda drho_dp, force_y: drho_dp * force_y})
