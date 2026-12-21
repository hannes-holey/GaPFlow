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

"""Mass equation of the height-averaged Navier-Stokes system (DOFs jx, jy, p, theta)."""
import numpy as np

from ....terms import term

FLUX = '-div(h j)/h'
UPG_FLUX = 'div((f_x, f_y) div(h j)/h)'
UPG_STORAGE = 'div((f_x, f_y) d/dt(rho (1-theta)))'
UPG_SQUEEZE = 'div((f_x, f_y) rho (1-theta)/h dh/dt)'
OSS = '-div(tau_a (a_vec . grad(theta) - xi))'
AD = '-div(ad_alpha |j| grad(theta))'
FC = '-div(fc_tau grad(theta))'

# -----------------------------------------------------------------------------
# Full film
# -----------------------------------------------------------------------------

storage = term(
    name='hans.mass.storage', res='mass',
    pde='-d/dt(rho)', label='Storage',
    fun=lambda rho, rho_prev, dt: -(rho - rho_prev) / dt,
    der={'p': lambda drho_dp, dt: -drho_dp / dt})

squeeze = term(
    name='hans.mass.squeeze', res='mass',
    pde='-rho/h dh/dt', label='Squeeze',
    fun=lambda rho, h, h_prev, dt: -rho / h_prev * (h - h_prev) / dt,
    der={
        'p': lambda drho_dp, h, h_prev, dt: -drho_dp / h_prev * (h - h_prev) / dt,
        'h': lambda rho, h_prev, dt: -rho / h_prev / dt,
    })

flux_x = term(
    name='hans.mass.flux_x', res='mass',
    pde=FLUX, label='Flux', part='1/4: x',
    fun=lambda d_dx_jx: -d_dx_jx,
    der={'d_dx_jx': lambda: -1.0})

flux_y = term(
    name='hans.mass.flux_y', res='mass',
    pde=FLUX, label='Flux', part='2/4: y',
    fun=lambda d_dy_jy: -d_dy_jy,
    der={'d_dy_jy': lambda: -1.0})

flux_x_h = term(
    name='hans.mass.flux_x_h', res='mass',
    pde=FLUX, label='Flux', part='3/4: x, h gradient',
    fun=lambda h, d_dx_h, jx: -1 / h * d_dx_h * jx,
    der={
        'jx': lambda h, d_dx_h: -1 / h * d_dx_h,
        'h': lambda h, d_dx_h, jx: 1 / h ** 2 * d_dx_h * jx,
        'd_dx_h': lambda h, jx: -1 / h * jx,
    })

flux_y_h = term(
    name='hans.mass.flux_y_h', res='mass',
    pde=FLUX, label='Flux', part='4/4: y, h gradient',
    fun=lambda h, d_dy_h, jy: -1 / h * d_dy_h * jy,
    der={
        'jy': lambda h, d_dy_h: -1 / h * d_dy_h,
        'h': lambda h, d_dy_h, jy: 1 / h ** 2 * d_dy_h * jy,
        'd_dy_h': lambda h, jy: -1 / h * jy,
    })

# -----------------------------------------------------------------------------
# Elrod-Adams cavitation
# -----------------------------------------------------------------------------

cav_storage = term(
    name='hans.mass.cav_storage', res='mass',
    pde='-d/dt(rho (1-theta))', label='Storage',
    fun=lambda rho, theta, rho_prev, theta_prev, dt: -(rho * (1 - theta) - rho_prev * (1 - theta_prev)) / dt,
    der={
        'p': lambda drho_dp, theta, dt: -drho_dp * (1 - theta) / dt,
        'theta': lambda rho, dt: rho / dt,
    })

cav_squeeze = term(
    name='hans.mass.cav_squeeze', res='mass',
    pde='-rho (1-theta)/h dh/dt', label='Squeeze',
    fun=lambda rho, theta, h, h_prev, dt: -rho * (1 - theta) / h_prev * (h - h_prev) / dt,
    der={
        'p': lambda drho_dp, theta, h, h_prev, dt: -drho_dp * (1 - theta) / h_prev * (h - h_prev) / dt,
        'theta': lambda rho, h, h_prev, dt: rho / h_prev * (h - h_prev) / dt,
        'h': lambda rho, theta, h_prev, dt: -rho * (1 - theta) / h_prev / dt,
    })

cav_flux_x = term(
    name='hans.mass.cav_flux_x', res='mass', test_deriv='x', ibp=True,
    pde=FLUX, label='Flux', part='1/4: x (IBP)',
    fun=lambda jx: jx,
    der={'jx': lambda: 1.0})

cav_flux_y = term(
    name='hans.mass.cav_flux_y', res='mass', test_deriv='y', ibp=True,
    pde=FLUX, label='Flux', part='2/4: y (IBP)',
    fun=lambda jy: jy,
    der={'jy': lambda: 1.0})

cav_flux_x_h = term(
    name='hans.mass.cav_flux_x_h', res='mass',
    pde=FLUX, label='Flux', part='3/4: x, h gradient',
    fun=lambda h, d_dx_h, jx: -1 / h * d_dx_h * jx,
    der={
        'jx': lambda h, d_dx_h: -1 / h * d_dx_h,
        'h': lambda h, d_dx_h, jx: 1 / h ** 2 * d_dx_h * jx,
        'd_dx_h': lambda h, jx: -1 / h * jx,
    })

cav_flux_y_h = term(
    name='hans.mass.cav_flux_y_h', res='mass',
    pde=FLUX, label='Flux', part='4/4: y, h gradient',
    fun=lambda h, d_dy_h, jy: -1 / h * d_dy_h * jy,
    der={
        'jy': lambda h, d_dy_h: -1 / h * d_dy_h,
        'h': lambda h, d_dy_h, jy: 1 / h ** 2 * d_dy_h * jy,
        'd_dy_h': lambda h, jy: -1 / h * jy,
    })

# -----------------------------------------------------------------------------
# UPG companions of the cavitation terms (f_x, f_y frozen):
# test function f_x dN/dx + f_y dN/dy, applied to the strong form of the cav_ terms
# -----------------------------------------------------------------------------

upg_x_flux_x = term(
    name='hans.mass.upg_x_flux_x', res='mass', test_deriv='x',
    pde=UPG_FLUX, label='UPG flux', part='1/8: test x, flux x',
    fun=lambda f_x, d_dx_jx: -f_x * d_dx_jx,
    der={'d_dx_jx': lambda f_x: -f_x})

upg_x_flux_y = term(
    name='hans.mass.upg_x_flux_y', res='mass', test_deriv='x',
    pde=UPG_FLUX, label='UPG flux', part='2/8: test x, flux y',
    fun=lambda f_x, d_dy_jy: -f_x * d_dy_jy,
    der={'d_dy_jy': lambda f_x: -f_x})

upg_x_flux_x_h = term(
    name='hans.mass.upg_x_flux_x_h', res='mass', test_deriv='x',
    pde=UPG_FLUX, label='UPG flux', part='3/8: test x, flux x, h gradient',
    fun=lambda f_x, h, d_dx_h, jx: -f_x / h * d_dx_h * jx,
    der={'jx': lambda f_x, h, d_dx_h: -f_x / h * d_dx_h})

upg_x_flux_y_h = term(
    name='hans.mass.upg_x_flux_y_h', res='mass', test_deriv='x',
    pde=UPG_FLUX, label='UPG flux', part='4/8: test x, flux y, h gradient',
    fun=lambda f_x, h, d_dy_h, jy: -f_x / h * d_dy_h * jy,
    der={'jy': lambda f_x, h, d_dy_h: -f_x / h * d_dy_h})

upg_y_flux_x = term(
    name='hans.mass.upg_y_flux_x', res='mass', test_deriv='y',
    pde=UPG_FLUX, label='UPG flux', part='5/8: test y, flux x',
    fun=lambda f_y, d_dx_jx: -f_y * d_dx_jx,
    der={'d_dx_jx': lambda f_y: -f_y})

upg_y_flux_y = term(
    name='hans.mass.upg_y_flux_y', res='mass', test_deriv='y',
    pde=UPG_FLUX, label='UPG flux', part='6/8: test y, flux y',
    fun=lambda f_y, d_dy_jy: -f_y * d_dy_jy,
    der={'d_dy_jy': lambda f_y: -f_y})

upg_y_flux_x_h = term(
    name='hans.mass.upg_y_flux_x_h', res='mass', test_deriv='y',
    pde=UPG_FLUX, label='UPG flux', part='7/8: test y, flux x, h gradient',
    fun=lambda f_y, h, d_dx_h, jx: -f_y / h * d_dx_h * jx,
    der={'jx': lambda f_y, h, d_dx_h: -f_y / h * d_dx_h})

upg_y_flux_y_h = term(
    name='hans.mass.upg_y_flux_y_h', res='mass', test_deriv='y',
    pde=UPG_FLUX, label='UPG flux', part='8/8: test y, flux y, h gradient',
    fun=lambda f_y, h, d_dy_h, jy: -f_y / h * d_dy_h * jy,
    der={'jy': lambda f_y, h, d_dy_h: -f_y / h * d_dy_h})

upg_x_storage = term(
    name='hans.mass.upg_x_storage', res='mass', test_deriv='x',
    pde=UPG_STORAGE, label='UPG storage', part='1/2: test x',
    fun=lambda f_x, rho, theta, rho_prev, theta_prev, dt: (
        -f_x * (rho * (1 - theta) - rho_prev * (1 - theta_prev)) / dt),
    der={
        'p': lambda f_x, drho_dp, theta, dt: -f_x * drho_dp * (1 - theta) / dt,
        'theta': lambda f_x, rho, dt: f_x * rho / dt,
    })

upg_y_storage = term(
    name='hans.mass.upg_y_storage', res='mass', test_deriv='y',
    pde=UPG_STORAGE, label='UPG storage', part='2/2: test y',
    fun=lambda f_y, rho, theta, rho_prev, theta_prev, dt: (
        -f_y * (rho * (1 - theta) - rho_prev * (1 - theta_prev)) / dt),
    der={
        'p': lambda f_y, drho_dp, theta, dt: -f_y * drho_dp * (1 - theta) / dt,
        'theta': lambda f_y, rho, dt: f_y * rho / dt,
    })

upg_x_squeeze = term(
    name='hans.mass.upg_x_squeeze', res='mass', test_deriv='x',
    pde=UPG_SQUEEZE, label='UPG squeeze', part='1/2: test x', note='not in EINM',
    fun=lambda f_x, rho, theta, h, h_prev, dt: -f_x * rho * (1 - theta) / h_prev * (h - h_prev) / dt,
    der={
        'p': lambda f_x, drho_dp, theta, h, h_prev, dt: (
            -f_x * drho_dp * (1 - theta) / h_prev * (h - h_prev) / dt),
        'theta': lambda f_x, rho, h, h_prev, dt: f_x * rho / h_prev * (h - h_prev) / dt,
    })

upg_y_squeeze = term(
    name='hans.mass.upg_y_squeeze', res='mass', test_deriv='y',
    pde=UPG_SQUEEZE, label='UPG squeeze', part='2/2: test y', note='not in EINM',
    fun=lambda f_y, rho, theta, h, h_prev, dt: -f_y * rho * (1 - theta) / h_prev * (h - h_prev) / dt,
    der={
        'p': lambda f_y, drho_dp, theta, h, h_prev, dt: (
            -f_y * drho_dp * (1 - theta) / h_prev * (h - h_prev) / dt),
        'theta': lambda f_y, rho, h, h_prev, dt: f_y * rho / h_prev * (h - h_prev) / dt,
    })

# -----------------------------------------------------------------------------
# OSS stabilization of theta (tau_a_x, tau_a_y, a_vec_x, a_vec_y frozen)
# -----------------------------------------------------------------------------

oss_x_theta_x = term(
    name='hans.mass.oss_x_theta_x', res='mass', test_deriv='x',
    pde=OSS, label='OSS', part='1/6: test x, theta x',
    fun=lambda tau_a_x, a_vec_x, d_dx_theta: tau_a_x * a_vec_x * d_dx_theta,
    der={'d_dx_theta': lambda tau_a_x, a_vec_x: tau_a_x * a_vec_x})

oss_x_theta_y = term(
    name='hans.mass.oss_x_theta_y', res='mass', test_deriv='x',
    pde=OSS, label='OSS', part='2/6: test x, theta y',
    fun=lambda tau_a_x, a_vec_y, d_dy_theta: tau_a_x * a_vec_y * d_dy_theta,
    der={'d_dy_theta': lambda tau_a_x, a_vec_y: tau_a_x * a_vec_y})

oss_x_xi = term(
    name='hans.mass.oss_x_xi', res='mass', test_deriv='x',
    pde=OSS, label='OSS', part='3/6: test x, xi',
    fun=lambda tau_a_x, xi: -tau_a_x * xi,
    der={'xi': lambda tau_a_x: -tau_a_x})

oss_y_theta_x = term(
    name='hans.mass.oss_y_theta_x', res='mass', test_deriv='y',
    pde=OSS, label='OSS', part='4/6: test y, theta x',
    fun=lambda tau_a_y, a_vec_x, d_dx_theta: tau_a_y * a_vec_x * d_dx_theta,
    der={'d_dx_theta': lambda tau_a_y, a_vec_x: tau_a_y * a_vec_x})

oss_y_theta_y = term(
    name='hans.mass.oss_y_theta_y', res='mass', test_deriv='y',
    pde=OSS, label='OSS', part='5/6: test y, theta y',
    fun=lambda tau_a_y, a_vec_y, d_dy_theta: tau_a_y * a_vec_y * d_dy_theta,
    der={'d_dy_theta': lambda tau_a_y, a_vec_y: tau_a_y * a_vec_y})

oss_y_xi = term(
    name='hans.mass.oss_y_xi', res='mass', test_deriv='y',
    pde=OSS, label='OSS', part='6/6: test y, xi',
    fun=lambda tau_a_y, xi: -tau_a_y * xi,
    der={'xi': lambda tau_a_y: -tau_a_y})

# -----------------------------------------------------------------------------
# Artificial diffusion (AD) and flux capturing (FC) of theta, frozen coefficients
# -----------------------------------------------------------------------------

ad_theta_x = term(
    name='hans.mass.ad_theta_x', res='mass', test_deriv='x',
    pde=AD, label='Artificial diffusion', part='1/2: x', note='|j| frozen',
    fun=lambda ad_alpha, jx, jy, d_dx_theta: ad_alpha * np.sqrt(jx ** 2 + jy ** 2 + 1e-30) * d_dx_theta,
    der={'d_dx_theta': lambda ad_alpha, jx, jy: ad_alpha * np.sqrt(jx ** 2 + jy ** 2 + 1e-30)})

ad_theta_y = term(
    name='hans.mass.ad_theta_y', res='mass', test_deriv='y',
    pde=AD, label='Artificial diffusion', part='2/2: y', note='|j| frozen',
    fun=lambda ad_alpha, jx, jy, d_dy_theta: ad_alpha * np.sqrt(jx ** 2 + jy ** 2 + 1e-30) * d_dy_theta,
    der={'d_dy_theta': lambda ad_alpha, jx, jy: ad_alpha * np.sqrt(jx ** 2 + jy ** 2 + 1e-30)})

fc_theta_x = term(
    name='hans.mass.fc_theta_x', res='mass', test_deriv='x',
    pde=FC, label='Flux capturing', part='1/2: x', note='fc_tau frozen',
    fun=lambda fc_tau, d_dx_theta: fc_tau * d_dx_theta,
    der={'d_dx_theta': lambda fc_tau: fc_tau})

fc_theta_y = term(
    name='hans.mass.fc_theta_y', res='mass', test_deriv='y',
    pde=FC, label='Flux capturing', part='2/2: y', note='fc_tau frozen',
    fun=lambda fc_tau, d_dy_theta: fc_tau * d_dy_theta,
    der={'d_dy_theta': lambda fc_tau: fc_tau})
