#
# Copyright 2025-2026 Hannes Holey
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

"""
Flux and source term contributions for numerical integration.

This module contains functions that construct flux and source term vectors for the
time integration of the gap-averaged balance equations. These functions are called
from :class:`GaPFlow.Problem` instances.
"""

from typing import Tuple
import numpy as np
import numpy.typing as npt


def predictor_corrector(
    q: npt.NDArray[np.floating],
    p: npt.NDArray[np.floating],
    tau: npt.NDArray[np.floating],
    direction: int,
    p_yy: npt.NDArray[np.floating] | None = None
) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """
    Compute predictor–corrector fluxes for a 2D conservation law system.

    Combines hyperbolic (advective) and diffusive flux contributions, applying
    a directional shift to evaluate flux gradients.

    Parameters
    ----------
    q : ndarray
        Density array of shape (3, nx, ny).
    p : ndarray
        Pressure field of shape (nx, ny). With anisotropic normal stresses,
        the lateral normal stress in x direction (xx).
    tau : ndarray
        Gap-averaged viscous stress tensor components of shape (3, nx, ny).
    direction : int
        Direction of finite difference shift: +1 (upwind) or -1 (downwind).
    p_yy : ndarray, optional
        Lateral normal stress in y direction (yy). Equal to `p` if not given.

    Returns
    -------
    flux_x : ndarray
        Flux contribution along the x-direction.
    flux_y : ndarray
        Flux contribution along the y-direction.
    """
    FxH, FyH = hyperbolicFlux(q, p, p_yy)
    FxD, FyD = diffusiveFlux(q, tau)

    Fx = FxH + FxD
    Fy = FyH + FyD

    flux_x = -direction * (np.roll(Fx, direction, axis=1) - Fx)
    flux_y = -direction * (np.roll(Fy, direction, axis=2) - Fy)

    return flux_x, flux_y


def source(
    q: npt.NDArray[np.floating],
    h: npt.NDArray[np.floating],
    stress: npt.NDArray[np.floating],
    stress_lower: npt.NDArray[np.floating],
    stress_upper: npt.NDArray[np.floating],
    pressure: npt.NDArray[np.floating] | None = None,
    pressure_wall: npt.NDArray[np.floating] | None = None,
) -> npt.NDArray[np.floating]:
    """
    Compute the source term for the gap-averaged balance equations.

    See Eq. (11) in [1]_.

    References
    ----------
    .. [1] Holey, H., Codrigani, A., Gumbsch, P. & Pastewka, L. (2022).
           Height‐Averaged Navier–Stokes Solver for Hydrodynamic Lubrication
           Tribology Letters 70
           https://doi.org/10.1007/s11249-022-01576-5

    Parameters
    ----------
    q : ndarray
        Density array of shape (3, nx, ny).
    h : ndarray
        Geometry array of the same shape as `q`. Contains gap height and gradients.
    stress : ndarray
        Gap-averaged viscous stress tensor components (xx, yy, xy) of shape (3, nx, ny).
    stress_lower : ndarray
        Viscous stress tensor components at the lower wall (xx, yy, zz, yz, xz, xy)
        of shape (6, nx, ny).
    stress_upper : ndarray
        Viscous stress tensor components at the upper wall, as `stress_lower`.
    pressure : ndarray, optional
        Gap-averaged lateral normal pressure (xx, yy) of shape (2, nx, ny).
    pressure_wall : ndarray, optional
        Wall normal pressure (zz) of shape (nx, ny). It is used as the pressure part
        of all normal components (xx, yy, zz) of the wall stress tensor, i.e. it
        replaces the lateral pressures at the wall, which are not known (see Notes).

    Returns
    -------
    out : ndarray
        Computed source term of the same shape as `q`.

    Notes
    -----
    Eq. (11) holds for the full stress, sigma = tau - p I. Each momentum component
    contains the difference between the gap-averaged stress and the stress at the
    sloped upper wall, e.g. (sigma_xx,avg - sigma_xx,upper) dh/dx. For an isotropic
    pressure, the pressure parts of this difference cancel and only the viscous
    stresses remain; this is used if `pressure` or `pressure_wall` is None. If the
    gap-averaged lateral pressure differs from the wall normal pressure, the
    pressure parts add -(p_xx - p_zz) dh/dx / h and -(p_yy - p_zz) dh/dy / h.
    Without them, a gap-dependent normal stress difference (e.g. p_xx - p_zz ~ 1/h)
    would drive a flow in a fluid at rest.

    The lateral pressures at the wall (p_xx, p_yy) are not measured: the MD data
    contains only their gap averages and the wall tractions. They are replaced by
    the wall normal pressure p_zz. To first order in the slope s = dh/dx, this is
    exact if the upper-wall shear stress is the tangential traction in the frame
    of the sloped wall (sigma_nt), as measured in the MD cell. The x-force of the
    fluid on the upper wall (normal n ~ (-s, 0, 1)) is

        sigma_xz - s sigma_xx,wall = sigma_nt - s sigma_nn,

    with the wall normal stress sigma_nn ~ sigma_zz. So p_zz together with sigma_nt
    gives the correct force without knowing sigma_xx at the wall.
    """
    out = np.zeros_like(q)

    # Full stresses: viscous part minus pressure part (normal components only)
    sigma = np.array(stress, dtype=float)
    sigma_lower = np.array(stress_lower, dtype=float)
    sigma_upper = np.array(stress_upper, dtype=float)
    if pressure is not None and pressure_wall is not None:
        sigma[:2] -= pressure
        sigma_lower[:3] -= pressure_wall
        sigma_upper[:3] -= pressure_wall

    # Origin bottom, wall velocities baked into stress tensors
    out[0] = (-q[1] * h[1] - q[2] * h[2]) / h[0]

    out[1] = ((sigma[0] - sigma_upper[0]) * h[1] +  # noqa: W504
              (sigma[2] - sigma_upper[5]) * h[2] +  # noqa: W504
              sigma_upper[4] - sigma_lower[4]) / h[0]

    out[2] = ((sigma[2] - sigma_upper[5]) * h[1] +  # noqa: W504
              (sigma[1] - sigma_upper[1]) * h[2] +  # noqa: W504
              sigma_upper[3] - sigma_lower[3]) / h[0]

    return out


def hyperbolicFlux(
    q: npt.NDArray[np.floating],
    p_xx: npt.NDArray[np.floating],
    p_yy: npt.NDArray[np.floating] | None = None
) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """
    Compute hyperbolic (advective) fluxes for the conservation equations.

    Parameters
    ----------
    q : ndarray
        Density array of shape (3, nx, ny).
    p_xx : ndarray
        Pressure field of shape (nx, ny). With anisotropic normal stresses,
        the lateral normal stress in x direction (xx).
    p_yy : ndarray, optional
        Lateral normal stress in y direction (yy). Equal to `p` if not given.

    Returns
    -------
    Fx : ndarray
        Flux components along the x-direction.
    Fy : ndarray
        Flux components along the y-direction.
    """
    Fx = np.zeros_like(q)
    Fy = np.zeros_like(q)

    # x-direction fluxes
    Fx[0] = q[1]
    Fx[1] = p_xx

    # y-direction fluxes
    Fy[0] = q[2]
    Fy[2] = p_xx if p_yy is None else p_yy

    return Fx, Fy


def diffusiveFlux(
    q: npt.NDArray[np.floating],
    tau: npt.NDArray[np.floating]
) -> Tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """
    Compute diffusive (viscous) flux components.

    Parameters
    ----------
    q : ndarray
        Density array of shape (3, nx, ny).
    tau : ndarray
        Gap-averaged viscous stress tensor components of shape (3, nx, ny).

    Returns
    -------
    Dx : ndarray
        Diffusive flux along x-direction.
    Dy : ndarray
        Diffusive flux along y-direction.
    """
    Dx = np.zeros_like(q)
    Dy = np.zeros_like(q)

    Dx[1] = tau[0]
    Dx[2] = tau[2]

    Dy[1] = tau[2]
    Dy[2] = tau[1]

    return Dx, Dy
