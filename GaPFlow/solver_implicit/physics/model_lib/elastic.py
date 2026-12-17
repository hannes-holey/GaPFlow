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
"""Elastic deformation of the gap for the model `h`."""
from typing import Callable, Tuple, TYPE_CHECKING

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from ....topography import ElasticDeformation

if TYPE_CHECKING:
    from ....parallel import DomainDecomposition

NDArray = npt.NDArray[np.floating]


def make_elastic_deformation(domain: "DomainDecomposition", prop: dict) -> Tuple[Callable, NDArray]:
    """Deformation of an elastic half space (collective).

    Parameters
    ----------
    domain : DomainDecomposition
        Domain.
    prop : dict
        Reads `prop['elastic']`: `E`, `v` and optionally `n_images`, `thickness`, `reference_point`,
        `turn_off_reference`.

    Returns
    -------
    defo_fun : Callable
        `defo_fun(p)`: deformation for the pressure p, both local arrays incl. ghosts. Collective, for a model with
        `pointwise=False, layout='local'`. Not fully periodic: zero at the reference point.
    G3 : NDArray
        Deformation around a node with unit pressure, shape (3, 3), see `FEMSolver.set_elastic_Green`.
    """
    elastic = prop['elastic']
    half_space = ElasticDeformation(
        E=elastic['E'], v=elastic['v'], alpha_underrelax=1.0,
        n_images=elastic.get('n_images', 10), decomp=domain, thickness=elastic.get('thickness'))
    shift = half_space.periodicity != 'full' and not elastic.get('turn_off_reference', False)
    at_reference = _reference_value(domain, elastic.get('reference_point', 'corner'))
    field = domain.fc.real_field('elastic_deformation', 1, 'pixel')

    def defo_fun(p: NDArray) -> NDArray:
        if shift:
            p = p - at_reference(p)
        u = half_space.get_deformation(p)
        if shift:
            u = u - at_reference(u)
        a = field.pg[0]
        a[:] = u
        domain.exchange_ghosts(field)
        for ghost, inner in domain.physical_ghosts(1):
            a[ghost] = a[inner]
        return a.copy()

    return defo_fun, _impulse_response(domain, half_space)


def make_einm_factor(G3: NDArray) -> Callable:
    """Total derivative dp_zz/dp including the feedback p_zz -> h -> p_zz at the same node, for
    `FEMSolver.set_elastic_Green` and a model `p_zz(p, h, ...)`. Set it with `differentiate=False`.

    From dh/dp = G (dp_zz_dp + dp_zz_dh dh/dp). The limit 0.2 is reached if the surfaces jump into contact.
    """
    G = float(G3[1, 1])

    def einm_factor(dp_zz_dp, dp_zz_dh):
        return dp_zz_dp / jnp.maximum(1. - G * dp_zz_dh, 0.2)
    return einm_factor


def _reference_value(domain: "DomainDecomposition", point) -> Callable:
    """Function that returns the value of a local array at the reference point on all ranks."""
    comm = domain.comm
    nx, ny = domain.nb_domain_grid_pts
    ref = np.array({'corner': (0, 0), 'center': (nx // 2, ny // 2)}[point] if isinstance(point, str) else point)
    local = ref - np.array(domain.subdomain_locations)
    owner = comm.allgather(bool(np.all((local >= 0) & (local < domain.nb_subdomain_grid_pts)))).index(True)
    i, j = local + 1

    def at_reference(a: NDArray) -> float:
        return comm.bcast(float(a[i, j]) if domain.rank == owner else None, root=owner)
    return at_reference


def _impulse_response(domain: "DomainDecomposition", half_space: ElasticDeformation) -> NDArray:
    p = np.zeros(domain.local_shape_padded)
    ix, iy = p.shape[0] // 2, p.shape[1] // 2
    if domain.rank == 0:
        p[ix, iy] = 1.0
    u = half_space.get_deformation(p)
    return domain.comm.bcast(u[ix - 1:ix + 2, iy - 1:iy + 2], root=0)
