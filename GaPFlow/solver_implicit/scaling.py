#
# Copyright 2025 Christoph Huber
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
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#

# flake8: noqa: W503

"""Linear system scaling for Taylor-Hood Q2Q1 FEM solver conditioning."""

from dataclasses import dataclass
from typing import List, Tuple, TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from ..parallel import MPI

if TYPE_CHECKING:
    from .assembly import Assembly

NDArray = npt.NDArray[np.floating]


@dataclass
class ScalingInfo:
    """Precomputed scaling factors for linear system conditioning.

    Transforms J·dq = -R into J*·dq* = -R* where all entries are O(1).

    Transformation:
        J*[i,j] = J[i,j] · D_C[j] / D_R[i]
        R*[i]   = R[i] / D_R[i]
        dq[j]   = dq*[j] · D_C[j]
    """
    coo_scale: NDArray
    rhs_scale: NDArray
    sol_scale: NDArray

    def scale_system(self, M_coo: NDArray,
                     R: NDArray) -> Tuple[NDArray, NDArray]:
        return M_coo * self.coo_scale, R / self.rhs_scale

    def unscale_solution(self, dq_scaled: NDArray) -> NDArray:
        return dq_scaled * self.sol_scale


def build_scaling_from_blocks(
    M_coo: NDArray,
    variables: List[str],
    residuals: List[str],
    assembly: "Assembly",
    n_iter: int = 10,
) -> ScalingInfo:
    """Ruiz equilibration on the block-norm matrix.

    Treats each (residual, variable) block as a single scalar entry equal to
    its Frobenius norm, then runs Ruiz iterations on this small (nr x nv) matrix
    until the max entry in every row and column is 1.

    Each iteration:
        D_R[i] *= sqrt(max_j B[i,j])
        D_C[j] *= sqrt(max_i B[i,j])
        B[i,j] /= D_R[i] * D_C[j]   (applied cumulatively via the accumulators)
    """
    asm = assembly
    nr = len(residuals)
    nv = len(variables)
    res_idx = {r: i for i, r in enumerate(residuals)}
    var_idx = {v: i for i, v in enumerate(variables)}

    # Build per-block Frobenius norms and COO block index arrays
    block_norms = np.zeros((nr, nv), dtype=np.float64)
    r_blk = np.empty(len(M_coo), dtype=np.int32)
    v_blk = np.empty(len(M_coo), dtype=np.int32)
    for (res, var), block in asm.block_order.items():
        s = block['nnz_idx_start']
        n = block['nb_nnz']
        ri, vi = res_idx[res], var_idx[var]
        r_blk[s:s + n] = ri
        v_blk[s:s + n] = vi
        block_norms[ri, vi] = np.linalg.norm(M_coo[s:s + n])

    # Global norms: all ranks need the same scaling factors
    comm = asm.grid_idx.decomp.comm
    block_norms = np.sqrt(comm.allreduce(block_norms**2, op=MPI.SUM))

    # Ruiz iterations on the block-norm matrix
    D_R = np.ones(nr, dtype=np.float64)
    D_C = np.ones(nv, dtype=np.float64)
    B = block_norms.copy()
    for _ in range(n_iter):
        row_max = np.where(B.max(axis=1) > 0, B.max(axis=1), 1.0)
        col_max = np.where(B.max(axis=0) > 0, B.max(axis=0), 1.0)
        sr = np.sqrt(row_max)
        sc = np.sqrt(col_max)
        D_R *= sr
        D_C *= sc
        B /= np.outer(sr, sc)

    # Follow ScalingInfo convention: J*[i,j] = J[i,j] * D_C[j] / D_R[i]
    # so coo_scale = D_C[var] / D_R[res], rhs_scale = D_R, sol_scale = D_C,
    # and dq = dq* * D_C (unscale_solution multiplies by sol_scale).
    coo_scale = D_C[v_blk] / D_R[r_blk]

    # RHS scale: D_R per residual DOF
    rhs_scale = D_R[asm.rhs_res_block_idx]

    # Solution unscale: D_C per variable DOF
    sol_scale = D_C[asm.rhs_res_block_idx]

    return ScalingInfo(
        coo_scale=coo_scale,
        rhs_scale=rhs_scale,
        sol_scale=sol_scale,
    )
