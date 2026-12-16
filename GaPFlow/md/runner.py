#
# Copyright 2026 Dan Waxman
#           2025-2026 Hannes Holey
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

import os
import sys
import warnings

PARALLEL = True

try:
    from mpi4py import MPI
except ImportError:
    PARALLEL = False

from GaPFlow.md._lammps import lammps  # noqa


def main():
    """Run a LAMMPS input file with the LAMMPS module of GaPFlow.

    Called by the processes spawned in :func:`run_parallel`, or directly
    to run prepared MD simulations as separate jobs, e.g.
    ``mpirun -n 4 python -m GaPFlow.md.runner in.run`` (in the data directory of the dataset).
    """

    comm = MPI.Comm.Get_parent() if PARALLEL else None
    spawned = comm is not None and comm != MPI.COMM_NULL

    run_serial(sys.argv[1])

    if spawned:
        comm.Barrier()
        comm.Free()


def run_parallel(fname, nworker):

    if PARALLEL:
        worker_file = os.path.abspath(__file__)

        sub_comm = MPI.COMM_SELF.Spawn(sys.executable,
                                       args=[worker_file, fname],
                                       maxprocs=nworker)

        # Wait for MD to complete and free spawned communicator
        sub_comm.Barrier()
        sub_comm.Free()

    else:
        warnings.warn("GaPFlow has been installed without parallel MD. Run serial instead...")
        run_serial(fname)


def run_serial(fname):

    nargs = ["-log", "log.lammps"]
    lmp = lammps.lammps(name='mpi', cmdargs=nargs)
    assert lmp.has_package('EXTRA-FIX'), "Lammps needs to be compiled with package 'EXTRA-FIX'"

    lmp.file(fname)


if __name__ == "__main__":
    # main is called by an individual spawned process for parallel MD runs
    main()
