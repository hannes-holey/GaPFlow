#
# Copyright 2026 Hannes Holey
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
from .md._lammps import has_lammps, new_lammps, missing_packages, library_path, SOURCE, LammpsNotFoundError
from .md import _lammps
import os
import muGrid
import GaPFlow


def show_info():

    print(10 * "=")
    print('GaPFlow')
    print(10 * "=")

    print("Version:", GaPFlow.__version__)

    print()
    print(10 * "=")
    print('LAMMPS')
    print(10 * "=")

    if not has_lammps():
        print('Not found (needed for MD simulations).')
        print('Install GaPFlow from source with LAMMPS: pip install --no-binary GaPFlow GaPFlow[parallel]')
        print("or provide a LAMMPS Python module ('import lammps').")
    else:
        try:
            lmp = new_lammps(cmdargs=['-log', 'none', "-screen", 'none'])
        except LammpsNotFoundError as err:
            print(err)
        else:
            print('Source:', 'built with GaPFlow' if SOURCE == 'GaPFlow' else 'external LAMMPS Python module')
            print('Version:', lmp.version())
            lib_path = library_path(lmp)
            exe_path = _lammps.executable_path()
            print('Shared lib:', lib_path)
            print('Python module:', os.path.dirname(_lammps.lammps.__file__))
            print('Executable:', exe_path or '- (only with installations from source)')
            print('MPI:', lmp.has_mpi_support)
            print('mpi4py:', lmp.has_mpi4py)
            print('Packages:', lmp.installed_packages)
            missing = missing_packages(lmp)
            if missing:
                print('Missing packages:', missing)
            warning = _lammps.location_warning(lib_path, exe_path)
            if warning:
                print(warning)
            lmp.close()

    print()
    print(10 * "=")
    print('muGrid')
    print(10 * "=")

    print("Version:", muGrid.__version__)
    print('NetCDF4:', muGrid.has_netcdf)
    print('MPI:', muGrid.has_mpi)


def main():
    show_info()


if __name__ == "__main__":
    main()
