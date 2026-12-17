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
import os
import subprocess
import sys

import pytest

from GaPFlow.md import _lammps
from GaPFlow.md._lammps import has_lammps, new_lammps, missing_packages, executable_path, LammpsNotFoundError
from GaPFlow.md.runner import PARALLEL

needs_lammps = pytest.mark.skipif(not has_lammps(), reason="GaPFlow installed without LAMMPS")


def show_info(lmp):
    print()
    print('OS:', lmp.get_os_info())
    print('Shared lib: ', lmp.lib._name)
    print('LAMMPS Version: ', lmp.version())
    print('MPI: ', lmp.has_mpi_support)
    print('mpi4py: ', lmp.has_mpi4py)
    print('packages: ', lmp.installed_packages)


@needs_lammps
@pytest.mark.skipif(not PARALLEL, reason="Evaluate only for parallel implementations")
def test_lammps_parallel():

    lmp = new_lammps(cmdargs=['-log', 'none', "-screen", 'none'])

    show_info(lmp)

    assert lmp.has_mpi_support
    assert lmp.has_mpi4py
    assert 'MANYBODY' in lmp.installed_packages
    assert 'MOLECULE' in lmp.installed_packages
    assert 'EXTRA-FIX' in lmp.installed_packages

    lmp.close()


@needs_lammps
def test_lammps_serial():

    lmp = new_lammps(cmdargs=['-log', 'none', "-screen", 'none'])

    show_info(lmp)

    assert 'MANYBODY' in lmp.installed_packages
    assert 'MOLECULE' in lmp.installed_packages
    assert 'EXTRA-FIX' in lmp.installed_packages

    lmp.close()


def test_missing_lammps(monkeypatch):
    """Without LAMMPS, creating an instance fails with installation instructions."""
    import GaPFlow.md._lammps as _lammps
    monkeypatch.setattr(_lammps, 'lammps', None)

    with pytest.raises(LammpsNotFoundError, match='--no-binary GaPFlow'):
        new_lammps()

    # MD setups fail early, before any MD run is prepared
    from GaPFlow.md import LennardJones
    with pytest.raises(LammpsNotFoundError):
        LennardJones({'ncpu': 1})


@needs_lammps
def test_required_packages():
    lmp = new_lammps(cmdargs=['-log', 'none', "-screen", 'none'])
    assert missing_packages(lmp) == []
    lmp.close()


@pytest.mark.skipif(executable_path() is None, reason="LAMMPS executable not installed (no installation from source)")
def test_executable():
    """gpf_lmp runs the LAMMPS executable built with GaPFlow, which finds its library without LD_LIBRARY_PATH."""
    env = {k: v for k, v in os.environ.items() if k != 'LD_LIBRARY_PATH'}
    out = subprocess.run([sys.executable, '-c', 'from GaPFlow.md._lammps import main; main()', '-h'],
                         capture_output=True, text=True, env=env)
    assert out.returncode == 0, out.stderr
    assert 'Large-scale Atomic/Molecular Massively Parallel Simulator' in out.stdout
    assert all(pkg in out.stdout for pkg in ('EXTRA-FIX', 'MANYBODY', 'MOLECULE'))


def test_executable_missing(monkeypatch):
    monkeypatch.setattr(_lammps, 'executable_path', lambda: None)
    with pytest.raises(SystemExit, match='--no-binary GaPFlow'):
        _lammps.main()


def test_location_warning(tmp_path):
    """Warning if the library loaded by Python is not next to the executable."""
    venv, other = tmp_path / 'venv', tmp_path / 'other'
    venv.mkdir()
    other.mkdir()

    assert _lammps.location_warning(str(venv / 'liblammps_mpi.so'), str(venv / 'lmp_mpi')) is None
    assert _lammps.location_warning(str(venv / 'liblammps_mpi.so'), None) is None
    assert _lammps.location_warning('liblammps_mpi.so', str(venv / 'lmp_mpi')) is None  # path unknown

    warning = _lammps.location_warning(str(other / 'liblammps_mpi.so'), str(venv / 'lmp_mpi'))
    assert 'different directories' in warning and str(other) in warning and str(venv) in warning
