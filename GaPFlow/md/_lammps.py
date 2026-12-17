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

"""LAMMPS Python module used by GaPFlow.

GaPFlow uses, in this order,

1. the LAMMPS library built together with GaPFlow (installation from source,
   ``pip install --no-binary GaPFlow GaPFlow[parallel]``), with the vendored
   Python bindings in ``GaPFlow._vendor.lammps``,
2. an installed LAMMPS Python module (``import lammps``), e.g. from a cluster
   module, conda-forge, or an own LAMMPS build.

The wheels on PyPI do not contain LAMMPS. Without LAMMPS, GaPFlow runs without
MD simulations (e.g. with mock MD data or existing training data), and
:func:`new_lammps` raises a :class:`LammpsNotFoundError`.
"""
import ctypes
import importlib.util
import os
import platform
import sys

from importlib.metadata import distribution, PackageNotFoundError

# Packages GaPFlow's MD setups need
REQUIRED_PACKAGES = ('EXTRA-FIX', 'MANYBODY', 'MOLECULE')

_INSTALL_HINT = (
    "GaPFlow needs LAMMPS (with the packages " + ", ".join(REQUIRED_PACKAGES) + ") to run MD simulations.\n"
    "Either install GaPFlow from source, which builds LAMMPS (MPI needs to be installed):\n"
    "    pip install --no-binary GaPFlow GaPFlow[parallel]\n"
    "or provide a LAMMPS Python module ('import lammps'), e.g. from your cluster, conda-forge, or an own build."
)


class LammpsNotFoundError(ImportError):
    """Raised when MD simulations need LAMMPS, but no LAMMPS is available."""


def _installed_package_root(pkg_name: str) -> str | None:
    try:
        dist = distribution(pkg_name)
    except PackageNotFoundError:
        return None

    # Find where the package files live
    for file in dist.files or []:
        if file.parts and file.parts[0] == pkg_name:
            return os.path.join(dist.locate_file(file).parents[len(file.parts) - 1])
    return None


def _shared_library_names():
    system = platform.system()
    if system == "Linux":
        return ["liblammps.so", "liblammps_mpi.so"]
    if system == "Darwin":
        return ["liblammps.dylib", "liblammps_mpi.dylib"]
    if system == "Windows":
        return ["liblammps.dll", "liblammps_mpi.dll"]
    return []


def _vendored_dir() -> str | None:
    """Installation directory of the LAMMPS library built with GaPFlow."""
    root = _installed_package_root("GaPFlow")
    return None if root is None else os.path.join(root, "GaPFlow", "_vendor", "lammps")


def _load_vendored():
    """The vendored LAMMPS Python bindings, if the LAMMPS library was built with GaPFlow (else None)."""
    lib_dir = _vendored_dir()
    if lib_dir is None:
        return None

    for name in _shared_library_names():
        lib_path = os.path.join(lib_dir, name)
        if os.path.exists(lib_path):
            # The bindings load the library from their own directory, or by name (e.g. from LD_LIBRARY_PATH)
            # if it is not there (editable installs). Preload it only in the first case, a second copy of
            # the library in the process crashes at exit.
            spec = importlib.util.find_spec("GaPFlow._vendor.lammps")
            bindings_dir = os.path.dirname(spec.origin) if spec is not None and spec.origin else None
            if bindings_dir is not None and os.path.samefile(bindings_dir, lib_dir):
                if platform.system() == "Windows":
                    # Required on Python >= 3.8
                    os.add_dll_directory(lib_dir)
                    ctypes.WinDLL(lib_path)
                else:
                    ctypes.CDLL(lib_path, mode=ctypes.RTLD_GLOBAL)

            # Import the Python bindings after the library is loaded
            from GaPFlow._vendor import lammps as module
            return module

    return None


def _load_external():
    """An installed LAMMPS Python module (else None)."""
    try:
        import lammps as module
    except ImportError:
        return None
    return module if hasattr(module, "lammps") else None


lammps = _load_vendored()
SOURCE = "GaPFlow" if lammps is not None else None
if lammps is None:
    lammps = _load_external()
    SOURCE = "external" if lammps is not None else None

# Names of the shared library to try ('mpi' loads liblammps_mpi, '' loads liblammps)
_NAMES = ("mpi",) if SOURCE == "GaPFlow" else ("", "mpi")


def has_lammps() -> bool:
    """Whether a LAMMPS Python module is available."""
    return lammps is not None


def require_lammps() -> None:
    """Raise a :class:`LammpsNotFoundError` with installation instructions if no LAMMPS is available."""
    if lammps is None:
        raise LammpsNotFoundError(_INSTALL_HINT)


def new_lammps(cmdargs=None):
    """Create a LAMMPS instance.

    Parameters
    ----------
    cmdargs : list of str, optional
        Command line arguments of LAMMPS.

    Raises
    ------
    LammpsNotFoundError
        If no LAMMPS is available.
    """
    require_lammps()

    error = None
    for name in _NAMES:
        try:
            return lammps.lammps(name=name, cmdargs=cmdargs)
        except OSError as err:
            error = err

    hint = _INSTALL_HINT
    if SOURCE == "GaPFlow":
        # Bindings outside of the library directory (editable install), which they load by name
        hint += f"\nFor editable installs, add {_vendored_dir()} to LD_LIBRARY_PATH."
    raise LammpsNotFoundError(f"{hint}\n(Loading the LAMMPS library failed: {error})")


def executable_path() -> str | None:
    """Path of the LAMMPS executable built with GaPFlow (lmp_mpi), None if not installed."""
    lib_dir = _vendored_dir()
    if lib_dir is None:
        return None
    path = os.path.join(lib_dir, "lmp_mpi")
    return path if os.path.isfile(path) and os.access(path, os.X_OK) else None


def main():
    """Run the LAMMPS executable built with GaPFlow (command gpf_lmp), e.g. ``mpirun -n 4 gpf_lmp -in in.run``."""
    path = executable_path()
    if path is None:
        sys.exit("The LAMMPS executable is only installed when GaPFlow is installed from source:\n"
                 "    pip install --no-binary GaPFlow GaPFlow[parallel]")
    os.execv(path, [path] + sys.argv[1:])


def library_path(lmp) -> str:
    """Path of the LAMMPS shared library loaded by a LAMMPS instance.

    Libraries loaded by name (e.g. via LD_LIBRARY_PATH) are looked up in the
    memory map of the process (Linux), otherwise the name is returned.
    """
    name = lmp.lib._name
    if os.path.isabs(name):
        return os.path.realpath(name)

    maps = "/proc/self/maps"
    if os.path.exists(maps):
        base = os.path.basename(name)
        with open(maps) as f:
            for line in f:
                path = line.split()[-1]
                if os.path.basename(path).startswith(base):
                    return path

    return name


def location_warning(lib_path: str, exe_path: str | None) -> str | None:
    """Warning if the LAMMPS library loaded by Python and the LAMMPS executable are in different directories.

    The executable loads the library next to it, unless LD_LIBRARY_PATH points to another one.
    Python and the executable (e.g. in jobs for the initial database) then use different
    LAMMPS libraries, possibly from different builds.
    """
    if exe_path is None or not os.path.isabs(lib_path):
        return None

    lib_dir = os.path.dirname(os.path.realpath(lib_path))
    exe_dir = os.path.dirname(os.path.realpath(exe_path))
    if lib_dir == exe_dir:
        return None

    return (f"Warning: the LAMMPS library ({lib_dir}) and the LAMMPS executable ({exe_dir}) are in\n"
            "different directories, so Python and the executable may use different LAMMPS libraries.\n"
            "Check LD_LIBRARY_PATH (for editable installs, set it to the directory of the executable).")


def missing_packages(lmp) -> list[str]:
    """Packages needed by GaPFlow that a LAMMPS instance does not have."""
    return [pkg for pkg in REQUIRED_PACKAGES if not lmp.has_package(pkg)]
