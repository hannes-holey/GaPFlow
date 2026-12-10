#
# Copyright 2025 Hannes Holey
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
import numpy as np
from scipy.signal import find_peaks
from scipy.constants import N_A

from ..db import wall_outputs_to_Y


def _get_MPI_grid(Natoms, size, max_cpu, atoms_per_core=1000):
    """Estimate a suitable MPI processor grid.

    Parameters
    ----------
    Natoms : int
        Total number of atoms
    size : int
        Lateral size parameter
    max_cpu : int
        Maximum available processors
    atoms_per_core : float, optional
        Approximate minimum number of atoms per core (the default is 1000)

    Returns
    -------
    tuple
        Cartesian processor grid (int, int, int)
    """

    ncpus = min(max_cpu, Natoms // atoms_per_core)

    ny = size // 2 + size % 2
    if max_cpu < ny**2:
        ny = 1
        nx = 1
    else:
        nx = ny

    nz = max(ncpus // (nx * ny), 1)

    return (nx, ny, nz)


def _is_prime(n: int) -> bool:
    """Return True if n is a prime number, otherwise False."""
    if n <= 1:
        return False
    if n <= 3:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False

    i = 5
    while i * 2 <= n:   # equivalent to i <= sqrt(n) but avoids importing math
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def sanitize_num_cpus(n, max_cpu):
    """
    Avoid prime number processor counts or numbers whose
    only factorization is (1, m, p) where m and p are prime.

    Parameters
    ----------
    n : int
        Estimated optimal number of processors

    Returns
    -------
    int
        Sanitized number whith reasonable factorization for MPI grid.
    """

    # n should be larger than 0
    n = max(1, n)

    # We may increase the number for more than double digit cpu counts
    if n + 1 <= max_cpu and n > 9:
        n += 1

    # but should not be larger than the max number requestes
    n = min(n, max_cpu)

    for m in range(n, 3, -1):

        if _is_prime(m):
            continue
        if m > 13 and m % 2 == 0 and _is_prime(m // 2):
            continue
        if m > 14 and m % 3 == 0 and _is_prime(m // 3):
            continue
        if m > 24 and m % 5 == 0 and _is_prime(m // 5):
            continue
        if m > 48 and m % 7 == 0 and _is_prime(m // 7):
            continue

        return m

    return n


def read_wall_outputs(fname='stress_wall.dat', sf=1.):
    """Mean and standard error of the stresses on each wall.

    Parameters
    ----------
    fname : str, optional
        Time series of the wall stresses (fix ave/time). Columns: step, normal
        pressure (lower wall), xz shear stress (lower), pressure (upper), xz
        shear stress (upper), and in 2D the yz shear stresses (lower, upper).
    sf : float, optional
        Scale factor to the stress unit of GaPFlow.

    Returns
    -------
    dict
        For 'bottom' and 'top', a dict with the components 'zz' (normal pressure,
        positive in compression), 'xz' and 'yz' (zero in 1D), each a dict with
        'mean' and 'stderr' (the layout of README schema version 2).
    """
    md_data = np.loadtxt(fname, ndmin=2) * sf
    columns = {'bottom': {'zz': 1, 'xz': 2, 'yz': 5}, 'top': {'zz': 3, 'xz': 4, 'yz': 6}}

    out = {}
    for wall, components in columns.items():
        out[wall] = {}
        for name, col in components.items():
            if col < md_data.shape[1]:
                timeseries = md_data[:, col]
                out[wall][name] = {'mean': float(np.mean(timeseries)),
                                   'stderr': float(np.sqrt(variance_of_mean(timeseries)))}
            else:
                out[wall][name] = {'mean': 0., 'stderr': 0.}

    return out


def read_output_files(fname='stress_wall.dat', sf=1.):
    """The 13 GaPFlow outputs and their standard errors from the wall stress time series
    (see ``read_wall_outputs`` and ``GaPFlow.db.wall_outputs_to_Y``)."""
    return wall_outputs_to_Y(read_wall_outputs(fname, sf))


def read_gap_stress(gap_height,
                    fname='stress_sum.dat',
                    density_file='profile.dens.fluid.dat',
                    vx_file='profile.vx.fluid.dat',
                    vy_file='profile.vy.fluid.dat'):
    """Gap-averaged lateral normal stresses (xx, yy) of the fluid in GaPFlow units.

    The gap average is the sum of the per-atom stresses (times volume) of all
    fluid atoms, divided by the area and the gap height, i.e. the lateral force
    per width carried by the fluid divided by the gap height. The kinetic part
    of the per-atom stress includes the streaming velocity, whose contribution
    (the z-integral of density times velocity squared) is removed from the mean.

    Parameters
    ----------
    gap_height : float
        Measured gap height (A).
    fname : str, optional
        Time series of the sums of the kinetic and virial parts of the per-atom
        stresses (atm A^3) over all fluid atoms (columns: step, kinetic xx, yy, zz,
        virial xx, yy, zz, area).
    density_file, vx_file, vy_file : str, optional
        z profiles (fix ave/chunk) of the fluid density (g/cm^3) and velocities (A/fs).

    Returns
    -------
    numpy.ndarray
        Gap averages of the lateral normal stresses (xx, yy), positive in compression.
    numpy.ndarray
        Their standard errors.
    """
    unit = 1e-3 / N_A / 1e-10 / 1e-30  # g/mol/A/fs^2 in Pa
    atm = 101325. / unit

    sums = np.loadtxt(fname, ndmin=2)
    area = sums[0, -1]

    z, _, dens = np.loadtxt(density_file, unpack=True, skiprows=4)[1:]
    vx = np.loadtxt(vx_file, skiprows=4)[:, 3]
    vy = np.loadtxt(vy_file, skiprows=4)[:, 3]
    density = dens * N_A * 1e-24  # from g/cm^3 to g/mol/A^3
    dz = z[1] - z[0]

    Y = np.zeros(2)
    Yerr = np.zeros(2)
    for i, v in enumerate((vx, vy)):
        # LAMMPS stress is negative under compression
        timeseries = -(sums[:, 1 + i] + sums[:, 4 + i]) / (area * gap_height) * atm
        streaming = np.sum(density * v**2) * dz / gap_height
        Y[i] = np.mean(timeseries) - streaming
        Yerr[i] = np.sqrt(variance_of_mean(timeseries))

    return Y, Yerr


def read_output_files_X(X):

    density_fluid_file = 'profile.dens.fluid.dat'
    density_solid_file = 'profile.dens.solid.dat'
    vx_fluid_file = 'profile.vx.fluid.dat'
    vy_fluid_file = 'profile.vy.fluid.dat'

    _, zdf, _, dens_f = np.loadtxt(density_fluid_file, unpack=True, skiprows=4)
    _, zds, _, dens_s = np.loadtxt(density_solid_file, unpack=True, skiprows=4)
    _, zvx, _, vx = np.loadtxt(vx_fluid_file, unpack=True, skiprows=4)
    _, zvy, _, vy = np.loadtxt(vy_fluid_file, unpack=True, skiprows=4)

    # Actual gap height (from density profile)
    zmin, zmax = _limits_from_nonzero(zdf, dens_f, zds, dens_s)

    gap_height = zmax - zmin

    # Actual fluid density
    mask = np.logical_and(zdf > zmin, zdf < zmax)
    density = np.mean(dens_f[mask]) * N_A * 1e-24  # from g/cm^3 to g/mol/A^3

    # Flux correction (from density and gap)
    j_fac = (density / X[0]) / (gap_height / X[3])

    # overwrite input data
    X = X.at[0].set(density)
    X = X.at[1].multiply(j_fac)
    X = X.at[2].multiply(j_fac)
    X = X.at[3].set(gap_height)

    return X


def _limits_from_peaks(z_fluid, dens_fluid, z_solid, dens_solid):

    # Outermost fluid maxima
    fluid_peaks, _ = find_peaks(dens_fluid)
    zmin_f = z_fluid[fluid_peaks[0]]
    zmax_f = z_fluid[fluid_peaks[-1]]

    # Innermost solid maxima
    nz = len(z_solid)
    solid_peaks_l, _ = find_peaks(dens_solid[:nz // 2])
    solid_peaks_u, _ = find_peaks(dens_solid[nz // 2:])
    zmin_s = z_solid[:nz // 2][solid_peaks_l[-1]]
    zmax_s = z_solid[nz // 2:][solid_peaks_u[0]]

    # Combined
    zmin = (zmin_s + zmin_f) / 2.
    zmax = (zmax_s + zmax_f) / 2.

    return zmin, zmax


def _limits_from_nonzero(z_fluid, dens_fluid, z_solid, dens_solid):

    # solid
    nz = len(z_solid)
    zsl = z_solid[:nz // 2]
    dsl = dens_solid[:nz // 2]
    zsu = z_solid[nz // 2:]
    dsu = dens_solid[nz // 2:]
    zmin_s = zsl[dsl / dsl.max() > 0.01].max()
    zmax_s = zsu[dsu / dsu.max() > 0.01].min()

    # fluid
    zmin_f = z_fluid[dens_fluid / dens_fluid.max() > 0.01].min()
    zmax_f = z_fluid[dens_fluid / dens_fluid.max() > 0.01].max()

    # Combined
    zmin = (zmin_s + zmin_f) / 2.
    zmax = (zmax_s + zmax_f) / 2.

    return zmin, zmax


def autocorr_func_1d(x):
    """

    Compute autocorrelation function of 1D time series.

    Parameters
    ----------
    x : numpy.ndarry
        The time series

    Returns
    -------
    numpy.ndarray
        Normalized time autocorrelation function
    """
    n = len(x)

    # unbias
    x -= np.mean(x)

    # pad with zeros
    ext_size = 2 * n - 1
    fsize = 2**np.ceil(np.log2(ext_size)).astype('int')

    # ACF from FFT
    x_f = np.fft.fft(x, fsize)
    C = np.fft.ifft(x_f * x_f.conjugate())[:n] / (n - np.arange(n))

    # Normalize
    C_t = C.real / C.real[0]

    return C_t


def statistical_inefficiency(timeseries, mintime):
    """
    see e.g. Chodera et al. J. Chem. Theory Comput., Vol. 3, No. 1, 2007

    Parameters
    ----------
    timeseries : numpy.ndarray
        The time series
    mintime : int
        Minimum time lag to calculate correlation time

    Returns
    -------
    float
        Statistical inefficiency parameter
    """
    N = len(timeseries)
    C_t = autocorr_func_1d(timeseries)
    t_grid = np.arange(N).astype('float')
    g_t = 2.0 * C_t * (1.0 - t_grid / float(N))
    ind = np.where((C_t <= 0) & (t_grid > mintime))[0][0]
    g = 1.0 + g_t[1:ind].sum()
    return max(1.0, g)


def variance_of_mean(timeseries, mintime=1):
    """

    Compute the variance of the mean value for a correlated time series

    Parameters
    ----------
    timeseries : numpy.ndarray
        The time series
    mintime : int, optional
        Minimum time lag to calculate correlation time

    Returns
    -------
    float
        Variance of the mean
    """

    g = statistical_inefficiency(timeseries, mintime)
    n = len(timeseries)
    var = np.var(timeseries) / n * g

    return var
