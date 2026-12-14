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
"""Moltemplate files of TraPPE-UA alkanes (linear and branched).

The molecules inherit from the TraPPE class in trappe1998.lt. Coordinates are an
ideal geometry built from the TraPPE bond length (1.54 A), the equilibrium bond
angles (114 deg at CH2, 112 deg at CH1) and all-trans chains; the minimization
at the start of every MD run relaxes them. The geometry is deterministic, so a
molecule name always gives the same file.

Molecule names are n-alkane names (``'pentane'``, ..., ``'triacontane'``),
``'C<n>'`` for the n-alkane with n carbons, or a branched alkane in
:data:`BRANCHED` (currently only ``'squalane'``).

Examples
--------
Command line::

    gpf_alkane_lt squalane C36 -o moltemplate_files

Python::

    from GaPFlow.md.alkanes import write_alkane_lt
    write_alkane_lt('squalane', 'moltemplate_files')
"""

import argparse
import itertools
import os
import re
import numpy as np

BOND = 1.54
ANGLE = {'CH2': 114., 'CH1': 112., 'CH3': 114.}
HYDROGENS = {'CH3': 3, 'CH2': 2, 'CH1': 1}

LINEAR = {2: 'ethane', 3: 'propane', 4: 'butane', 5: 'pentane', 6: 'hexane',
          7: 'heptane', 8: 'octane', 9: 'nonane', 10: 'decane', 11: 'undecane',
          12: 'dodecane', 13: 'tridecane', 14: 'tetradecane', 15: 'pentadecane',
          16: 'hexadecane', 17: 'heptadecane', 18: 'octadecane', 19: 'nonadecane',
          20: 'eicosane', 21: 'henicosane', 22: 'docosane', 23: 'tricosane',
          24: 'tetracosane', 25: 'pentacosane', 26: 'hexacosane', 27: 'heptacosane',
          28: 'octacosane', 29: 'nonacosane', 30: 'triacontane'}

#: Branched alkanes, name: (number of backbone carbons, branches as (1-based backbone position,
#: number of carbons) pairs)
BRANCHED = {
    # 2,6,10,15,19,23-hexamethyltetracosane (C30H62)
    'squalane': (24, ((2, 1), (6, 1), (10, 1), (15, 1), (19, 1), (23, 1))),
}


_ALKYL = {1: 'methyl', 2: 'ethyl', 3: 'propyl', 4: 'butyl', 5: 'pentyl', 6: 'hexyl',
          7: 'heptyl', 8: 'octyl', 9: 'nonyl', 10: 'decyl'}


def known_molecules():
    """Names that :func:`resolve` accepts (besides ``'C<n>'``)."""
    return list(LINEAR.values()) + list(BRANCHED)


def resolve(name):
    """Backbone length and methyl branch positions of a named alkane.

    Parameters
    ----------
    name : str
        n-alkane name, ``'C<n>'`` or a key of :data:`BRANCHED`

    Returns
    -------
    int
        Number of backbone carbons
    tuple of tuple
        Branches as (1-based backbone position, number of carbons), empty for n-alkanes

    Raises
    ------
    ValueError
        Unknown name
    """
    if name in BRANCHED:
        n, branches = BRANCHED[name]
        return n, tuple(branches)

    by_name = {v: k for k, v in LINEAR.items()}
    if name in by_name:
        return by_name[name], ()

    m = re.fullmatch(r'C(\d+)', name)
    if m and int(m.group(1)) >= 2:
        return int(m.group(1)), ()

    raise ValueError(f"Unknown alkane '{name}'. Known: C<n> (n >= 2), {', '.join(known_molecules())}")


def _place(a, b, c, angle, dihedral, r=BOND):
    """Position of atom d with |cd| = r, angle(b, c, d) and dihedral(a, b, c, d) in degrees."""
    theta, phi = np.radians(angle), np.radians(dihedral)
    bc = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d = np.array([-r * np.cos(theta),
                  r * np.sin(theta) * np.cos(phi),
                  r * np.sin(theta) * np.sin(phi)])
    return c + d[0] * bc + d[1] * m + d[2] * n


def build(n_backbone, branches=()):
    """Atom types, coordinates and bonds of an alkane with methyl branches.

    Parameters
    ----------
    n_backbone : int
        Number of backbone carbons (at least 2)
    branches : iterable of tuple
        Alkyl branches as (1-based backbone position, number of carbons), inner
        backbone carbons only, at most one branch per carbon

    Returns
    -------
    list of str
        TraPPE-UA types (CH3, CH2, CH1)
    numpy.ndarray
        Coordinates (natoms, 3), centered, long axis along x
    list of tuple
        Bonds as 0-based index pairs
    """
    branches = sorted(branches)
    pos = [p for p, _ in branches]
    if n_backbone < 2:
        raise ValueError("an alkane backbone needs at least two carbons")
    if not all(1 < p < n_backbone for p in pos) or len(set(pos)) != len(pos):
        raise ValueError("branches must sit on distinct inner backbone carbons")
    if not all(int(m) == m and m >= 1 for _, m in branches):
        raise ValueError("branches need at least one carbon")

    nbonds = np.zeros(n_backbone, dtype=int) + 2
    nbonds[[0, -1]] = 1
    for p in pos:
        nbonds[p - 1] += 1
    types = [{1: 'CH3', 2: 'CH2', 3: 'CH1'}[k] for k in nbonds]

    # backbone zigzag, all-trans
    x = [np.array([0., 0., 0.]), np.array([BOND, 0., 0.])]
    if n_backbone > 2:
        t = np.radians(ANGLE[types[1]])
        x.append(x[1] + BOND * np.array([-np.cos(t), np.sin(t), 0.]))
    for i in range(3, n_backbone):
        x.append(_place(x[i - 3], x[i - 2], x[i - 1], ANGLE[types[i - 1]], 180.))

    bonds = [(i, i + 1) for i in range(n_backbone - 1)]

    # branches: first carbon near the gauche position, at the dihedral for which all three
    # bond angles at the CH1 are equal (cos dphi = (cos t - cos^2 t) / sin^2 t for the
    # azimuth dphi between the two bonds that leave the CH1, seen along the third one),
    # further carbons all-trans. Each branch can go to either side (+-dphi); take the
    # combination with the largest smallest non-bonded distance (the first one if equal).
    # Longer branches keep one 1-5 contact of ~2.6 A with the all-trans backbone, which
    # the minimization at the start of a run removes.
    t = np.radians(ANGLE['CH1'])
    phi = 180. - np.degrees(np.arccos((np.cos(t) - np.cos(t)**2) / np.sin(t)**2))

    def add_branches(signs):
        xs, ts, bs = list(x), list(types), list(bonds)
        for (p, m), sign in zip(branches, signs):
            c = p - 1
            a, b = (c - 2, c - 1) if c >= 2 else (c + 2, c + 1)
            sign = sign if c >= 2 else -sign
            chain = [a, b, c]
            for k in range(m):
                angle = ANGLE['CH1'] if k == 0 else ANGLE[ts[-1]]
                dihedral = sign * phi if k == 0 else 180.
                xs.append(_place(xs[chain[-3]], xs[chain[-2]], xs[chain[-1]], angle, dihedral))
                ts.append('CH3' if k == m - 1 else 'CH2')
                bs.append((chain[-1], len(xs) - 1))
                chain.append(len(xs) - 1)
        return xs, ts, bs

    best = None
    for signs in itertools.product((1., -1.), repeat=len(branches)):
        xs, ts, bs = add_branches(signs)
        dmin = _min_nonbonded(np.array(xs), bs)
        if best is None or dmin > best[0] + 1e-6:
            best = (dmin, xs, ts, bs)
    _, x, types, bonds = best

    x = np.array(x)

    # long axis along x (principal axes)
    x -= x.mean(0)
    _, _, vt = np.linalg.svd(x)
    x = x @ vt.T

    return types, x, bonds


def _min_nonbonded(x, bonds):
    """Smallest distance between atoms separated by more than two bonds (inf if none)."""
    graph = _bond_distances(len(x), bonds)
    d = np.linalg.norm(x[:, None] - x[None], axis=-1)
    return d[graph > 2].min() if np.any(graph > 2) else np.inf


def _bond_distances(n, bonds):
    """Number of bonds between all pairs of atoms (inf if not connected)."""
    graph = np.full((n, n), np.inf)
    np.fill_diagonal(graph, 0)
    for i, j in bonds:
        graph[i, j] = graph[j, i] = 1
    for k in range(n):  # Floyd-Warshall, molecules are small
        graph = np.minimum(graph, graph[:, k:k + 1] + graph[k:k + 1, :])
    return graph


def check_geometry(x, bonds, min_dist=2.5):
    """Smallest distance between atoms separated by more than two bonds.

    Raises
    ------
    RuntimeError
        Molecule not connected or atoms closer than ``min_dist``
    """
    if not np.isfinite(_bond_distances(len(x), bonds)).all():
        raise RuntimeError("molecule is not connected")
    dmin = _min_nonbonded(np.asarray(x), bonds)
    if dmin <= min_dist:
        raise RuntimeError(f"atoms too close ({dmin: .2f} A)")
    return dmin


def alkane_lt(name):
    """Moltemplate file content of a named alkane, see :func:`resolve` for the names.

    Returns
    -------
    str
        Content of ``<name>.lt``; the molecule is a moltemplate class ``<name>``
        that inherits from ``TraPPE`` (imported from ``moltemplate_files/trappe1998.lt``)
    """
    n, branches = resolve(name)
    types, x, bonds = build(n, branches)
    check_geometry(x, bonds)

    formula = f"C{len(types)}H{sum(HYDROGENS[t] for t in types)}"
    comment = f"{name[0].upper() + name[1:]} ({formula})"
    if branches:
        comment += ", C" + str(n) + " backbone with " + ", ".join(
            f"{p}-{_ALKYL.get(m, f'C{m}-alkyl')}" for p, m in branches)

    lines = [f"# {comment}",
             "# TraPPE-UA, written by GaPFlow.md.alkanes (ideal geometry, all-trans chains)",
             "",
             'import "moltemplate_files/trappe1998.lt"',
             "",
             f"{name} inherits TraPPE {{",
             '    write("Data Atoms"){']
    for i, (t, r) in enumerate(zip(types, x)):
        lines.append(f"        $atom: C{i + 1: <4d} $mol: ... @atom: {t: <4s} 0.0  "
                     f"{r[0]: 14.6f} {r[1]: 14.6f} {r[2]: 14.6f}")
    lines += ["    }", '    write("Data Bonds"){']
    for k, (i, j) in enumerate(bonds):
        lines.append(f"        $bond: b{k + 1: <4d} @bond: saturated  $atom: C{i + 1: <4d} $atom: C{j + 1}")
    lines += ["    }", "}", ""]

    return "\n".join(lines)


def write_alkane_lt(name, outdir='.'):
    """Write ``<outdir>/<name>.lt`` for a named alkane, see :func:`resolve` for the names.

    Returns
    -------
    str
        Path of the written file
    """
    content = alkane_lt(name)
    fname = os.path.join(outdir, f"{name}.lt")
    with open(fname, "w") as f:
        f.write(content)
    return fname


def main(argv=None):
    parser = argparse.ArgumentParser(description="Write moltemplate files of TraPPE-UA alkanes.",
                                     epilog=f"Known names: C<n> (n >= 2), {', '.join(known_molecules())}")
    parser.add_argument("names", nargs="+", help="molecule names")
    parser.add_argument("-o", "--outdir", default=".", help="output directory (default: .)")
    args = parser.parse_args(argv)

    for name in args.names:
        try:
            fname = write_alkane_lt(name, args.outdir)
        except ValueError as err:
            parser.error(str(err))
        n, branches = resolve(name)
        types, x, bonds = build(n, branches)
        print(f"{fname}: {len(types)} beads, length {np.ptp(x[:, 0]): .1f} A, "
              f"min. non-bonded distance {check_geometry(x, bonds): .2f} A")


if __name__ == "__main__":
    main()
