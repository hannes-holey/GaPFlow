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
import itertools
import os

import numpy as np
import pytest

from GaPFlow.md import alkanes
from GaPFlow.md.alkanes import alkane_lt, build, resolve, write_alkane_lt
from GaPFlow.md.moltemplate import _count_atom_types_lt, _read_coords_from_lt

EXAMPLES = os.path.join(os.path.abspath(os.path.dirname(__file__)),
                        '..', 'examples', 'lmp', 'mol', 'moltemplate_files')


@pytest.mark.parametrize("name,expected", [('pentane', (5, ())),
                                           ('triacontane', (30, ())),
                                           ('C36', (36, ())),
                                           ('squalane', (24, ((2, 1), (6, 1), (10, 1), (15, 1), (19, 1), (23, 1)))),
                                           ('decene_trimer', (21, ((9, 1), (11, 8))))])
def test_resolve(name, expected):
    assert resolve(name) == expected


@pytest.mark.parametrize("name", ['C1', 'C', 'pentan', 'Squalane', 'hexadecane.lt'])
def test_resolve_unknown(name):
    with pytest.raises(ValueError):
        resolve(name)


@pytest.mark.parametrize("n,branches", [(1, ()), (5, ((1, 1),)), (5, ((5, 1),)), (6, ((3, 1), (3, 2))),
                                        (6, ((3, 0),))])
def test_build_invalid(n, branches):
    with pytest.raises(ValueError):
        build(n, branches)


def test_squalane_example_is_generated():
    """The committed example file is what the generator writes."""
    with open(os.path.join(EXAMPLES, 'squalane.lt')) as f:
        assert f.read() == alkane_lt('squalane')


@pytest.mark.parametrize("name", ['ethane', 'propane', 'decane', 'C36', 'squalane', 'decene_trimer'])
def test_geometry(name):
    """TraPPE bond length and bond angles, atom types from the number of bonds."""
    types, x, bonds = build(*resolve(name))

    nbonds = np.zeros(len(types), dtype=int)
    neighbors = {i: [] for i in range(len(types))}
    for i, j in bonds:
        nbonds[[i, j]] += 1
        neighbors[i].append(j)
        neighbors[j].append(i)
        assert np.linalg.norm(x[i] - x[j]) == pytest.approx(alkanes.BOND)

    assert [{1: 'CH3', 2: 'CH2', 3: 'CH1'}[k] for k in nbonds] == types

    for c, nb in neighbors.items():
        for i, j in itertools.combinations(nb, 2):
            u, v = x[i] - x[c], x[j] - x[c]
            angle = np.degrees(np.arccos(u @ v / np.linalg.norm(u) / np.linalg.norm(v)))
            assert angle == pytest.approx(alkanes.ANGLE[types[c]])


@pytest.mark.parametrize("name,counts", [('squalane', {'CH3': 8, 'CH2': 16, 'CH1': 6}),
                                         ('decene_trimer', {'CH3': 4, 'CH2': 24, 'CH1': 2})])
def test_branched_counts(name, counts, tmp_path):
    """Both C30H62 isomers, the branch carbons belong to the molecule."""
    fname = write_alkane_lt(name, tmp_path)
    assert _count_atom_types_lt(fname) == counts
    with open(fname) as f:
        assert 'C30H62' in f.readline()


def test_write_and_read(tmp_path):
    fname = write_alkane_lt('C36', tmp_path)

    assert os.path.basename(fname) == 'C36.lt'
    assert _read_coords_from_lt(fname).shape == (36, 3)
    assert _count_atom_types_lt(fname) == {'CH3': 2, 'CH2': 34}
    with open(fname) as f:
        assert 'C36 inherits TraPPE {' in f.read()


class _Dataset:
    """Records the items put into a (proto) dataset."""

    def __init__(self):
        self.items = {}

    def put_item(self, src, relpath):
        with open(src) as f:
            self.items[relpath] = f.read()


@pytest.mark.parametrize("topo", [None, os.path.join(EXAMPLES, 'squalane.lt')])
def test_gold_alkane_input_topology(topo, tmp_path, monkeypatch):
    """Without topo, the molecule is generated from its name and stored in the dataset."""
    from GaPFlow.md import mol

    monkeypatch.setattr(mol, 'write_template', lambda args: 1)
    monkeypatch.setattr(mol, 'build_template', lambda args: None)
    monkeypatch.setattr(mol.shutil, 'rmtree', lambda path: None)

    params = dict(ncpu=1, molecule='squalane', topo=topo, wall_rotation=False,
                  fftemplate=os.path.join(EXAMPLES, 'trappe1998.lt'),
                  staticFiles=str(tmp_path / 'static'))
    if topo is None:
        del params['topo']
    os.makedirs(params['staticFiles'])

    md = mol.GoldAlkane(params)
    ds = _Dataset()
    md.build_input_files(ds, str(tmp_path / 'proto'), np.zeros(4))

    assert ds.items[os.path.join('moltemplate_files', 'squalane.lt')] == alkane_lt('squalane')
    assert os.path.join('moltemplate_files', 'trappe1998.lt') in ds.items


def test_gold_alkane_unknown_molecule():
    from GaPFlow.md import mol

    with pytest.raises(ValueError):
        mol.GoldAlkane(dict(ncpu=1, molecule='squalene'))
