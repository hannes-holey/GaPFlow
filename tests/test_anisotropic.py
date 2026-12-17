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
"""Tests for anisotropic normal stresses (gap-averaged lateral stresses)."""
import io
import textwrap
from pathlib import Path

import dtoolcore
import numpy as np
import pytest
from ruamel.yaml import YAML

from GaPFlow import Database
import GaPFlow.cli.migrate_readme
from GaPFlow.cli.migrate_readme import migrate_readme
from GaPFlow.db import _parse_readme, readme_entries, wall_outputs_from_Y
from GaPFlow.solver_explicit.integrate import predictor_corrector, source
from GaPFlow.md import Mock
from GaPFlow.problem import Problem


def readme_v1():
    return {'schema_version': 1,
            'X': [0.45, 1e-5, 0., 20., 0., 0., 2e-4, 0.],
            'Y': [1.] + [0.] * 4 + [2.] + [0.] * 5 + [3.] + [0.],
            'Yerr': [0.1] + [0.] * 4 + [0.2] + [0.] * 5 + [0.3] + [0.]}


def readme_v2(with_gap=True):
    rm = {'schema_version': 2,
          'inputs': {'density': 0.45, 'flux_x': 1e-5, 'flux_y': 0., 'gap_height': 20.,
                     'gap_slope_x': 0., 'gap_slope_y': 0., 'wall_velocity_x': 2e-4,
                     'wall_velocity_y': 0., 'extra': []},
          'outputs': {'unit': 'g/mol/A/fs^2',
                      'bottom': {'zz': {'mean': 1.2, 'stderr': 0.1},
                                 'xz': {'mean': 2., 'stderr': 0.2},
                                 'yz': {'mean': 4., 'stderr': 0.4}},
                      'top': {'zz': {'mean': 0.8, 'stderr': 0.1},
                              'xz': {'mean': 3., 'stderr': 0.3},
                              'yz': {'mean': 5., 'stderr': 0.5}}}}
    if with_gap:
        rm['outputs']['gap'] = {'xx': {'mean': 6., 'stderr': 0.6},
                                'yy': {'mean': 7., 'stderr': 0.7},
                                'zz': {'mean': 0.9, 'stderr': 0.1}}
    return rm


def test_parse_readme():
    X1, Y1, Yerr1, Ylat1, _ = _parse_readme(readme_v1())
    X2, Y2, Yerr2, Ylat2, Ylat_err2 = _parse_readme(readme_v2())

    # Same inputs and wall stresses in both versions; the pressure is the mean of both walls
    assert X2 == X1
    np.testing.assert_allclose(Y2, Y1[:4] + [4.] + Y1[5:10] + [5.] + Y1[11:])
    np.testing.assert_allclose(Yerr2, Yerr1[:4] + [0.4] + Yerr1[5:10] + [0.5] + Yerr1[11:])

    # Old data has no lateral stresses
    assert np.all(np.isnan(Ylat1))

    # Gap averages (over the input gap height) are read as they are
    np.testing.assert_allclose(Ylat2, [6., 7.])
    np.testing.assert_allclose(Ylat_err2, [0.6, 0.7])

    # Version 2 without gap averages behaves like old data
    assert np.all(np.isnan(_parse_readme(readme_v2(with_gap=False))[3]))


def test_readme_entries():
    """Written entries (schema version 2) are read back unchanged."""
    original = readme_v2()
    X, Y, Yerr, Ylat, Ylat_err = _parse_readme(original)
    wall = {side: original['outputs'][side] for side in ('bottom', 'top')}
    rm = {'schema_version': 2, **readme_entries(X, wall, Ylat, Ylat_err, unit='g/mol/A/fs^2')}

    assert rm['outputs']['bottom'] == wall['bottom'] and rm['outputs']['unit'] == 'g/mol/A/fs^2'
    for written, read in zip((X, Y, Yerr, Ylat, Ylat_err), _parse_readme(rm)):
        np.testing.assert_allclose(read, written)

    # Missing lateral stresses and unit are not written
    rm = {'schema_version': 2, **readme_entries(X, wall_outputs_from_Y(Y, Yerr), [np.nan] * 2, [np.nan] * 2)}
    assert 'gap' not in rm['outputs'] and 'unit' not in rm['outputs']
    np.testing.assert_allclose(_parse_readme(rm)[1], Y)


def test_migrate_v1_to_v2():
    rm, changed = migrate_readme(readme_v1())

    assert changed and rm['schema_version'] == 2
    assert set(rm['outputs']) == {'bottom', 'top'} and set(rm['outputs']['top']) == {'zz', 'xz', 'yz'}
    for before, after in zip(_parse_readme(readme_v1()), _parse_readme(rm)):
        np.testing.assert_allclose(after, before)


def test_migrate_docstring_examples():
    """The README examples of all schema versions describe the same data."""
    yaml = YAML(typ='safe')
    blocks = [block.split('\n\n')[0] for block in GaPFlow.cli.migrate_readme.__doc__.split('::\n')[1:]]
    v0, v2 = (yaml.load(textwrap.dedent(blocks[i])) for i in (0, 2))
    rm, _ = migrate_readme(v0, U=0.0002, V=0.)

    for migrated, example in zip(_parse_readme(rm)[:3], _parse_readme(v2)[:3]):
        np.testing.assert_allclose(migrated, example, rtol=1e-3)


def write_dataset(base, name, readme):
    yaml = YAML()
    stream = io.StringIO()
    yaml.dump(readme, stream)
    proto = dtoolcore.create_proto_dataset(name=name, base_uri=str(base))
    proto.put_readme(stream.getvalue())
    proto.freeze()


def yaml_load_readmes(path):
    """READMEs of all datasets in path."""
    return [YAML(typ='safe').load(ds.get_readme_content())
            for ds in dtoolcore.iter_datasets_in_base_uri(str(path))]


def make_database(path):
    db_config = {'init_size': 1, 'init_halfwidth': [0.01, 0.5, 0.5], 'init_method': 'rand',
                 'init_seed': 42, 'dtool_path': str(path),
                 'normalizer_X': 'minmax', 'normalizer_Y': 'standard'}
    md = Mock({'shear': 1., 'bulk': 0., 'EOS': 'PL'}, {'U': 1., 'V': 0.}, {'press_gp': False, 'shear_gp': False})
    return Database(md, db_config)


@pytest.mark.parametrize('readmes, expected', [
    ([readme_v2(), readme_v2()], True),
    ([readme_v2(), readme_v1()], True),
    ([readme_v2(), readme_v2(with_gap=False)], True),
    ([readme_v1(), readme_v1()], False),
])
def test_database_lateral(tmp_path, readmes, expected):
    for i, rm in enumerate(readmes):
        write_dataset(tmp_path, f'dataset-{i}', rm)

    db = make_database(tmp_path)

    assert db.size == len(readmes)
    assert db.has_lateral_stress == expected
    assert db._Ytrain.shape == (len(readmes), 13)

    # Partial coverage: only the samples with lateral stresses are normalized
    mask = np.array(['gap' in rm.get('outputs', {}) for rm in readmes])
    np.testing.assert_array_equal(db.lateral_mask, mask)
    assert np.all(np.isfinite(db.Ytrain_lateral[mask]))
    assert np.all(np.isnan(db.Ytrain_lateral[~mask]))


def test_database_mock_lateral(tmp_path):
    """New MD runs store the lateral stresses, also in their README."""
    write_dataset(tmp_path, 'dataset-0', readme_v1())
    db = make_database(tmp_path)
    db.add_data(np.array([[0.8, 0., 0., 20., 0., 0., 1., 0.]]))

    assert db.size == 2
    np.testing.assert_array_equal(db.lateral_mask, [False, True])

    # Isotropic mock fluid
    np.testing.assert_allclose(db._Ytrain_lateral[1], db._Ytrain[1, 0])

    # The mock runner writes the mean pressure on both walls, and no unit
    rm, = [rm for rm in yaml_load_readmes(tmp_path) if 'X' not in rm]
    assert rm['schema_version'] == 2 and 'unit' not in rm['outputs']
    assert rm['outputs']['bottom']['zz'] == rm['outputs']['top']['zz']

    # Datasets are loaded sorted by name, the mock dataset (time stamp) first
    reloaded = make_database(tmp_path)
    assert reloaded.lateral_mask.sum() == 1
    np.testing.assert_allclose(reloaded._Ytrain_lateral[reloaded.lateral_mask][0], db._Ytrain_lateral[1])


def test_pressure_difference_at_rest():
    """A fluid at rest stays at rest with a constant lateral pressure excess per wall (2 Gamma / h)."""
    nx, L = 400, 1918.
    dx = L / nx
    x = (np.arange(nx + 2) - 0.5) * dx

    topo = np.zeros((4, nx + 2, 1))
    topo[0, :, 0] = 37.5 + 22.5 * np.cos(2 * np.pi * x / L)
    topo[1, :, 0] = -22.5 * 2 * np.pi / L * np.sin(2 * np.pi * x / L)

    q = np.zeros((3, nx + 2, 1))
    q[0] = 0.45
    zz = np.full((nx + 2, 1), 7e-6)
    xx = zz + 2 * 1.5e-4 / topo[0]
    tau = np.zeros((3, nx + 2, 1))
    wall = np.zeros((6, nx + 2, 1))
    pressure = np.stack([xx, zz])

    def momentum_rate(**pressure_parts):
        rates = []
        for d in (-1, 1):
            fX, _ = predictor_corrector(q, xx, tau, d)
            rates.append(-fX / dx + source(q, topo, tau, wall, wall, **pressure_parts))
        return np.abs(np.mean(rates, axis=0)[1, 1:-1]).max()

    flux_term = np.abs(np.gradient(xx[:, 0], dx)).max()

    # With the pressure parts, the source term cancels the flux divergence up to the
    # discretization error, which decreases as dx^2 (about 2.5e-4 of the flux term
    # at nx = 400, 4e-3 at nx = 100, where this threshold would fail).
    assert momentum_rate(pressure=pressure, pressure_wall=zz) < 1e-3 * flux_term

    # Without them, the source term is zero here (at rest, no viscous or wall
    # stresses), so the momentum rate is just the flux divergence of sigma_xx.
    assert momentum_rate() == pytest.approx(flux_term, rel=1e-2)


def test_source_isotropic_fallback():
    """An isotropic pressure gives the same source term as the viscous stresses alone."""
    rng = np.random.default_rng(0)
    q = rng.random((3, 10, 1))
    h = rng.random((3, 10, 1)) + 1.
    tau, lower, upper = rng.random((3, 10, 1)), rng.random((6, 10, 1)), rng.random((6, 10, 1))
    p = rng.random((10, 1))

    viscous = source(q, h, tau, lower, upper)
    full = source(q, h, tau, lower, upper, pressure=np.stack([p, p]), pressure_wall=p)

    np.testing.assert_allclose(full, viscous)


def lateral_problem(tmp_path, components, active_learning):
    return f"""
options:
    output: {tmp_path / 'out'}
    write_freq: 5
    silent: False
grid:
    Lx: 1470.
    Ly: 1.
    Nx: 100
    Ny: 1
    xE: ['D', 'N', 'N']
    xW: ['D', 'N', 'N']
    yS: ['P', 'P', 'P']
    yN: ['P', 'P', 'P']
    xE_D: 0.8
    xW_D: 0.8
geometry:
    type: parabolic
    hmin: 12.
    hmax: 60.
    U: 0.12
    V: 0.
numerics:
    CFL: 0.5
    adaptive: 1
    tol: 1e-8
    dt: 0.05
    max_it: 10
properties:
    shear: 2.15
    bulk: 0.
    EOS: BWR
    T: 1.0
    rho_init: 0.8
gp:
    press:
        atol: 1.5
        obs_stddev: 2.e-2
        active_learning: False
    shear:
        atol: 1.5
        obs_stddev: 4.e-3
        active_learning: False
    lateral:
        components: {components}
        atol: 0.1
        max_steps: 2
        pause_steps: 1000
        active_learning: {active_learning}
db:
    dtool_path: {tmp_path / 'db'}
    init_size: 6
    init_method: rand
"""


@pytest.mark.parametrize('components', ['mean', 'separate'])
@pytest.mark.parametrize('active_learning', [False, True])
def test_problem_lateral(tmp_path, monkeypatch, components, active_learning):
    """Lateral GPs train on the samples with lateral stresses, and may trigger new MD runs."""
    # The first three MD runs do not measure the lateral stresses
    read_lateral = Mock.read_lateral_output
    runs = []

    def read_lateral_partly(self, X):
        runs.append(X)
        if len(runs) <= 3:
            return np.full(2, np.nan), np.full(2, np.nan)
        return read_lateral(self, X)

    monkeypatch.setattr(Mock, 'read_lateral_output', read_lateral_partly)
    (tmp_path / 'db').mkdir()

    problem = Problem.from_string(lateral_problem(tmp_path, components, active_learning))
    problem.run()

    db = problem.pressure.database
    xx, yy = problem.lateral_stress_xx, problem.lateral_stress_yy

    if components == 'mean':
        assert xx.name == 'lat' and not yy.is_gp_model
        np.testing.assert_array_equal(yy.stress, xx.stress)
    else:
        # 1D: no GP for yy, which follows the pressure
        assert xx.name == 'xx' and not yy.is_gp_model
        np.testing.assert_array_equal(yy.stress, problem.pressure.pressure)

    # Only the samples with lateral stresses are used
    assert db.lateral_mask.sum() == db.size - 3
    assert len(xx.Ytrain) == db.lateral_mask[:xx.last_fit_train_size].sum()
    assert len(xx.Xtrain) == len(xx.Ytrain)

    # Monitoring computes the tolerance (in the GP history), active learning adds data
    assert (Path(problem.outdir) / f'gp_{xx.name}.csv').exists()
    assert xx.variance_tol != xx.maximum_variance
    assert (db.size > 6) == active_learning
