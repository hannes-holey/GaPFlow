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
import os
import sys
import shlex
import subprocess

import pytest
import numpy as np

from GaPFlow import Database, PendingMDRuns
from GaPFlow.io import sanitize_db
from GaPFlow.db import _lammps_command
from GaPFlow.md import Mock


@pytest.mark.parametrize('method', ['rand', 'lhc', 'sobol'])
def test_addition(tmp_path, method):

    db_config = {'init_size': 4,
                 'init_halfwidth': [0.01, 0.5, 0.5],
                 'init_method': method,
                 'init_seed': 42,
                 'dtool_path': str(tmp_path),
                 'normalizer_X': 'standard',
                 'normalizer_Y': 'standard'}
    geo = {'U': 1., 'V': 0.}
    prop = {'shear': 1., 'bulk': 0., 'EOS': 'PL'}
    gp = {'press_gp': False, 'shear_gp': False}

    md = Mock(prop, geo, gp)

    db = Database(md, db_config, num_extra_features=1)

    Xtest = np.random.uniform(size=(100, 9))
    db.initialize(Xtest)

    assert db.size == db_config['init_size']

    Xnew = np.random.uniform(size=(10, 9))
    db.add_data(Xnew)
    assert db.size == 14

    new_db = Database(md, db_config, num_extra_features=1)
    assert new_db.size == 14

    # A bare database object does not have an output path to write into
    # new_db.write()
    # Xtrain = np.load(os.path.join(tmp_path, 'Xtrain.npy'))
    # Ytrain = np.load(os.path.join(tmp_path, 'Ytrain.npy'))
    # Ytrain_err = np.load(os.path.join(tmp_path, 'Ytrain_err.npy'))

    # np.testing.assert_almost_equal(Xtrain, new_db._Xtrain)
    # np.testing.assert_almost_equal(Ytrain, new_db._Ytrain)
    # np.testing.assert_almost_equal(Ytrain_err, new_db._Ytrain_err)


class SeparateMock(Mock):
    """Mock MD whose runs are prepared to run as separate jobs (like LAMMPS runs)."""

    def __init__(self, *args):
        super().__init__(*args)
        self.is_mock = False
        self.main_file = 'in.run'
        self.num_worker = 2


def _run_jobs(training_path, *args):
    """Run the generated job script, with an mpirun that only writes a finished LAMMPS log."""
    bindir = os.path.join(training_path, '..', 'bin')
    os.makedirs(bindir, exist_ok=True)
    fake = os.path.join(bindir, 'mpirun')
    with open(fake, 'w') as f:
        f.write('#!/bin/bash\nprintf "%s " "$@" > args.txt\necho "Total wall time: 0:00:01" > log.lammps\n')
    os.chmod(fake, 0o755)

    env = dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}")
    subprocess.run(['bash', os.path.join(training_path, 'run_md.sh'), *args], check=True, env=env)


def _finish(data_dir):
    """Mark a prepared run as finished (as a LAMMPS run would)."""
    with open(os.path.join(data_dir, 'log.lammps'), 'w') as f:
        f.write('Total wall time: 0:00:01\n')


def _job_list(training_path):
    with open(os.path.join(training_path, 'md_runs.txt')) as f:
        return [line.rstrip('\n').split('\t') for line in f]


def _parallel_database(tmp_path, init_size=4):
    training_path = str(tmp_path / 'train')
    os.makedirs(training_path)
    db_config = sanitize_db({'init_size': init_size,
                             'init_method': 'lhc',
                             'dtool_path': training_path,
                             'parallel': True})
    geo = {'U': 1., 'V': 0.}
    prop = {'shear': 1., 'bulk': 0., 'EOS': 'PL'}
    gp = {'press_gp': False, 'shear_gp': False}

    md = SeparateMock(prop, geo, gp)
    return md, db_config, training_path


def test_parallel_initialization(tmp_path):

    md, db_config, training_path = _parallel_database(tmp_path)
    Xtest = np.random.uniform(size=(100, 9))

    # First call: prepare all runs and stop
    db = Database(md, db_config, num_extra_features=1)
    with pytest.raises(PendingMDRuns, match='4 MD run'):
        db.initialize(Xtest)
    assert db.size == 0

    jobs = _job_list(training_path)
    assert len(jobs) == 4
    assert all(ncpu == '2' and infile == 'in.run' and os.path.isdir(data) for ncpu, data, infile in jobs)

    # Prepared runs are not part of the database
    assert Database(md, db_config, num_extra_features=1).size == 0

    # Finish two of them, the others are still pending (and not prepared again)
    _finish(jobs[0][1])
    _finish(jobs[2][1])

    db = Database(md, db_config, num_extra_features=1)
    with pytest.raises(PendingMDRuns, match='2 MD run'):
        db.initialize(Xtest)
    assert db.size == 2
    assert [data for _, data, _ in _job_list(training_path)] == [jobs[1][1], jobs[3][1]]

    # Finish the rest
    _finish(jobs[1][1])
    _finish(jobs[3][1])
    db = Database(md, db_config, num_extra_features=1)
    db.initialize(Xtest)
    assert db.size == 4

    # The target inputs of the finished runs are the prepared ones
    for X, Xt in zip(db.Xtrain, db.Xtrain_target):
        np.testing.assert_allclose(X[:9], Xt[:9])

    assert Database(md, db_config, num_extra_features=1).size == 4


@pytest.mark.skipif(sys.platform == 'win32', reason='The job script needs bash')
def test_parallel_job_script(tmp_path):

    md, db_config, training_path = _parallel_database(tmp_path, init_size=3)
    with pytest.raises(PendingMDRuns):
        Database(md, db_config, num_extra_features=1).initialize(np.random.uniform(size=(100, 9)))
    jobs = _job_list(training_path)

    # A single run, with the core count from md_runs.txt and the LAMMPS of this installation
    _run_jobs(training_path, '2')
    with open(os.path.join(jobs[1][1], 'args.txt')) as f:
        assert f.read().split() == ['-n', '2'] + shlex.split(_lammps_command()) + ['in.run']
    assert [os.path.exists(os.path.join(data, 'log.lammps')) for _, data, _ in jobs] == [False, True, False]

    # All runs
    _run_jobs(training_path)
    assert all(os.path.exists(os.path.join(data, 'log.lammps')) for _, data, _ in jobs)

    db = Database(md, db_config, num_extra_features=1)
    db.initialize(np.random.uniform(size=(100, 9)))
    assert db.size == 3


def test_job_script_lammps_command(monkeypatch):
    """The job script runs the LAMMPS executable built with GaPFlow, else GaPFlow's MD runner."""
    import GaPFlow.md._lammps as _lammps

    monkeypatch.setattr(_lammps, 'executable_path', lambda: '/opt/gapflow/lmp_mpi')
    assert _lammps_command() == '/opt/gapflow/lmp_mpi -in'

    monkeypatch.setattr(_lammps, 'executable_path', lambda: None)
    assert shlex.split(_lammps_command()) == [sys.executable, '-m', 'GaPFlow.md.runner']


def test_parallel_config():

    with pytest.raises(ValueError, match='dtool_path'):
        sanitize_db({'parallel': True})

    with pytest.raises(TypeError, match='true or false'):
        sanitize_db({'parallel': 'yes', 'dtool_path': '/tmp/x'})

    assert sanitize_db({})['parallel'] is False


def test_parallel_ignored_for_mock(tmp_path):

    db_config = sanitize_db({'init_size': 3, 'dtool_path': str(tmp_path), 'parallel': True})
    md = Mock({'shear': 1., 'bulk': 0., 'EOS': 'PL'}, {'U': 1., 'V': 0.}, {'press_gp': False, 'shear_gp': False})

    db = Database(md, db_config, num_extra_features=1)
    db.initialize(np.random.uniform(size=(100, 9)))
    assert db.size == 3


@pytest.mark.parametrize('use_tstamp', [False, True])
def test_parallel_removes_output(tmp_path, monkeypatch, use_tstamp):
    """A start that stops for prepared MD runs removes its output directory, so it can start again."""
    import GaPFlow.problem
    from GaPFlow import Problem
    from test_inference import journal_bearing

    monkeypatch.setattr(GaPFlow.problem, 'Mock', SeparateMock)

    training_path = tmp_path / 'train'
    training_path.mkdir()
    yml = journal_bearing(tmp_path / 'out')
    yml = yml.replace('use_tstamp: False', f'use_tstamp: {use_tstamp}')
    yml = yml.replace('    init_size: 3\n', f'    init_size: 3\n    parallel: true\n    dtool_path: {training_path}\n')

    for start in range(2):
        problem = Problem.from_string(yml)
        with pytest.raises(PendingMDRuns, match='3 MD run'):
            problem.run()
        assert problem.outdir is None
        assert [p.name for p in tmp_path.iterdir()] == ['train']
        assert len(_job_list(str(training_path))) == 3


def test_parallel_keeps_existing_output_directory(tmp_path, monkeypatch):
    """An output directory that existed (empty) before is emptied, not removed."""
    import GaPFlow.problem
    from GaPFlow import Problem
    from test_inference import journal_bearing

    monkeypatch.setattr(GaPFlow.problem, 'Mock', SeparateMock)

    (tmp_path / 'train').mkdir()
    (tmp_path / 'out').mkdir()
    yml = journal_bearing(tmp_path / 'out').replace(
        '    init_size: 3\n', f"    init_size: 3\n    parallel: true\n    dtool_path: {tmp_path / 'train'}\n")

    with pytest.raises(PendingMDRuns):
        Problem.from_string(yml).run()
    assert os.listdir(tmp_path / 'out') == []


def test_parallel_keeps_output_with_training_data(tmp_path, monkeypatch):
    """The output directory is not removed if it contains the training data."""
    import GaPFlow.problem
    from GaPFlow import Problem
    from test_inference import journal_bearing

    monkeypatch.setattr(GaPFlow.problem, 'Mock', SeparateMock)

    (tmp_path / 'train').mkdir()
    yml = journal_bearing(tmp_path / 'out').replace(
        '    init_size: 3\n', f"    init_size: 3\n    parallel: true\n    dtool_path: {tmp_path / 'train'}\n")

    problem = Problem.from_string(yml)
    problem._database.set_training_path(os.path.join(problem.outdir, 'train'))
    with pytest.raises(PendingMDRuns):
        problem.run()

    assert problem.outdir is not None
    assert len(_job_list(os.path.join(problem.outdir, 'train'))) == 3
