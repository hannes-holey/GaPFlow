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
import shutil

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

from GaPFlow import Problem
from GaPFlow.io import sanitize_kernel
from tinygp import kernels, transforms

from GaPFlow.models.kernels import _MODULE_CACHE, KernelContext, feature_names, load_kernel

from test_inference import journal_bearing

MATERN_FILE = os.path.join(os.path.dirname(__file__), '..', 'examples', 'kernels', 'matern32.py')


def with_kernel(yml, kernel_file, sections=('press', 'shear')):
    """Add a kernel file to GP sections of a YAML input."""
    for s in sections:
        yml = yml.replace(f'    {s}:\n', f'    {s}:\n        kernel:\n            file: {kernel_file}\n', 1)
    return yml


def run_steps(yml, steps=10):
    problem = Problem.from_string(yml)
    problem._pre_run()
    for _ in range(steps):
        problem.update()
    return problem


@pytest.mark.parametrize('fix_noise', [True, False])
def test_kernel_file_matches_builtin(tmp_path, fix_noise):
    """The built-in Matern kernel as a kernel file gives the same GPs and the same new MD runs."""
    yml = journal_bearing(tmp_path / 'builtin').replace('fix_noise: True', f'fix_noise: {fix_noise}')
    builtin = run_steps(yml)
    yml = journal_bearing(tmp_path / 'file').replace('fix_noise: True', f'fix_noise: {fix_noise}')
    from_file = run_steps(with_kernel(yml, MATERN_FILE))

    assert from_file.pressure.kernel_spec.file == os.path.abspath(MATERN_FILE)
    assert builtin.pressure.kernel_spec.file is None

    # Active learning added the same training points
    np.testing.assert_array_equal(from_file.pressure.database._Xtrain, builtin.pressure.database._Xtrain)
    assert builtin.pressure.database.size > 3

    for name in ['pressure', 'wall_stress_xz']:
        a, b = getattr(builtin, name), getattr(from_file, name)
        for key in ['variance', 'objective', 'maximum_variance', 'lengthscale_0', 'lengthscale_3']:
            np.testing.assert_allclose(b.history[key], a.history[key], rtol=1e-10)
        for x, y in zip(a._infer_mean_var(), b._infer_mean_var()):
            np.testing.assert_allclose(y, x, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize('name, base', [
    ('matern32', kernels.stationary.Matern32(distance=kernels.distance.L2Distance())),
    ('matern52', kernels.stationary.Matern52(distance=kernels.distance.L2Distance())),
    ('squared_exponential', kernels.stationary.ExpSquared()),
])
def test_builtin_kernel_types(name, base):
    """Built-in kernels are amplitude * base(x / lengthscale)."""
    ctx = KernelContext(('rho', 'h'), np.zeros(2), np.ones(2), 5)
    spec = load_kernel(sanitize_kernel({'type': name}))
    assert spec.name == name and spec.file is None
    params = {'log_amp': jnp.log(2.), 'log_scale': jnp.log(jnp.array([0.5, 2.]))}
    X = jnp.array([[0., 0.], [0.3, 1.], [1., -0.5]])
    expected = 2. * transforms.Linear(jnp.array([2., 0.5]), base)
    np.testing.assert_allclose(spec.build(params, ctx)(X), expected(X), rtol=1e-12)
    starts = spec.init_params(ctx, X, None)
    assert len(starts) == 1 and starts[0]['log_scale'].shape == (2,)


def test_builtin_kernel_type_input():
    assert sanitize_kernel({'type': 'RBF'})['type'] == 'squared_exponential'
    assert load_kernel({'type': 'se'}).name == 'squared_exponential'
    assert 'type' not in sanitize_kernel({})
    with pytest.raises(ValueError, match='Unknown built-in kernel'):
        sanitize_kernel({'type': 'matern12'})
    with pytest.raises(ValueError, match='not both'):
        sanitize_kernel({'type': 'matern52', 'file': MATERN_FILE})
    assert sanitize_kernel({'ard': False})['ard'] is False
    assert 'ard' not in sanitize_kernel({'file': MATERN_FILE})
    with pytest.raises(ValueError, match='built-in kernels only'):
        sanitize_kernel({'file': MATERN_FILE, 'ard': False})
    with pytest.raises(TypeError, match='true or false'):
        sanitize_kernel({'ard': 'no'})


@pytest.mark.parametrize('name', ['matern32', 'matern52', 'squared_exponential'])
def test_builtin_kernel_isotropic(name):
    """Without ARD: one lengthscale for all inputs, same as ARD with equal lengthscales."""
    ctx = KernelContext(('rho', 'h'), np.zeros(2), np.ones(2), 5)
    X = jnp.array([[0., 0.], [0.3, 1.], [1., -0.5]])
    iso = load_kernel(sanitize_kernel({'type': name, 'ard': False}))
    ard = load_kernel(sanitize_kernel({'type': name}))
    assert (iso.ard, ard.ard) == (False, True)
    start = iso.init_params(ctx, X, None)[0]
    assert jnp.shape(start['log_scale']) == ()
    assert ard.init_params(ctx, X, None)[0]['log_scale'].shape == (2,)
    params = {'log_amp': jnp.log(2.), 'log_scale': jnp.log(0.7)}
    np.testing.assert_allclose(iso.build(params, ctx)(X),
                               ard.build({**params, 'log_scale': jnp.log(jnp.full(2, 0.7))}, ctx)(X), rtol=1e-12)


@pytest.mark.parametrize('name, ard', [('matern52', True), ('squared_exponential', True), ('matern32', False)])
def test_builtin_kernel_type_active_learning(tmp_path, name, ard):
    """The other built-in kernels (and isotropic ones) train and write the history (variance, lengthscales)."""
    yml = journal_bearing(tmp_path / 'out').replace(
        '    press:\n', f'    press:\n        kernel:\n            type: {name}\n            ard: {ard}\n', 1)
    problem = run_steps(yml, steps=3)
    assert problem.pressure.kernel_spec.name == name
    assert problem.wall_stress_xz.kernel_spec.name == 'matern32'
    assert problem.wall_stress_xz.kernel_spec.ard is True
    history = {k: np.asarray(v, dtype=float) for k, v in problem.pressure.history.items() if k != 'step'}
    assert np.all(np.isfinite(history['variance']))
    assert np.all(np.isfinite(history['lengthscale_0']))
    if not ard:
        np.testing.assert_array_equal(history['lengthscale_0'], history['lengthscale_3'])
        assert 'param_log_scale' in history and 'param_log_scale_0' not in history
    with open(tmp_path / 'out' / 'config.yml') as f:
        kernel = yaml.safe_load(f)['gp']['press']['kernel']
    assert (kernel['type'], kernel['ard']) == (name, ard)


def test_kernel_file_relative_to_yaml(tmp_path):
    """A relative kernel path is resolved from the directory of the YAML file."""
    (tmp_path / 'kernels').mkdir()
    shutil.copy(MATERN_FILE, tmp_path / 'kernels' / 'my_kernel.py')
    yml_file = tmp_path / 'input.yaml'
    yml_file.write_text(with_kernel(journal_bearing(tmp_path / 'out'), 'kernels/my_kernel.py', ['press']))

    cwd = os.getcwd()
    os.chdir(os.path.dirname(__file__))  # elsewhere
    try:
        problem = Problem.from_yaml(str(yml_file))
    finally:
        os.chdir(cwd)

    assert problem.pressure.kernel_spec.file == str(tmp_path / 'kernels' / 'my_kernel.py')
    assert problem.wall_stress_xz.kernel_spec.file is None

    with open(tmp_path / 'out' / 'config.yml') as f:
        config = yaml.safe_load(f)
    assert config['gp']['press']['kernel']['source'] == str(tmp_path / 'kernels' / 'my_kernel.py')


def test_kernel_options_and_context(tmp_path):
    """Options reach the kernel functions; the context describes the inputs and their normalization."""
    kernel_file = tmp_path / 'spy.py'
    kernel_file.write_text("""
import jax.numpy as jnp
from tinygp import kernels

SEEN = {}

def init_params(ctx, X, Y, options):
    SEEN['ctx'], SEEN['X'], SEEN['options'] = ctx, X, options
    return [{'log_amp': jnp.log(0.1), 'log_ell': jnp.log(0.5)},
            {'log_amp': jnp.log(1.), 'log_ell': jnp.log(options['ell'])}]

def build_kernel(params, ctx, options):
    return jnp.exp(params['log_amp']) * kernels.ExpSquared(scale=jnp.exp(params['log_ell']))
""")
    yml = journal_bearing(tmp_path / 'out', active_learning=False)
    yml = yml.replace('    press:\n', f'    press:\n        kernel:\n            file: {kernel_file}\n'
                      '            options: {ell: 0.3}\n', 1)
    problem = Problem.from_string(yml)
    problem._pre_run()

    module = next(m for k, m in _MODULE_CACHE.items() if k.startswith(f'{kernel_file}:'))
    seen = module.SEEN
    ctx = seen['ctx']
    assert seen['options'] == {'ell': 0.3}
    assert ctx.features == ('rho', 'h')
    assert ctx.n_train == problem.pressure.database.size
    # Normalized training inputs back to physical units
    X_phys = np.asarray(problem.pressure.database._Xtrain)
    np.testing.assert_allclose(ctx.to_physical(np.asarray(seen['X'])[:, ctx.dim('h')], 'h'), X_phys[:, 3])
    # Custom kernel: no Matern variance and lengthscales in the history
    assert np.isnan(problem.pressure.kernel_variance)


def test_feature_names():
    assert feature_names([0, 3]) == ('rho', 'h')
    assert feature_names([0, 8, 9], num_extra_features=1, derived_expressions=['U / h']) == ('rho', 'f[8]', 'U / h')
    ctx = KernelContext(('rho', 'h'), np.array([0.5, 10.]), np.array([0.2, 40.]), 5)
    assert ctx.dim('h') == 1
    assert np.isclose(ctx.to_physical(0.5, 'h'), 30.)
    with pytest.raises(ValueError, match='active_dims'):
        ctx.dim('jx')


def test_kernel_input_errors(tmp_path):
    assert sanitize_kernel(None) == {'file': None, 'options': {}, 'warm_start': False, 'ard': True}
    assert load_kernel(None).name == 'matern32'
    with pytest.raises(FileNotFoundError):
        sanitize_kernel({'file': 'missing.py'}, base_dir=str(tmp_path))
    with pytest.raises(ValueError, match='Unknown'):
        sanitize_kernel({'file': MATERN_FILE, 'option': {}})
    with pytest.raises(TypeError):
        sanitize_kernel('matern32')
    incomplete = tmp_path / 'incomplete.py'
    incomplete.write_text('def init_params(ctx, X, Y, options):\n    return {}\n')
    with pytest.raises(AttributeError, match='build_kernel'):
        sanitize_kernel({'file': str(incomplete)})
    bad = tmp_path / 'bad.py'
    bad.write_text('def init_params(ctx, X, Y, options):\n    return 1.\n\n'
                   'def build_kernel(params, ctx, options):\n    return None\n')
    with pytest.raises(TypeError, match='dict'):
        load_kernel({'file': str(bad)}).init_params(None, jnp.zeros((1, 1)), jnp.zeros(1))


# A non-stationary kernel for the tests: Matern 3/2 plus a cosine in h (in physical units)
# whose amplitude decays with h
DECAYING_COSINE = """
import jax.numpy as jnp
from tinygp import kernels, transforms


class DecayingCosine(kernels.Kernel):
    weight: jnp.ndarray
    freq: jnp.ndarray
    decay: jnp.ndarray
    dim: int
    h_scale: float
    h_shift: float

    def evaluate(self, X1, X2):
        h1 = X1[self.dim] * self.h_scale + self.h_shift
        h2 = X2[self.dim] * self.h_scale + self.h_shift
        envelope = jnp.exp(-(h1 + h2 - 2. * self.h_shift) / self.decay)
        return self.weight * envelope * jnp.cos(2. * jnp.pi * self.freq * (h1 - h2))


def init_params(ctx, X, Y, options):
    return [{'log_amp': jnp.log(1.), 'log_scale': jnp.log(0.5 * jnp.ones(len(ctx.features))),
             'log_w': jnp.log(0.5), 'log_mu': jnp.log(jnp.array([1. / period])), 'log_decay': jnp.log(4.)}
            for period in options['periods']]


def build_kernel(params, ctx, options):
    matern = jnp.exp(params['log_amp']) * transforms.Linear(
        jnp.exp(-params['log_scale']), kernels.stationary.Matern32(distance=kernels.distance.L2Distance()))
    dim = ctx.dim('h')
    return matern + DecayingCosine(jnp.exp(params['log_w']), jnp.exp(params['log_mu'][0]),
                                   jnp.exp(params['log_decay']), dim,
                                   float(ctx.x_scale[dim]), float(ctx.x_shift[dim]))
"""


def test_nonstationary_kernel_active_learning(tmp_path):
    """A non-stationary kernel trains, selects new MD runs (with similarity check) and writes its history."""
    kernel_file = tmp_path / 'decaying_cosine.py'
    kernel_file.write_text(DECAYING_COSINE)
    yml = journal_bearing(tmp_path / 'out').replace('    press:\n', f"""    press:
        similarity_check: True
        kernel:
            file: {kernel_file}
            options: {{periods: [4., 6.]}}
            warm_start: True
""", 1)
    problem = run_steps(yml, steps=10)
    gp = problem.pressure

    assert gp.database.size > 3  # active learning added MD runs
    assert gp.params['log_mu'].shape == (1,)
    assert all(np.all(np.isfinite(v)) for v in gp.params.values())

    # One history column per hyperparameter entry; Matern-only columns are NaN
    history = gp.history
    assert np.all(np.isfinite(np.asarray(history['param_log_mu_0'], dtype=float)))
    assert np.all(np.isfinite(np.asarray(history['param_log_decay'], dtype=float)))
    assert np.all(np.isnan(np.asarray(history['variance'], dtype=float)))
    assert len({len(v) for v in history.values()}) == 1

    # Warm start: the previous hyperparameters are an additional start
    gp._kernel_ctx = gp.kernel_context
    assert len(gp._init_params()) == 2 + 1


def test_kernel_file_copied_to_output(tmp_path):
    """The output directory holds a copy of the kernel file; its config.yml can be rerun."""
    yml = with_kernel(journal_bearing(tmp_path / 'out', active_learning=False), MATERN_FILE, ['press', 'shear'])
    problem = Problem.from_string(yml)
    problem._pre_run()

    copy = tmp_path / 'out' / 'kernels' / 'matern32.py'
    assert copy.read_bytes() == open(MATERN_FILE, 'rb').read()
    with open(tmp_path / 'out' / 'config.yml') as f:
        config = yaml.safe_load(f)
    for section in ['press', 'shear']:
        kernel = config['gp'][section]['kernel']
        assert kernel['file'] == os.path.join('kernels', 'matern32.py')
        assert kernel['source'] == os.path.abspath(MATERN_FILE)
        assert kernel['sha256'] == problem.pressure.kernel_spec.sha256
    # The input sections are unchanged (original file)
    assert problem.pressure.kernel_spec.file == os.path.abspath(MATERN_FILE)

    # Rerun from the written config: the copy is used (relative to config.yml)
    sanitized = sanitize_kernel(config['gp']['press']['kernel'], base_dir=str(tmp_path / 'out'))
    assert sanitized['file'] == str(copy)
    assert load_kernel(sanitized).sha256 == kernel['sha256']

    # A changed kernel file is reported
    copy.write_text(copy.read_text() + '\n# changed\n')
    with pytest.warns(UserWarning, match='checksum'):
        sanitize_kernel(config['gp']['press']['kernel'], base_dir=str(tmp_path / 'out'))


def test_correlation_matches_variance_normalization(tmp_path):
    """For the Matern kernel, the kernel correlation is k(x, x') divided by the kernel variance."""
    problem = run_steps(journal_bearing(tmp_path / 'out', active_learning=False), steps=1)
    gp = problem.pressure
    X = gp.Xtrain
    np.testing.assert_allclose(gp._correlation(X[:1], X), gp.gp.kernel(X[:1], X) / gp.kernel_variance, rtol=1e-12)
    np.testing.assert_allclose(gp._correlation(X, X).diagonal(), 1., rtol=1e-12)
