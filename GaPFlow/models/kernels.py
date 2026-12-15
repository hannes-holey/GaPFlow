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
"""GP kernels: the built-in stationary kernels and user-defined kernels from a Python file.

A kernel file is a Python module with two functions::

    def init_params(ctx, X, Y, options):
        # Starting values of the hyperparameters: a dict of JAX arrays,
        # or a list of such dicts (several starts, the best fit is kept)
        ...

    def build_kernel(params, ctx, options):
        # The tinygp kernel (without observation noise) for these hyperparameters
        ...

``ctx`` is a :class:`KernelContext` (the GP's input features and their current
normalization), ``X`` and ``Y`` are the normalized training data, ``options`` is
the ``options`` dict of the ``kernel`` entry in the YAML input. GaPFlow adds the
observation noise (and the jitter, without ``fix_noise``) itself.

YAML input (per GP section)::

    gp:
      press:
        kernel:
          file: kernels/my_kernel.py  # relative to the YAML file
          options: {periods: [4.3]}

Without a ``file``, a built-in stationary kernel is used, selected by ``type``:
``matern32`` (default), ``matern52`` or ``squared_exponential`` (alias ``rbf``). With
``ard: true`` (default), it has one lengthscale per input dimension (automatic relevance
determination), with ``ard: false`` a single lengthscale for all inputs::

    gp:
      press:
        kernel:
          type: matern52
          ard: false

With ``warm_start: true``, every training after the first also starts from the previous
hyperparameters, and the best fit is kept.

The kernel file is copied into the output directory (``kernels/``); the ``config.yml``
written there refers to the copy and its SHA-256 checksum, so that it can be rerun.
"""
import hashlib
import importlib.util
import os
import shutil
import warnings
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable

import jax.numpy as jnp
import numpy as np
from tinygp import kernels, transforms

# Names of the base input features (index in the database inputs)
FEATURE_NAMES = ('rho', 'jx', 'jy', 'h', 'dhdx', 'dhdy', 'U', 'V')


@dataclass(frozen=True)
class KernelContext:
    """Input features of a GP and their normalization at the time of training.

    The GP inputs are normalized, ``x = (x_phys - x_shift) / x_scale``, with factors that
    change when the database grows. Kernels that need physical units (e.g. a period
    in Angstrom) convert with :meth:`to_physical`.

    Attributes
    ----------
    features : tuple of str
        Names of the GP inputs (the active dimensions): ``rho, jx, jy, h, dhdx, dhdy, U, V``,
        ``f[i]`` for extra features, or the expression of a derived feature.
    x_shift, x_scale : np.ndarray
        Normalization of the GP inputs.
    n_train : int
        Number of training samples.
    """
    features: tuple
    x_shift: np.ndarray
    x_scale: np.ndarray
    n_train: int

    def dim(self, name: str) -> int:
        """Column of the input feature ``name`` in the GP inputs."""
        try:
            return self.features.index(name)
        except ValueError:
            raise ValueError(f"Feature '{name}' is not a GP input (inputs: {', '.join(self.features)}). "
                             "Add it to active_dims.") from None

    def to_physical(self, x, name: str):
        """Physical value of the normalized input ``x`` of feature ``name``."""
        i = self.dim(name)
        return x * self.x_scale[i] + self.x_shift[i]


def feature_names(active_dims, num_extra_features: int = 0, derived_expressions=()) -> tuple:
    """Names of the input features with indices ``active_dims``.

    Index layout of the database inputs: base features (``FEATURE_NAMES``), extra features
    (``f[i]``), derived features (their expression).
    """
    first_derived = len(FEATURE_NAMES) + num_extra_features

    def name(i):
        if i < len(FEATURE_NAMES):
            return FEATURE_NAMES[i]
        if i < first_derived:
            return f'f[{i}]'
        return list(derived_expressions)[i - first_derived]

    return tuple(name(i) for i in active_dims)


# ----------------------------------------------------------------------
# Built-in kernels
# ----------------------------------------------------------------------
def stationary_init_params(ctx: KernelContext, X, Y, options: dict, ard: bool = True) -> dict:
    """Unit amplitude, lengthscale 0.5 (normalized inputs).

    With ARD (automatic relevance determination) one lengthscale per input dimension,
    else a single (scalar) lengthscale for all dimensions.
    """
    return {
        "log_amp": jnp.log(1.),
        "log_scale": jnp.log(jnp.ones(len(ctx.features)) * 0.5) if ard else jnp.log(0.5),
    }


def _anisotropic(base):
    """``build_kernel`` of a stationary kernel: amplitude * base(x / lengthscale).

    The lengthscale is a vector (ARD) or a scalar (isotropic), see :func:`stationary_init_params`.
    """
    def build_kernel(params: dict, ctx: KernelContext, options: dict):
        return jnp.exp(params["log_amp"]) * transforms.Linear(jnp.exp(-params["log_scale"]), base())
    return build_kernel


matern32_build_kernel = _anisotropic(lambda: kernels.stationary.Matern32(distance=kernels.distance.L2Distance()))
matern32_build_kernel.__doc__ = "Matérn 3/2 kernel."
matern52_build_kernel = _anisotropic(lambda: kernels.stationary.Matern52(distance=kernels.distance.L2Distance()))
matern52_build_kernel.__doc__ = "Matérn 5/2 kernel."
squared_exponential_build_kernel = _anisotropic(lambda: kernels.stationary.ExpSquared())
squared_exponential_build_kernel.__doc__ = "Squared exponential (RBF) kernel."

#: Built-in kernels: name -> (init_params, build_kernel)
BUILTIN_KERNELS = {
    'matern32': (stationary_init_params, matern32_build_kernel),
    'matern52': (stationary_init_params, matern52_build_kernel),
    'squared_exponential': (stationary_init_params, squared_exponential_build_kernel),
}

#: Alternative names of built-in kernels
BUILTIN_ALIASES = {
    'rbf': 'squared_exponential',
    'se': 'squared_exponential',
    'exp_squared': 'squared_exponential',
}


def builtin_kernel_name(name: str) -> str:
    """Canonical name of a built-in kernel (resolves aliases, case-insensitive)."""
    key = str(name).lower()
    key = BUILTIN_ALIASES.get(key, key)
    if key not in BUILTIN_KERNELS:
        raise ValueError(f"Unknown built-in kernel '{name}' "
                         f"(available: {', '.join(list(BUILTIN_KERNELS) + list(BUILTIN_ALIASES))})")
    return key


# ----------------------------------------------------------------------
# Kernel specification
# ----------------------------------------------------------------------
@dataclass
class Kernel:
    """A GP kernel: how to build it and where its hyperparameters start.

    Use :func:`load_kernel` to create one from the ``kernel`` entry of the GP input.
    """
    name: str
    init_params_func: Callable
    build_kernel_func: Callable
    options: dict = field(default_factory=dict)
    warm_start: bool = False
    ard: bool | None = None  # built-in kernels: one lengthscale per input (True) or one for all
    file: str | None = None
    sha256: str | None = None

    def init_params(self, ctx: KernelContext, X, Y) -> list[dict]:
        """Starting values of the hyperparameters, always as a list of starts."""
        starts = self.init_params_func(ctx, X, Y, self.options)
        starts = starts if isinstance(starts, (list, tuple)) else [starts]
        if len(starts) == 0 or not all(isinstance(s, dict) for s in starts):
            raise TypeError(f"init_params of kernel '{self.name}' must return a dict or a list of dicts.")
        return list(starts)

    def build(self, params: dict, ctx: KernelContext):
        """The tinygp kernel for the hyperparameters ``params``."""
        return self.build_kernel_func(params, ctx, self.options)


_MODULE_CACHE: dict[str, Any] = {}


def _load_module(path: str):
    """Import a kernel file (once per file and content)."""
    with open(path, 'rb') as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    key = f'{path}:{digest}'
    if key not in _MODULE_CACHE:
        stem = os.path.splitext(os.path.basename(path))[0]
        spec = importlib.util.spec_from_file_location(f'gapflow_kernel_{stem}_{digest[:12]}', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULE_CACHE[key] = module
    return _MODULE_CACHE[key], digest


def file_sha256(path: str) -> str:
    """SHA-256 checksum of a file."""
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def copy_kernel_files(gp: dict | None, outdir: str) -> dict | None:
    """Copy the kernel files of all GP sections into ``outdir/kernels``.

    Parameters
    ----------
    gp : dict or None
        Sanitized GP input.
    outdir : str
        Output directory.

    Returns
    -------
    dict or None
        Copy of ``gp`` for the output ``config.yml``: kernel files refer to the copies
        (relative to ``outdir``), with checksum and original path.
    """
    if gp is None:
        return None
    gp = deepcopy(gp)
    copies = {}  # source -> relative path of the copy
    for section in gp.values():
        if not isinstance(section, dict) or not (section.get('kernel') or {}).get('file'):
            continue
        kernel = section['kernel']
        src = kernel['file']
        if src not in copies:
            name = os.path.basename(src)
            stem, ext = os.path.splitext(name)
            i = 1
            while os.path.join('kernels', name) in copies.values():  # same name, other file
                name = f'{stem}_{i}{ext}'
                i += 1
            os.makedirs(os.path.join(outdir, 'kernels'), exist_ok=True)
            shutil.copyfile(src, os.path.join(outdir, 'kernels', name))
            copies[src] = os.path.join('kernels', name)
        kernel['file'] = copies[src]
        kernel['source'] = src
        kernel['sha256'] = file_sha256(src)
    return gp


def load_kernel(config: dict | None) -> Kernel:
    """Kernel from the (sanitized) ``kernel`` entry of a GP section.

    Parameters
    ----------
    config : dict or None
        ``{'file': path or None, 'type': name or None, 'options': dict, 'warm_start': bool}``,
        optionally with the ``sha256`` checksum the file must have (a warning if not). Without a
        file: the built-in kernel ``type`` (``matern32``, ``matern52`` or ``squared_exponential``;
        default ``matern32``), with one lengthscale per input if ``ard`` (default ``True``),
        else one for all inputs.

    Returns
    -------
    Kernel
    """
    config = config or {}
    options = dict(config.get('options') or {})
    warm_start = bool(config.get('warm_start', False))
    path = config.get('file')

    if path is None:
        name = builtin_kernel_name(config.get('type') or 'matern32')
        init_params, build_kernel = BUILTIN_KERNELS[name]
        ard = bool(config.get('ard', True))
        return Kernel(name, partial(init_params, ard=ard), build_kernel, options,
                      warm_start=warm_start, ard=ard)

    if not os.path.isfile(path):
        raise FileNotFoundError(f"Kernel file not found: {path}")

    module, digest = _load_module(path)
    if config.get('sha256') and config['sha256'] != digest:
        warnings.warn(f"Kernel file {path} differs from the one used before (checksum mismatch).")
    for func in ('init_params', 'build_kernel'):
        if not callable(getattr(module, func, None)):
            raise AttributeError(f"Kernel file {path} must define a function '{func}'.")

    return Kernel(os.path.basename(path), module.init_params, module.build_kernel, options,
                  warm_start=warm_start, file=path, sha256=digest)
