#
# Copyright 2025-2026 Hannes Holey
#           2025 Christoph Huber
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

"""Helper functions for input and output operations.

Mainly functions that sanitize the user input from YAML configuration files.
"""


import os
import shutil
import logging
from datetime import datetime
import yaml
import polars as pl


def print_header(s, n=60, f0='*', f1=' '):

    if len(s) > n:
        n = len(s) + 4

    w = n + len(s) % 2
    b = (w - len(s)) // 2 - 1
    print(w * f0)
    print(f0 + b * f1 + s + b * f1 + f0)
    print(w * f0)


def print_dict(d):
    for k, v in d.items():
        if not isinstance(v, dict):
            print(f'  - {k:<25s}: {v}')
        else:
            print(f'  - {k}:')
            for kk, vv in v.items():
                print(f'    - {kk:<23s}: {vv}')


def _get_output_path(name, use_tstamp=True):

    if use_tstamp:
        timestamp = datetime.now().replace(microsecond=0).strftime("%Y-%m-%d_%H%M%S") + '_'
    else:
        timestamp = ''

    outbase = os.path.dirname(name)
    outname = timestamp + os.path.basename(name)
    outdir = os.path.join(outbase, outname)

    return outdir


def create_output_directory(name, use_tstamp=True, return_created=False):
    """Create the output directory (an existing one must be empty).

    With ``return_created``, also returns whether the directory was created (not existing before).
    """

    outdir = _get_output_path(name, use_tstamp)
    created = not os.path.exists(outdir)

    if created:
        os.makedirs(outdir)
    else:
        if len(os.listdir(outdir)) > 0:
            raise RuntimeError('Output path exists and is not empty.')

    print_header(f"Writing output into: {outdir}", f0=' ', f1=' ')

    return (outdir, created) if return_created else outdir


def remove_output_directory(outdir, created=True):
    """Remove an output directory, or only its content if it existed before (see create_output_directory).

    Log files in the directory are closed first.
    """
    outdir = os.path.abspath(outdir)

    for name, lg in list(logging.root.manager.loggerDict.items()):
        if not (name.startswith('gapflow') and isinstance(lg, logging.Logger)):
            continue
        for h in list(lg.handlers):
            if isinstance(h, logging.FileHandler) and os.path.dirname(os.path.abspath(h.baseFilename)) == outdir:
                lg.removeHandler(h)
                h.close()

    if created:
        shutil.rmtree(outdir)
    else:
        for entry in os.listdir(outdir):
            path = os.path.join(outdir, entry)
            if os.path.isdir(path) and not os.path.islink(path):
                shutil.rmtree(path)
            else:
                os.remove(path)


def write_yaml(output_dict, fname):

    with open(fname, 'w') as FILE:
        yaml.dump(output_dict, FILE)


def history_to_csv(fname, out):
    df = pl.DataFrame(out)
    df.write_csv(fname)


def read_yaml_input(file):

    print_header("PROBLEM SETUP")

    # Relative paths in the input (kernel files) are relative to the input file,
    # or to the working directory for input without a file (e.g. a string)
    name = getattr(file, 'name', None)
    base_dir = os.path.dirname(os.path.abspath(name)) if isinstance(name, str) else os.getcwd()

    # TODO: check if complete
    sanitizing_functions = {'options': sanitize_options,
                            'grid': sanitize_grid,
                            'geometry': sanitize_geometry,
                            'numerics': sanitize_numerics,
                            'properties': sanitize_properties,
                            'gp': sanitize_gp,
                            'db': sanitize_db,
                            'md': sanitize_md}

    sanitized_dict = {}

    raw_dict = yaml.full_load(file)

    for key, func in sanitizing_functions.items():
        print(f'- {key}:')
        val = raw_dict.get(key)
        if val is None:
            sanitized_dict[key] = None
        elif key == 'gp':
            sanitized_dict[key] = func(val, base_dir=base_dir)
        else:
            sanitized_dict[key] = func(val)

    print_header("PROBLEM SETUP COMPLETED")

    return sanitized_dict


def sanitize_options(d):
    out = {}
    out['output'] = str(d.get('output', 'example'))
    out['write_freq'] = int(d.get('write_freq', 1000))
    out['use_tstamp'] = bool(d.get('use_tstamp', True))
    out['silent'] = bool(d.get('silent', False))

    print_dict(out)

    return out


def sanitize_grid(d):

    out = {}

    # x
    out['Nx'] = int(d.get('Nx', 100))
    if 'Lx' in d.keys():
        out['Lx'] = float(d.get('Lx', 1.))
        out['dx'] = out['Lx'] / out['Nx']
    elif 'dx' in d.keys():
        out['dx'] = float(d.get('dx', 0.1))
        out['Lx'] = out['dx'] * out['Nx']
    else:
        raise IOError("Must specify grid size (Nx) with either dx or Lx.")

    # y
    out['Ny'] = int(d.get('Ny', 1))
    if 'Ly' in d.keys():
        out['Ly'] = float(d.get('Ly', 1.))
        out['dy'] = out['Ly'] / out['Ny']
    elif 'dy' in d.keys():
        out['dy'] = float(d.get('dy', 0.1))
        out['Ly'] = out['dy'] * out['Ny']
    else:
        raise IOError("Must specify grid size (Ny) with either dy or Ly.")

    ndim = int(out['Nx'] > 1) + int(out['Ny'] > 1)
    out['dim'] = ndim

    # x BCs
    bc_xE = list(d.get('xE', ['P', 'P', 'P']))
    bc_xW = list(d.get('xW', ['P', 'P', 'P']))

    assert all([b in ['P', 'N', 'D'] for b in bc_xE])
    assert all([b in ['P', 'N', 'D'] for b in bc_xW])

    out['bc_xE_P'] = [b == 'P' for b in bc_xE]
    out['bc_xE_D'] = [b == 'D' for b in bc_xE]
    out['bc_xE_N'] = [b == 'N' for b in bc_xE]
    out['bc_xW_P'] = [b == 'P' for b in bc_xW]
    out['bc_xW_D'] = [b == 'D' for b in bc_xW]
    out['bc_xW_N'] = [b == 'N' for b in bc_xW]

    if any(out['bc_xE_D']):
        out['bc_xE_D_val'] = d.get('xE_D', 1.)
        if out['bc_xE_D_val'] is None:
            raise IOError("Need to specify Dirichlet BC value")

    if any(out['bc_xW_D']):
        out['bc_xW_D_val'] = d.get('xW_D', 1.)
        if out['bc_xW_D_val'] is None:
            raise IOError("Need to specify Dirichlet BC value")

    assert all([e == w for e, w in zip(out['bc_xE_P'], out['bc_xW_P'])])

    # y BCs
    bc_yS = list(d.get('yS', ['P', 'P', 'P']))
    bc_yN = list(d.get('yN', ['P', 'P', 'P']))

    assert all([b in ['P', 'N', 'D'] for b in bc_yS])
    assert all([b in ['P', 'N', 'D'] for b in bc_yN])

    out['bc_yS_P'] = [b == 'P' for b in bc_yS]
    out['bc_yS_D'] = [b == 'D' for b in bc_yS]
    out['bc_yS_N'] = [b == 'N' for b in bc_yS]
    out['bc_yN_P'] = [b == 'P' for b in bc_yN]
    out['bc_yN_D'] = [b == 'D' for b in bc_yN]
    out['bc_yN_N'] = [b == 'N' for b in bc_yN]

    if any(out['bc_yS_D']):
        out['bc_yS_D_val'] = d.get('yS_D', None)
        if out['bc_yS_D_val'] is None:
            raise IOError("Need to specify Dirichlet BC value")

    if any(out['bc_yN_D']):
        out['bc_yN_D_val'] = d.get('yN_D', None)
        if out['bc_yN_D_val'] is None:
            raise IOError("Need to specify Dirichlet BC value")

    assert all([s == n for s, n in zip(out['bc_yS_P'], out['bc_yN_P'])])

    print_dict(out)

    return out


def sanitize_geometry(d):

    available = ['journal', 'inclined', 'parabolic', 'cdc', 'asperity']
    out = {}

    out['U'] = float(d.get('U', 1.))
    out['V'] = float(d.get('V', 0.))
    out['type'] = str(d.get('type', 'none'))
    out['flip'] = bool(d.get('flip', False))

    if out['type'] not in available:
        raise IOError("Specify a valid geometry type")

    if out['type'] == 'journal':
        if "CR" in d.keys() and 'eps' in d.keys():
            out["CR"] = float(d.get("CR"))
            out["eps"] = float(d.get("eps"))
        elif "hmin" in d.keys() and 'hmax' in d.keys():
            out["hmin"] = float(d.get("hmin"))
            out["hmax"] = float(d.get("hmax"))
        else:
            raise IOError("Need to specify either clearance ratio and eccentrity or min/max gap height")
    elif out['type'] == 'inclined':
        out['hmax'] = float(d.get('hmax'))
        out['hmin'] = float(d.get('hmin'))
    elif out['type'] == 'parabolic':
        out['hmin'] = float(d.get('hmin'))
        out['hmax'] = float(d.get('hmax'))
    elif out['type'] == 'cdc':
        out['hmin'] = float(d.get('hmin'))
        out['hmax'] = float(d.get('hmax'))
        out['b'] = float(d.get('b'))
    elif out['type'] == 'asperity':
        out['hmin'] = float(d.get('hmin'))
        out['hmax'] = float(d.get('hmax'))
        out['num'] = int(d.get('num', 1))

    print_dict(out)

    return out


def sanitize_properties(d):

    out = {}

    # Viscsosities
    out['shear'] = float(d.get('shear', -1.))
    if out['shear'] < 0.:
        raise IOError("Specify a a (non-negative) shear viscosity")
    out['bulk'] = float(d.get('bulk', -1.))
    if out['shear'] < 0.:
        raise IOError("Specify a a (non-negative) bulk viscosity")

    # EOS
    available_eos = ['DH', 'PL', 'vdW', 'MT', 'cubic', 'BWR', 'Bayada', 'MD']
    out['EOS'] = str(d.get('EOS', 'none'))

    if out['EOS'] not in available_eos:
        raise IOError("Specify a valid equation of state")

    if out['EOS'] == 'DH':
        keys = ['rho0', 'P0', 'C1', 'C2']
        defaults = [877.7007, 101325, 3.5e10, 1.23]

    elif out['EOS'] == 'PL':
        keys = ['rho0', 'P0', 'alpha']
        defaults = [1.1853, 101325, 0.]

    elif out["EOS"] == "vdW":
        keys = ['M', 'T', 'a', 'b']
        defaults = [39.948, 100., 1.355, 0.03201]

    elif out["EOS"] == "MT":
        keys = ['rho0', 'P0', 'K', 'n']
        defaults = [700., 0.101e6, .557e9, 7.33]

    elif out["EOS"] == "cubic":
        keys = ['a', 'b', 'c', 'd']
        defaults = [15.2, -9.6, 3.35, -0.07]

    elif out["EOS"] == "BWR":
        keys = ['T', 'gamma']
        defaults = [2., 3.0]

    elif out["EOS"] == "Bayada":
        keys = ['rho_l', 'rho_v', 'c_l', 'c_v']
        defaults = [850., 0.019, 1600., 352.]
    elif out["EOS"] == "MD":
        keys = ['rho0']
        defaults = [1.]

    for k, de in zip(keys, defaults):
        out[k] = float(d.get(k, de))

    # TODO: default rho0s for vdW, cubic, BWR, Bayada
    if 'rho0' not in out.keys():
        out['rho0'] = float(d.get('rho0', 1.))

    # Non-Newtonian behavior
    # Piezoviscosity: Barus, Roelands
    available_piezo = ['Barus', 'Roelands', 'Dukler', 'McAdams']
    if 'piezo' in d.keys():
        out['piezo'] = {}
        out['piezo']['name'] = str(d['piezo'].get('name', 'none'))

        if out['piezo']['name'] == "Roelands":
            keys = ['mu_inf', 'p_ref', 'z']
            defaults = [1.e-3, 1.96e8, 0.68]
        elif out['piezo']['name'] == "Barus":
            keys = ['aB']
            defaults = [20e-9]
        elif (out['piezo']['name'] == "Dukler") or (out['piezo']['name'] == "McAdams"):
            keys = ['eta_v', 'rho_l', 'rho_v']
            defaults = [3.9e-5, 850., 0.019]

        if out['piezo']['name'] in available_piezo:
            for k, de in zip(keys, defaults):
                out['piezo'][k] = float(d['piezo'].get(k, de))

    # Shear-thinning:
    available_thinning = ['Carreau', 'Eyring']

    if 'thinning' in d.keys():
        out["thinning"] = {}
        out["thinning"]["name"] = str(d['thinning'].get('name', 'none'))

        if out['thinning']['name'] == "Carreau":
            keys = ['mu_inf', 'lam', 'a', 'N']
            defaults = [1.e-9, 1e-6, 2., 0.6]
        elif out['thinning']['name'] == "Eyring":
            keys = ['tauE']
            defaults = [5.e5, ]

        if out['thinning']['name'] in available_thinning:
            for k, de in zip(keys, defaults):
                out['thinning'][k] = float(d['thinning'].get(k, de))

    # Elastic Deformation
    if 'elastic' in d.keys():
        out['elastic'] = {}
        out['elastic']['enabled'] = True
        out['elastic']['E'] = float(d['elastic'].get('E', 210e09))
        out['elastic']['v'] = float(d['elastic'].get('v', 0.3))
        out['elastic']['alpha_underrelax'] = float(d['elastic'].get('alpha_underrelax', 1e-03))
        out['elastic']['n_images'] = int(d['elastic'].get('n_images', 10))
    else:
        out['elastic'] = {}
        out['elastic']['enabled'] = False

    print_dict(out)

    return out


def sanitize_numerics(d):

    out = {}

    out['tol'] = float(d.get('tol', 1e-6))
    out['max_it'] = int(d.get('max_it', 1000))
    out['dt'] = float(d.get('dt', 3e-10))
    out['adaptive'] = bool(d.get('adaptive', False))
    out['CFL'] = float(d.get('CFL', 0.5))
    out['MC_order'] = int(d.get('MC_order', 1))

    print_dict(out)

    return out


def sanitize_kernel(k, base_dir=None):
    """Sanitize the ``kernel`` entry of a GP section.

    ``file``: Python file defining ``init_params`` and ``build_kernel`` (see
    :mod:`GaPFlow.models.kernels`), relative to ``base_dir``; without it, the built-in
    kernel selected by ``type`` (``matern32`` (default), ``matern52``, ``squared_exponential``),
    with one lengthscale per input if ``ard`` (default ``True``), else one for all inputs.
    ``options``: passed to both functions. ``warm_start``: also start
    each training from the previous hyperparameters. ``sha256`` and ``source`` are written
    to the output ``config.yml`` (checksum and original path of the copied kernel file).
    """
    from .models.kernels import builtin_kernel_name, load_kernel

    if k is None:
        k = {}
    if not isinstance(k, dict):
        raise TypeError(f"'kernel' must be a mapping with 'file' and 'options', got {k!r}")
    allowed = {'file', 'type', 'ard', 'options', 'warm_start', 'sha256', 'source'}
    unknown = set(k) - allowed
    if unknown:
        raise ValueError(f"Unknown 'kernel' entries: {sorted(unknown)} (allowed: {sorted(allowed)})")

    out = {'file': None, 'options': dict(k.get('options') or {}), 'warm_start': bool(k.get('warm_start', False))}
    if k.get('file') is not None:
        path = os.path.expanduser(str(k['file']))
        out['file'] = os.path.abspath(os.path.join(base_dir or os.getcwd(), path))
        if k.get('sha256'):
            out['sha256'] = str(k['sha256'])
    if k.get('type') is not None:
        if out['file'] is not None:
            raise ValueError("'kernel' takes either 'file' or 'type', not both")
        out['type'] = builtin_kernel_name(k['type'])
    if out['file'] is None:
        ard = k.get('ard', True)
        if not isinstance(ard, bool):
            raise TypeError(f"'kernel: ard' must be true or false, got {ard!r}")
        out['ard'] = ard
    elif 'ard' in k:
        raise ValueError("'kernel: ard' applies to built-in kernels only (use 'options' for kernel files)")

    # Fail early: the file must exist and define both functions
    load_kernel(out)

    return out


def sanitize_gp(d, base_dir=None):

    out = {}
    use_press_gp = 'press' in d.keys()
    use_shear_gp = 'shear' in d.keys()
    use_lateral_gp = 'lateral' in d.keys()

    out['press_gp'] = bool(use_press_gp)
    out['shear_gp'] = bool(use_shear_gp)
    out['lateral_gp'] = bool(use_lateral_gp)

    # Derived features are shared across all GP models (same _Xtest layout).
    out['derived_features'] = list(d.get('derived_features', []))

    # press: wall normal stress (zz), shear: wall shear stresses (xz, yz),
    # lateral: gap-averaged lateral normal stresses (xx, yy), optional
    for sk, active in zip(['press', 'shear', 'lateral'], [use_press_gp, use_shear_gp, use_lateral_gp]):
        if active:
            out[sk] = {}
            ds = d[sk]
            out[sk]['obs_stddev'] = float(ds.get('obs_stddev', 0.))
            out[sk]['fix_noise'] = bool(ds.get('fix_noise', True))
            out[sk]['max_steps'] = int(ds.get('max_steps', 5))
            out[sk]['pause_steps'] = int(ds.get('pause_steps', 1000))
            # The lateral stresses only monitor their variance by default, new MD runs are
            # triggered by the wall stresses (all stresses are measured in every run)
            out[sk]['active_learning'] = bool(ds.get('active_learning', sk != 'lateral'))
            out[sk]['similarity_check'] = bool(ds.get('similarity_check', False))
            out[sk]['allowed_skips'] = int(ds.get('allowed_skips', 0))
            out[sk]['pause_on_high_residual'] = bool(ds.get('pause_on_high_residual', False))

            out[sk]['tolerance_protocol'] = ds.get('tolerance_protocol', 'rtol_delta')
            assert out[sk]['tolerance_protocol'] in ['rtol_delta', 'sigmoid', 'linear']
            out[sk]['atol'] = float(ds.get('atol', 1.))
            out[sk]['rtol'] = float(ds.get('rtol', 0.))
            out[sk]['atol_reduction_factor'] = float(ds.get('atol_reduction_factor', 0.5))
            out[sk]['tol_rmid'] = float(ds.get('tol_rmid', 1e-6))
            out[sk]['tol_alpha'] = float(ds.get('tol_alpha', 2.))

            out[sk]['kernel'] = sanitize_kernel(ds.get('kernel'), base_dir)

            # For shear/2D: need to distinguish (x and y)
            if sk in ('press', 'lateral'):
                out[sk]['active_dims'] = list(ds.get('active_dims', [0, 3]))
            elif sk == 'shear':
                ds_ad = ds.get('active_dims', {})
                out[sk]['active_dims_x'] = ds_ad.get('x', [0, 1, 3])
                out[sk]['active_dims_y'] = ds_ad.get('y', [0, 2, 3])

            # lateral: one GP for the mean (xx + yy) / 2, or separate GPs for xx and yy
            if sk == 'lateral':
                out[sk]['components'] = str(ds.get('components', 'mean'))
                assert out[sk]['components'] in ['mean', 'separate']

    print_dict(out)

    return out


def sanitize_db(d):

    out = {}

    out['dtool_path'] = d.get('dtool_path', None)
    out['init_size'] = int(d.get('init_size', 5))
    out['init_method'] = str(d.get('init_method', 'lhc'))
    out['init_halfwidth'] = list(d.get('init_halfwidth', [1e-2, 0.5, 0.5]))
    out['init_seed'] = int(d.get('init_seed', 123))
    out['parallel'] = d.get('parallel', False)

    if not isinstance(out['parallel'], bool):
        raise TypeError("db: 'parallel' must be true or false")
    if out['parallel'] and out['dtool_path'] is None:
        raise ValueError("db: 'parallel: true' needs a 'dtool_path', where the MD runs are prepared")

    out['normalizer_X'] = d.get('normalizer_X', 'minmax')
    out['normalizer_Y'] = d.get('normalizer_Y', 'standard')

    assert len(out['init_halfwidth']) == 3
    assert out['init_method'] in ['rand', 'lhc', 'sobol']
    assert out['normalizer_X'] in ['max', 'minmax', 'standard', 'none']
    assert out['normalizer_Y'] in ['max', 'minmax', 'standard', 'none']

    print_dict(out)

    return out


def sanitize_md(d):

    print_dict(d)

    return d
