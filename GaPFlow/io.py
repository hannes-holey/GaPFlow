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
import warnings
from datetime import datetime
import yaml
import polars as pl
from .parallel import MPI


def print_header(s, n=60, f0='*', f1=' '):

    if len(s) > n:
        n = len(s) + 4

    w = n + len(s) % 2
    b = (w - len(s)) // 2 - 1
    print(w * f0)
    print(f0 + b * f1 + s + b * f1 + f0)
    print(w * f0)


_print_config = True


def print_dict(d):
    if MPI.COMM_WORLD.Get_rank() != 0 or not _print_config:
        return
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


def create_output_directory(name, use_tstamp=True):

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    outdir = _get_output_path(name, use_tstamp)

    # Only rank 0 creates the directory to avoid race conditions
    if rank == 0:
        os.makedirs(outdir, exist_ok=True)
        if len(os.listdir(outdir)) > 0:
            answer = input(f"Output path '{outdir}' exists and is not empty. "
                           "Overwrite? [y/N] ")
            if answer.strip().lower() not in ('y', 'yes'):
                raise RuntimeError('Output path exists and is not empty.')
            for entry in os.listdir(outdir):
                path = os.path.join(outdir, entry)
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)

    # Synchronize all ranks before proceeding
    comm.Barrier()

    if rank == 0:
        print_header(f"Writing output into: {outdir}", f0=' ', f1=' ')

    return outdir


def write_yaml(output_dict, fname):

    with open(fname, 'w') as FILE:
        yaml.dump(output_dict, FILE)


def history_to_csv(fname, out):
    df = pl.DataFrame(out)
    df.write_csv(fname)


def read_yaml_input(file):

    global _print_config

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    raw_dict = yaml.full_load(file)
    _print_config = bool(raw_dict.get('options', {}).get('print_config', True))

    if rank == 0 and _print_config:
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
                            'md': sanitize_md,
                            'fem_solver': sanitize_fem_solver,
                            'energy_spec': sanitize_energy,
                            'force_balance': sanitize_force_balance
                            }

    sanitized_dict = {}

    if 'fem_solver' in raw_dict and 'implicit_solver' in raw_dict:
        raise IOError("Specify only one of 'fem_solver' and 'implicit_solver'.")

    for key, func in sanitizing_functions.items():
        if rank == 0 and _print_config:
            print(f'- {key}:')
        val = raw_dict.get(key)
        if key == 'fem_solver':
            val = raw_dict.get('fem_solver', raw_dict.get('implicit_solver'))
            # Implicit solver runs with defaults if the section is empty or missing
            if val is None and sanitized_dict['numerics']['solver'] == 'fem':
                val = {}
        if val is None:
            sanitized_dict[key] = None
        elif key == 'gp':
            sanitized_dict[key] = func(val, base_dir=base_dir)
        else:
            sanitized_dict[key] = func(val)

    if rank == 0 and _print_config:
        print_header("PROBLEM SETUP COMPLETED")

    return sanitized_dict


def sanitize_options(d):
    out = {}
    out['output'] = str(d.get('output', 'example'))
    out['write_freq'] = int(d.get('write_freq', 1000))
    out['use_tstamp'] = bool(d.get('use_tstamp', True))

    # Handle backward compatibility: 'silent' maps to save_output=False, print_progress=False
    if 'silent' in d:
        silent = bool(d['silent'])
        out['save_output'] = bool(d.get('save_output', not silent))
        out['print_progress'] = bool(d.get('print_progress', not silent))
    else:
        out['save_output'] = bool(d.get('save_output', True))
        out['print_progress'] = bool(d.get('print_progress', True))

    # Handle backward compatibility: 'output_metrics' -> 'print_metrics'
    if 'output_metrics' in d and 'print_metrics' not in d:
        out['print_metrics'] = bool(d['output_metrics'])
    else:
        out['print_metrics'] = bool(d.get('print_metrics', False))

    out['print_config'] = bool(d.get('print_config', True))

    out['output_plots'] = bool(d.get('output_plots', False))

    # Residual analysis option (only applies to the implicit solver)
    out['residual_analysis'] = bool(d.get('residual_analysis', False))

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

    # x BCs - store original type lists ['P', 'D', 'N'] per variable
    out['bc_xW'] = list(d.get('xW', ['P', 'P', 'P']))
    out['bc_xE'] = list(d.get('xE', ['P', 'P', 'P']))

    assert all(b in ['P', 'N', 'D'] for b in out['bc_xW'])
    assert all(b in ['P', 'N', 'D'] for b in out['bc_xE'])

    # Dirichlet BC values: float | list[float]
    # - scalar: applies uniformly to all variables
    # - list: sets value per variable [rho, rho*u, rho*v]
    # Pressure BCs (xW_P etc.) are an alternative to density BCs (xW_D etc.).
    if any(b == 'D' for b in out['bc_xW']):
        has_D = 'xW_D' in d
        has_P = 'xW_P' in d
        if has_D and has_P:
            raise IOError("Cannot specify both xW_D and xW_P for the same boundary.")
        if not has_D and not has_P:
            raise IOError("Need to specify Dirichlet BC value for xW (xW_D or xW_P).")
        if has_D:
            out['bc_xW_D_val']: float | list[float] = d['xW_D']
        else:
            out['bc_xW_P_val']: float = float(d['xW_P'])

    if any(b == 'D' for b in out['bc_xE']):
        has_D = 'xE_D' in d
        has_P = 'xE_P' in d
        if has_D and has_P:
            raise IOError("Cannot specify both xE_D and xE_P for the same boundary.")
        if not has_D and not has_P:
            raise IOError("Need to specify Dirichlet BC value for xE (xE_D or xE_P).")
        if has_D:
            out['bc_xE_D_val']: float | list[float] = d['xE_D']
        else:
            out['bc_xE_P_val']: float = float(d['xE_P'])

    # Periodic BC must be consistent on opposite boundaries
    assert all((w == 'P') == (e == 'P') for w, e in zip(out['bc_xW'], out['bc_xE']))

    # y BCs - store original type lists ['P', 'D', 'N'] per variable
    out['bc_yS'] = list(d.get('yS', ['P', 'P', 'P']))
    out['bc_yN'] = list(d.get('yN', ['P', 'P', 'P']))

    assert all(b in ['P', 'N', 'D'] for b in out['bc_yS'])
    assert all(b in ['P', 'N', 'D'] for b in out['bc_yN'])

    # Dirichlet BC values: float | list[float] (see comment above)
    if any(b == 'D' for b in out['bc_yS']):
        has_D = 'yS_D' in d
        has_P = 'yS_P' in d
        if has_D and has_P:
            raise IOError("Cannot specify both yS_D and yS_P for the same boundary.")
        if not has_D and not has_P:
            raise IOError("Need to specify Dirichlet BC value for yS (yS_D or yS_P).")
        if has_D:
            out['bc_yS_D_val']: float | list[float] = d['yS_D']
        else:
            out['bc_yS_P_val']: float = float(d['yS_P'])

    if any(b == 'D' for b in out['bc_yN']):
        has_D = 'yN_D' in d
        has_P = 'yN_P' in d
        if has_D and has_P:
            raise IOError("Cannot specify both yN_D and yN_P for the same boundary.")
        if not has_D and not has_P:
            raise IOError("Need to specify Dirichlet BC value for yN (yN_D or yN_P).")
        if has_D:
            out['bc_yN_D_val']: float | list[float] = d['yN_D']
        else:
            out['bc_yN_P_val']: float = float(d['yN_P'])

    # Periodic BC must be consistent on opposite boundaries
    assert all((s == 'P') == (n == 'P') for s, n in zip(out['bc_yS'], out['bc_yN']))

    print_dict(out)

    return out


def sanitize_geometry(d):

    available = ['journal', 'inclined', 'parabolic', 'cdc', 'circular_1d', 'asperity',
                 'parabolic_2d', 'circular_contact', 'from_file']
    out = {}

    # Bottom wall velocities (backward compat: 'U'/'V' → 'U_bot'/'V_bot')
    if 'U_bot' in d and 'U' in d:
        warnings.warn("Both 'U' and 'U_bot' specified in geometry. Using 'U_bot'.")
    if 'V_bot' in d and 'V' in d:
        warnings.warn("Both 'V' and 'V_bot' specified in geometry. Using 'V_bot'.")

    out['U_bot'] = float(d.get('U_bot', d.get('U', 0.)))
    out['V_bot'] = float(d.get('V_bot', d.get('V', 0.)))
    out['U_top'] = float(d.get('U_top', 0.))
    out['V_top'] = float(d.get('V_top', 0.))
    out['type'] = str(d.get('type', 'none'))
    out['flip'] = bool(d.get('flip', False))
    out['x_contact_center'] = None if d.get('x_contact_center') is None else float(d['x_contact_center'])
    out['y_contact_center'] = None if d.get('y_contact_center') is None else float(d['y_contact_center'])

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
    elif out['type'] == 'circular_1d':
        out['Rx'] = float(d.get('Rx'))
        out['hmin'] = float(d.get('hmin'))
    elif out['type'] == 'asperity':
        out['hmin'] = float(d.get('hmin'))
        out['hmax'] = float(d.get('hmax'))
        out['num'] = int(d.get('num', 1))
    elif out['type'] == 'parabolic_2d':
        out['hmin'] = float(d.get('hmin'))
        out['hmax'] = float(d.get('hmax'))
    elif out['type'] == 'circular_contact':
        out['Rx'] = float(d.get('Rx'))
        out['Ry'] = float(d.get('Ry'))
        out['hmin'] = float(d.get('hmin'))
    elif out['type'] == 'from_file':
        out['height_filepath'] = str(d.get('height_filepath'))

    print_dict(out)

    return out


def sanitize_properties(d):

    out = {}

    # Viscsosities
    out['shear'] = float(d.get('shear', -1.))
    if out['shear'] < 0.:
        raise IOError("Specify a a (non-negative) shear viscosity")
    out['bulk'] = float(d.get('bulk', -1.))
    if out['bulk'] < 0.:
        raise IOError("Specify a a (non-negative) bulk viscosity")

    # Body force (for periodic BC simulations)
    out['force_x'] = float(d.get('force_x', 0.0))
    out['force_y'] = float(d.get('force_y', 0.0))
    out['slip_length'] = float(d.get('slip_length', 0.0))

    # EOS
    available_eos = ['DH', 'PL', 'vdW', 'MT', 'cubic', 'BWR', 'Bayada', 'MD']
    out['EOS'] = str(d.get('EOS', 'none'))

    if out['EOS'] not in available_eos:
        raise IOError("Specify a valid equation of state")

    if out['EOS'] == 'DH':
        keys = ['rho_ref', 'P0', 'C1', 'C2']
        defaults = [877.7007, 101325, 3.5e10, 1.23]

    elif out['EOS'] == 'PL':
        keys = ['rho_ref', 'P0', 'alpha']
        defaults = [1.1853, 101325, 0.]

    elif out["EOS"] == "vdW":
        keys = ['M', 'T', 'a', 'b']
        defaults = [39.948, 100., 1.355, 0.03201]

    elif out["EOS"] == "MT":
        keys = ['rho_ref', 'P0', 'K', 'n']
        defaults = [700., 0.101e6, .557e9, 7.33]

    elif out["EOS"] == "cubic":
        keys = ['a', 'b', 'c', 'd']
        defaults = [15.2, -9.6, 3.35, -0.07]

    elif out["EOS"] == "BWR":
        keys = ['T', 'gamma']
        defaults = [2., 3.0]

    elif out["EOS"] == "Bayada":
        keys = ['rho_l', 'rho_v', 'c_l', 'c_v', 'smooth_width']
        defaults = [850., 0.019, 1600., 352., 0.0]
    elif out["EOS"] == "MD":
        keys = []
        defaults = []

    # Legacy key 'rho0': reference density of the EoS (DH, PL, MT) and initial density
    if 'rho0' in d:
        warnings.warn("'properties.rho0' is deprecated. Use 'rho_ref' for the reference density "
                      "of the EoS (DH, PL, MT) and 'rho_init' for the initial density.",
                      FutureWarning)
        d = dict(d)
        if 'rho_ref' in keys:
            d.setdefault('rho_ref', d['rho0'])
        d.setdefault('rho_init', d['rho0'])

    for k, de in zip(keys, defaults):
        out[k] = float(d.get(k, de))

    # Initial density, defaults to the reference density of the EoS
    if 'rho_init' in d:
        out['rho_init'] = float(d['rho_init'])
    elif 'rho_ref' in out:
        out['rho_init'] = out['rho_ref']
    elif out['EOS'] == 'Bayada':
        out['rho_init'] = out['rho_l']
    else:
        raise IOError(f"Specify the initial density 'rho_init' for EOS '{out['EOS']}'")

    # Cavitation threshold (penalty solver); falls back to P0 if not specified
    out['p_cav'] = float(d.get('p_cav', out.get('P0', 0.0)))

    # Viscosity field underrelaxation
    out['viscosity'] = {}
    viscosity_d = d.get('viscosity', {})
    out['viscosity']['alpha_underrelax'] = float(viscosity_d.get('alpha_underrelax', 1.0))
    out['viscosity']['freeze_gradient'] = bool(viscosity_d.get('freeze_gradient', False))
    out['viscosity']['underrelax_gradient_value'] = bool(
        viscosity_d.get('underrelax_gradient_value', False))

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
                v = d['piezo'].get(k, de)
                out['piezo'][k] = float(v) if v is not None else None

        # Optional viscosity cap, applied generically to any piezo model's
        # result (soft-saturating regularization -- see piezoviscosity()).
        eta_max = d['piezo'].get('eta_max', None)
        out['piezo']['eta_max'] = float(eta_max) if eta_max is not None else None

        eta_blend_cut = d['piezo'].get('eta_blend_cut', None)
        out['piezo']['eta_blend_cut'] = float(eta_blend_cut) if eta_blend_cut is not None else None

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
        out['elastic']['reference_point'] = d['elastic'].get('reference_point', 'corner')
        out['elastic']['turn_off_reference'] = bool(d['elastic'].get('turn_off_reference', False))
        thickness = d['elastic'].get('thickness', None)
        out['elastic']['thickness'] = float(thickness) if thickness is not None else None
    else:
        out['elastic'] = {}
        out['elastic']['enabled'] = False

    print_dict(out)

    return out


def sanitize_numerics(d):

    out = {}

    solver = str(d.get('solver', 'explicit'))
    out['solver'] = 'fem' if solver == 'implicit' else solver
    out['tol'] = float(d.get('tol', 1e-6))
    out['max_it'] = int(d.get('max_it', 1000))
    out['dt'] = float(d.get('dt', 3e-10))
    # solver-specific overrides for dt and max_it
    if 'dt_' + out['solver'] in d:
        out['dt'] = float(d['dt_' + out['solver']])
    if 'max_it_' + out['solver'] in d:
        out['max_it'] = int(d['max_it_' + out['solver']])
    out['adaptive'] = bool(d.get('adaptive', False))
    out['CFL'] = float(d.get('CFL', 0.5))
    out['MC_order'] = int(d.get('MC_order', 1))

    print_dict(out)

    return out


def sanitize_kernel(k, base_dir=None):
    """Sanitize the ``kernel`` entry of a GP section.

    ``file``: Python file defining ``init_params`` and ``build_kernel`` (see
    :mod:`GaPFlow.models.kernels`), relative to ``base_dir``; without it, the built-in
    Matern 3/2 kernel. ``options``: passed to both functions. ``warm_start``: also start
    each training from the previous hyperparameters. ``sha256`` and ``source`` are written
    to the output ``config.yml`` (checksum and original path of the copied kernel file).
    """
    from .models.kernels import load_kernel

    if k is None:
        k = {}
    if not isinstance(k, dict):
        raise TypeError(f"'kernel' must be a mapping with 'file' and 'options', got {k!r}")
    allowed = {'file', 'options', 'warm_start', 'sha256', 'source'}
    unknown = set(k) - allowed
    if unknown:
        raise ValueError(f"Unknown 'kernel' entries: {sorted(unknown)} (allowed: {sorted(allowed)})")

    out = {'file': None, 'options': dict(k.get('options') or {}), 'warm_start': bool(k.get('warm_start', False))}
    if k.get('file') is not None:
        path = os.path.expanduser(str(k['file']))
        out['file'] = os.path.abspath(os.path.join(base_dir or os.getcwd(), path))
        if k.get('sha256'):
            out['sha256'] = str(k['sha256'])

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


def sanitize_fem_solver(d):

    d = d or {}
    out = {}
    out['max_iter'] = int(d.get('max_it', d.get('max_iter', 100)))
    out['R_norm_tol'] = float(d.get('tol_abs_resnorm', d.get('R_norm_tol', 1e-6)))
    # newton_relax: support both new name and legacy 'alpha'
    out['newton_relax'] = float(d.get('newton_relax', d.get('alpha', 1.0)))
    out['scaling'] = bool(d.get('scaling', True))
    out['linear_solver'] = str(d.get('linear_solver', 'direct'))
    # Linear algebra backend: 'auto' uses PETSc if installed, otherwise SciPy
    out['linear_backend'] = str(d.get('linear_backend', 'auto')).lower()
    if out['linear_backend'] not in ('auto', 'petsc', 'scipy'):
        raise IOError("linear_backend must be one of 'auto', 'petsc', 'scipy'.")
    out['print_mumps_diagnostics'] = bool(d.get('print_mumps_diagnostics', False))

    physics = d.get('physics', {})
    out['physics'] = {
        # Momentum physics
        'gap_shear': bool(physics.get('gap_shear', True)),
        'plane_shear': bool(physics.get('plane_shear', False)),
        'inertia': bool(physics.get('inertia', False)),
        'body_force': bool(physics.get('body_force', False)),
        'squeeze': bool(physics.get('squeeze', False)),
        'einm': bool(physics.get('einm', False)),
        # Energy physics (sub-flags only relevant if energy=True)
        'energy': bool(physics.get('energy', False)),
        'energy_convection': bool(physics.get('energy_convection', True)),
        'pressure_work': bool(physics.get('pressure_work', True)),
        'thermal_diffusion': bool(physics.get('thermal_diffusion', True)),
        'wall_heat_balance': bool(physics.get('wall_heat_balance', True)),
        'wall_shear_work': bool(physics.get('wall_shear_work', True)),
    }

    stab = d.get('stabilization', {})
    out['stabilization'] = {
        'ad': bool(stab.get('ad', False)),
        'ad_alpha': float(stab.get('ad_alpha', 0.0)),
        'oss': bool(stab.get('oss', False)),
        'oss_alpha': float(stab.get('oss_factor', stab.get('oss_alpha', 1.0))),
        'fc': bool(stab.get('fc', False)),
        'fc_beta': float(stab.get('fc_beta', 0.7)),
        'mass_supg': bool(stab.get('upg', stab.get('mass_supg', False))),
        'mass_supg_factor': float(stab.get('upg_factor', stab.get('mass_supg_factor', 1.0))),
        'mass_supg_type': str(stab.get('mass_supg_type', 'flux')),
    }

    if 'p_init' in d:
        out['p_init'] = float(d['p_init'])

    equations_energy = d.get('equations', {}).get('energy', None)
    if equations_energy is not None and 'energy' not in physics:
        out['physics']['energy'] = bool(equations_energy)

    out['equations'] = {}
    out['equations']['energy'] = out['physics']['energy']
    out['equations']['term_list'] = d.get('equations', {}).get('term_list', None)
    out['equations']['cavitation'] = bool(d.get('equations', {}).get('cavitation', False))
    out['equations']['reynolds'] = bool(d.get('equations', {}).get('reynolds', False))
    out['equations']['generalized_reynolds'] = bool(d.get('equations', {}).get('generalized_reynolds', False))
    if out['equations']['generalized_reynolds']:
        if not (out['equations']['reynolds'] and out['equations']['cavitation']):
            print("generalized_reynolds requires equations.reynolds and equations.cavitation.")

    out['scaling_update_interval'] = int(d.get('scaling_update_interval', 100))
    out['scaling_ruiz_iter'] = int(d.get('scaling_ruiz_iter', 10))

    print_dict(out)

    return out


def sanitize_force_balance(d):

    out = {}

    has_force = 'force' in d
    has_pressure = 'pressure' in d

    if has_force and has_pressure:
        warnings.warn("Both 'force' and 'pressure' specified in force_balance. "
                      "Using 'pressure'.")
        out['pressure'] = float(d['pressure'])
    elif has_pressure:
        out['pressure'] = float(d['pressure'])
    elif has_force:
        out['force'] = float(d['force'])
    else:
        raise IOError("Need to specify either 'force' or 'pressure' in force_balance.")

    idc = d.get('init_dry_contact', None)
    idc_enabled = bool(idc) if not isinstance(idc, dict) else idc.get('enabled', True)
    if idc_enabled:
        out['init_dry_contact'] = {'enabled': True}
        if isinstance(idc, dict):
            out['init_dry_contact']['domain_inlet'] = float(idc.get('domain_inlet', 4.5))
            out['init_dry_contact']['domain_outlet'] = float(idc.get('domain_outlet', 1.5))
            out['init_dry_contact']['domain_sides'] = float(idc.get('domain_sides', 3.0))
            out['init_dry_contact']['use_deformed_height'] = bool(idc.get('use_deformed_height', False))
            if out['init_dry_contact']['use_deformed_height']:
                out['init_dry_contact']['h_min_init'] = float(idc['h_min_init'])
            if 'force' in idc:
                out['init_dry_contact']['force'] = float(idc['force'])
    else:
        out['init_dry_contact'] = {'enabled': False}

    out['pid_hold_tol'] = float(d.get('pid_hold_tol', 0.0))

    rhv = d.get('rigid_height_variation', None)
    if rhv is not None and rhv.get('enabled', False):
        out['rigid_height_variation'] = {
            'enabled': True,
            'method': str(rhv.get('method', 'bisection')),
            'ambient_pressure': float(rhv.get('ambient_pressure', 0.0)),
            'force_tol': float(rhv.get('force_tol', 0.01)),
            'h_min_step_divisor': float(rhv.get('h_min_step_divisor', 50.0)),
        }
    else:
        out['rigid_height_variation'] = {'enabled': False}

    print_dict(out)

    return out


def sanitize_energy(d):

    out = {}

    out['cv'] = float(d.get('cv', 718.))
    out['k'] = float(d.get('k', 0.13))

    out['wall_flux_model'] = str(d.get('wall_flux_model', 'Tz_Robin'))
    out['h_Robin'] = float(d.get('h_Robin', 1e04))
    out['T_wall'] = float(d.get('T_wall', 300.))
    out['alpha_wall'] = float(d.get('alpha_wall', 1e5))
    out['T0'] = _parse_T0(d.get('T0', ('uniform', 300.)))

    out['bc_xW'] = str(d.get('bc_xW', 'P')).upper()
    out['bc_xE'] = str(d.get('bc_xE', 'P')).upper()
    out['bc_yS'] = str(d.get('bc_yS', 'P')).upper()
    out['bc_yN'] = str(d.get('bc_yN', 'P')).upper()
    out['T_bc_xW'] = float(d.get('T_bc_xW', out['T_wall']))
    out['T_bc_xE'] = float(d.get('T_bc_xE', out['T_wall']))
    out['T_bc_yS'] = float(d.get('T_bc_yS', out['T_wall']))
    out['T_bc_yN'] = float(d.get('T_bc_yN', out['T_wall']))

    print_dict(out)

    return out


def _parse_T0(T0_raw):
    """Parse T0 specification into tuple."""
    if isinstance(T0_raw, (int, float)):
        return ('uniform', float(T0_raw))
    return tuple(T0_raw)
