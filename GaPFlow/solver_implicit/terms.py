#
# Copyright 2026 Christoph Huber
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

"""Term definition syntax and the dispatcher for the active terms.

- `term()` returns a `TermDef`: the readable unit defined in `physics/term_lib/`. All its functions
  take field names as arguments and return the plain weak-form integrand, contribution =
  sum_q w_q * fun * test_i, test_i = N_i or dN_i/dx, dN_i/dy (`test_deriv`). The sign from
  integration by parts is part of `fun` and `der`.
- `Term` is the internal object used by the assembly, one or more per `TermDef`.
- `get_active_terms()` assembles the active terms from the `fem_solver` config flags.
"""
import copy
import inspect
import re
from dataclasses import dataclass
from typing import Callable, List

import numpy as np
import numpy.typing as npt

NDArray = npt.NDArray[np.floating]

# Keys of `der` that are derivatives with respect to the gap height (EINM)
H_KEYS = ('h', 'd_dx_h', 'd_dy_h')

# Term arguments provided as scalars by `ImplicitSolver._build_terms`, not as quad fields
SCALAR_KEYS = ('dt', 'ad_alpha', 'fc_beta', 'p_cav', 'fb_p_ref', 'dx', 'dy')


class Term():
    def __init__(self,
                 name: str,
                 description: str,
                 res: str,
                 dep_vars: list[str],
                 dep_vals: list[str],
                 fun: Callable,
                 der_funs: list[Callable],
                 trial_deriv: 'str | list[str | None] | None' = None,
                 test_deriv: 'str | None' = None,
                 der_h: 'dict[str, Callable] | None' = None):
        self.name = name
        self.description = description
        self.res = res
        self.dep_vars = dep_vars
        self.dep_vals = dep_vals
        self.fun_ = fun
        self.der_funs_ = der_funs
        self.trial_deriv = trial_deriv
        self.test_deriv = test_deriv
        self.der_h_ = der_h or {}
        self.built = False

    def build(self, ctx: dict) -> None:
        self.fun = self.fun_(ctx)
        self.der_funs = [der_fun_(ctx) for der_fun_ in self.der_funs_]
        self.der_h = {key: der_h_(ctx) for key, der_h_ in self.der_h_.items()}
        self.built = True

    def evaluate(self, *args) -> NDArray:
        if not self.built:
            raise Exception("Term not built")
        return self.fun(*args)

    def evaluate_deriv(self, dep_var: str, *args) -> NDArray:
        if not self.built:
            raise Exception("Term not built")
        i = self.dep_vars.index(dep_var)
        return self.der_funs[i](*args)

    def depvar_deriv_for(self, var: str) -> str:
        """Direction of spatial derivative acting on dep_var 'var': 'none', 'x', or 'y'."""
        i = self.dep_vars.index(var)
        d = self.trial_deriv[i] if isinstance(self.trial_deriv, list) else self.trial_deriv
        return d if d is not None else 'none'

    @property
    def depvar_deriv(self):
        """Direction of spatial derivative acting on dep_var: 'none', 'x', or 'y'.
        All dep_vars must share the same derivative direction (use depvar_deriv_for otherwise)."""
        td = self.trial_deriv
        if isinstance(td, list):
            directions = [d for d in td if d is not None]
            return directions[0] if directions else 'none'
        return td if td is not None else 'none'

    @property
    def deriv_key(self):
        """Return (depvar_deriv, test_deriv) tuple for template lookup.
        Only valid when all dep_vars share the same derivative direction."""
        return (self.depvar_deriv, self.test_deriv)


def _args(fn: Callable) -> List[str]:
    return list(inspect.signature(fn).parameters)


def _bind(fn: Callable, ctx: dict) -> Callable:
    """Turn fn(field names) into the callable fn(*dep_var_arrays) used by the assembly."""
    getters = [ctx[name] for name in _args(fn)]

    def bound(*dep_var_arrays):
        return np.broadcast_to(fn(*(g() for g in getters)), dep_var_arrays[0].shape)
    return bound


def _zero() -> float:
    return 0.0


_PART = re.compile(r'^(\d+)/(\d+):\s*(.+)$')


def _parse_part(name: str, part: 'str | None') -> 'tuple | None':
    if part is None:
        return None
    m = _PART.match(part)
    if not m:
        raise ValueError(f"{name}: part must read 'k/n: text', got {part!r}")
    k, n = int(m[1]), int(m[2])
    if not 1 <= k <= n:
        raise ValueError(f'{name}: part {k}/{n} out of range')
    return k, n, m[3]


@dataclass(frozen=True)
class TermDef:
    """One `term()` definition and the internal `Term` objects seen by the assembly.

    terms: usually one; more if a variable appears in `der` with several trial forms (`name[1]`, ...)
    """
    name: str
    res: str
    pde: str
    label: str
    part: 'tuple | None'  # (k, n, text)
    note: str
    test_deriv: 'str | None'
    der_keys: tuple
    terms: tuple

    @property
    def dep_vals(self) -> List[str]:
        return sorted({key for t in self.terms for key in t.dep_vals})


def term(name: str, res: str, pde: str, label: str, fun: Callable, der: 'dict[str, Callable]',
         test_deriv: 'str | None' = None, part: 'str | None' = None, note: str = '') -> TermDef:
    """Define a term.

    Parameters
    ----------
    name : str
        '<family>.<residual>.<term>', same as the module path in `physics/term_lib/`.
    res : str
        Residual the term belongs to.
    pde : str
        Strong form of the term, sign as in R = 0, field names as in the code.
    label : str
        Short physical name ('Storage', 'Poiseuille', ...).
    fun : Callable
        Weak-form integrand incl. the sign from integration by parts.
    der : dict
        Total derivatives of `fun` with respect to 'X' (trial function N_j), 'd_dx_X' / 'd_dy_X'
        (trial function dN_j/dx, dN_j/dy) and 'h', 'd_dx_h', 'd_dy_h' (EINM).
    test_deriv : {None, 'x', 'y'}
        Test function N_i, dN_i/dx or dN_i/dy.
    part : str, optional
        'k/n: text', required if n terms share the same `pde` string.
    note : str, optional
        Anything else (frozen coefficient, inexact Jacobian, ...).
    """
    parsed = _parse_part(name, part)
    description = f"{label}{f' [{part}]' if part else ''}: {pde}{f' ({note})' if note else ''}"

    h_ders = {key: fn for key, fn in der.items() if key in H_KEYS}
    jac = {}
    for key, fn in der.items():
        if key in H_KEYS:
            continue
        var, trial = (key[5:], key[3]) if key.startswith(('d_dx_', 'd_dy_')) else (key, None)
        jac.setdefault(var, []).append((trial, fn))

    # A Term holds one trial form per variable: further ones go into extra Terms with fun = 0
    terms = []
    for g in range(max(len(entries) for entries in jac.values())):
        group = {var: entries[g] for var, entries in jac.items() if g < len(entries)}
        fun_g = fun if g == 0 else _zero
        h_ders_g = h_ders if g == 0 else {}
        fns = [fun_g, *(fn for _, fn in group.values()), *h_ders_g.values()]
        terms.append(Term(
            name=name if g == 0 else f'{name}[{g}]',
            description=description,
            res=res,
            dep_vars=list(group),
            dep_vals=sorted({key for fn in fns for key in _args(fn)}),
            fun=lambda ctx, fn=fun_g: _bind(fn, ctx),
            der_funs=[lambda ctx, fn=fn: _bind(fn, ctx) for _, fn in group.values()],
            trial_deriv=[trial for trial, _ in group.values()],
            test_deriv=test_deriv,
            der_h={key: (lambda ctx, fn=fn: _bind(fn, ctx)) for key, fn in h_ders_g.items()}))

    return TermDef(name=name, res=res, pde=pde, label=label, part=parsed, note=note,
                   test_deriv=test_deriv, der_keys=tuple(der), terms=tuple(terms))


def _groups(defs: List[TermDef]) -> dict:
    """{res: {pde: [TermDef, ...]}} in definition order."""
    out = {}
    for d in defs:
        out.setdefault(d.res, {}).setdefault(d.pde, []).append(d)
    return out


def check_parts(defs: List[TermDef]) -> None:
    """Every pde term must be complete (all parts k/n once) and consistently labelled."""
    errors = []
    for res, pdes in _groups(defs).items():
        for pde, group in pdes.items():
            names = [d.name for d in group]
            if len({d.label for d in group}) > 1:
                errors.append(f'{res}: {pde}: different labels in {names}')
            parts = [d.part for d in group]
            if parts == [None]:
                continue
            if None in parts:
                errors.append(f'{res}: {pde}: {names} share the pde term, but not all give a part')
                continue
            totals = {n for _, n, _ in parts}
            if len(totals) > 1:
                errors.append(f'{res}: {pde}: inconsistent totals {sorted(totals)} in {names}')
                continue
            n = totals.pop()
            ks = [k for k, _, _ in parts]
            if sorted(ks) != list(range(1, n + 1)):
                present = ', '.join(f'{name} {k}/{n}' for name, k in zip(names, ks))
                errors.append(f'{res}: {pde}: every part 1..{n} is needed once (present: {present})')
    if errors:
        raise ValueError('inconsistent term set:\n  ' + '\n  '.join(errors))


def describe_terms(defs: List[TermDef]) -> str:
    """Overview of the equation system: residual -> pde term (1, 2, ...) -> parts (1.1, 1.2, ...)."""
    test = {None: 'N', 'x': 'dN/dx', 'y': 'dN/dy'}
    width = max(len(d.name) for d in defs)
    lines = []
    for res, pdes in _groups(defs).items():
        lines.append(f'R_{res} = 0:  ' + ' + '.join(pdes).replace('+ -', '- '))
        for i, (pde, group) in enumerate(pdes.items(), 1):
            lines.append(f'  {i:<5} {group[0].label:<20} {pde}')
            for d in sorted(group, key=lambda d: d.part or (0,)):
                num = f'{i}.{d.part[0]}' if d.part else f'{i}'
                part = f'{d.part[0]}/{d.part[1]}: {d.part[2]}' if d.part else ''
                deps = [key + ('(EINM)' if key in H_KEYS else '') for key in d.der_keys]
                needs = sorted(set(d.dep_vals) - (set(d.der_keys) - set(H_KEYS)))
                lines.append(f'    {num:<5} {d.name:<{width}}  {part:<24}  test {test[d.test_deriv]:<6}'
                             f' d/d: {", ".join(deps)}')
                lines.append(f'    {"":<5} {"":<{width}}  needs: {", ".join(needs) or "-"}')
                if d.note:
                    lines.append(f'    {"":<5} {"":<{width}}  note: {d.note}')
    return '\n'.join(lines)


def collect_required_fields(terms: List[Term]):
    """Collect all quad field keys required by a list of active terms."""
    plain = set()
    der = set()
    for t in terms:
        for key in t.dep_vals:
            if key.startswith('d_d'):
                der.add(key)
                plain.add(key[5:])
            elif key not in SCALAR_KEYS:
                plain.add(key)
    return plain, der


def get_active_terms(fem_solver: dict) -> List[Term]:
    """Return the active terms based on the fem_solver config (copies, owned by the solver).

    Base terms:
    - mass storage, flux, flux height source
    - momentum storage, pressure gradients

    Physics flags (in fem_solver['physics']):
    - gap_shear:          Gap-averaged wall shear (wall_stress)
    - plane_shear:        In-plane viscous diffusion (viscous_*)
    - inertia:            Momentum convection (convection_*)
    - body_force:         Body force
    - squeeze:            Height rate-of-change source in mass and momentum

    Reynolds mode (fem_solver['equations']['reynolds']):
    - No-squeeze scalar Reynolds equation, DOF `p` only, residual `mass` only.
      Mutually exclusive with all other physics flags -- see sanitize_fem_solver in io.py.
    - With cavitation also enabled: DOF `p`, `theta` and the Fischer-Burmeister
      complementarity condition. If stabilization.mass_supg is also set, adds the UPG terms.
    """
    from .physics.term_lib import gen_reynolds, hans, reynolds, shared

    physics = fem_solver['physics']
    stab = fem_solver['stabilization']
    cavitation = fem_solver['equations']['cavitation']

    if fem_solver['equations']['reynolds']:
        if fem_solver['equations']['generalized_reynolds']:
            m = gen_reynolds.mass
            defs = [m.storage, m.poiseuille_x, m.poiseuille_y, m.couette_x, m.couette_y,
                    shared.compl.fischer_burmeister]
            if stab['mass_supg']:
                defs += [m.upg_storage, m.upg_couette_x_theta, m.upg_couette_x_rho, m.upg_couette_x_h,
                         m.upg_poiseuille_x]
        elif not cavitation:
            m = reynolds.mass
            defs = [m.storage, m.poiseuille_x, m.poiseuille_y, m.couette_x, m.couette_y]
        else:
            m = reynolds.mass
            defs = [m.cav_storage, m.poiseuille_x, m.poiseuille_y,
                    m.cav_couette_x_theta, m.cav_couette_x_rho, m.cav_couette_x_h, m.cav_couette_y,
                    shared.compl.fischer_burmeister]
            if stab['mass_supg']:
                defs += [m.upg_storage, m.upg_couette_x_theta, m.upg_couette_x_rho, m.upg_couette_x_h,
                         m.upg_poiseuille_x_rho, m.upg_poiseuille_x_h, m.upg_poiseuille_x_eta]
    else:
        m, mx, my, oss = hans.mass, hans.mom_x, hans.mom_y, hans.oss_proj
        if cavitation:
            defs = [m.cav_storage, m.cav_flux_x, m.cav_flux_y, m.cav_flux_x_h, m.cav_flux_y_h,
                    shared.compl.fischer_burmeister]
        else:
            defs = [m.storage, m.flux_x, m.flux_y, m.flux_x_h, m.flux_y_h]
        defs += [mx.pressure, mx.storage, my.pressure, my.storage]

        if cavitation and stab['ad']:
            defs += [m.ad_theta_x, m.ad_theta_y]

        if cavitation and stab['oss']:
            defs += [oss.advection_x, oss.advection_y, oss.projection,
                     m.oss_x_theta_x, m.oss_x_theta_y, m.oss_y_theta_x, m.oss_y_theta_y,
                     m.oss_x_xi, m.oss_y_xi]

        if cavitation and stab['fc']:
            defs += [m.fc_theta_x, m.fc_theta_y]

        if cavitation and stab['mass_supg']:
            defs += [m.upg_x_flux_x, m.upg_x_flux_y, m.upg_x_flux_x_h, m.upg_x_flux_y_h,
                     m.upg_y_flux_x, m.upg_y_flux_y, m.upg_y_flux_x_h, m.upg_y_flux_y_h,
                     m.upg_x_storage, m.upg_y_storage]
            if physics['squeeze']:
                defs += [m.upg_x_squeeze, m.upg_y_squeeze]

        if physics['gap_shear']:
            defs += [mx.cav_wall_stress, my.cav_wall_stress] if cavitation else [mx.wall_stress, my.wall_stress]

        if physics['plane_shear']:
            defs += [mx.viscous_x, mx.viscous_y, my.viscous_x, my.viscous_y]

        if physics['inertia']:
            defs += [mx.convection_x, mx.convection_y, mx.convection_x_h, mx.convection_y_h,
                     my.convection_x, my.convection_y, my.convection_x_h, my.convection_y_h]

        if physics['body_force']:
            defs += [mx.body_force, my.body_force]

        if physics['squeeze']:
            defs += [m.cav_squeeze if cavitation else m.squeeze, mx.squeeze, my.squeeze]

    check_parts(defs)
    return [copy.copy(t) for d in defs for t in d.terms]
