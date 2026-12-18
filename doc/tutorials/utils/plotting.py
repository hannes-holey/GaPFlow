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
"""Plotting utilities for FEM tutorials."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D


PAPER_RC = {
    'font.family': 'serif',
    'font.size': 11,
    'mathtext.fontset': 'cm',
    'axes.linewidth': 1.0,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'axes.grid': False,
    'legend.frameon': False,
    'figure.facecolor': 'white',
    'savefig.facecolor': 'white',
}


def plot_solver_comparison_rho_jx(results):
    """Plot density and momentum profiles comparing different solvers.

    Creates a side-by-side comparison of density (rho) and x-momentum (jx)
    profiles from multiple solver results.

    Parameters
    ----------
    results : dict
        Dictionary with solver names as keys and result dicts as values.
        Each result dict must contain 'rho' and 'jx' arrays.
        Expected keys: 'explicit', 'implicit'
    """
    colors = {'explicit': '#0072B2', 'implicit': '#D55E00'}
    linestyles = {'explicit': '-', 'implicit': '--'}
    labels = {'explicit': 'Explicit', 'implicit': 'Implicit'}

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2), constrained_layout=False)

        for name, res in results.items():
            kw = dict(color=colors[name], ls=linestyles[name], lw=1.5, label=labels[name])
            axes[0].plot(res['X'], res['rho'], **kw)
            axes[1].plot(res['X'], res['jx'], **kw)

        axes[0].set_ylabel(r'$\rho$ [kg/m$^3$]')
        axes[1].set_ylabel(r'$j_x$ [kg/(m$^2$s)]')
        for ax in axes:
            ax.set_xlabel('$X$')
            ax.set_xlim(0, 1)
            for spine in ax.spines.values():
                spine.set_visible(True)
            ax.tick_params(direction='in', top=True, right=True)

        handles, names = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        fig.legend(handles, names, loc='upper center', bbox_to_anchor=(0.5, 1.0),
                   ncol=len(handles), frameon=False)
        plt.show()


def plot_overview_1d(problem, ref_csv=None, ref_label=None, ref_rho_csv=None,
                     ref_x_scale=1.0, ref_p_scale=1.0,
                     p_unit='bar', p_divisor=1e5):
    """Plot pressure and effective density for a 1D (y-periodic) cavitation result.

    Parameters
    ----------
    problem : Problem
        GaPFlow Problem instance after simulation.
    ref_csv : str or Path, optional
        Path to a CSV with columns 'x' and 'y' for reference pressure data.
    ref_label : str, optional
        Legend label for the reference data.
    ref_rho_csv : str or Path, optional
        Path to a CSV with columns 'x' and 'y' for reference effective density,
        given relative to the effective density at the inlet.
    ref_x_scale : float
        Multiplier applied to the reference x-column to convert to metres.
    ref_p_scale : float
        Multiplier applied to the reference y-column to convert to Pa.
    p_unit : str
        Pressure unit string used on the y-axis label (default 'bar').
    p_divisor : float
        Divisor applied to model pressure before plotting (default 1e5).
    """
    Lx = problem.grid['Lx']
    fields = problem.fem_solver.fields
    X = fields.get_field('x_norm')[:, 0]
    p_x = fields.get_field('p').mean(axis=1)
    rho_eff_x = (fields.get_field('rho') * (1 - fields.get_field('theta'))).mean(axis=1)

    ref_style = dict(facecolors='none', edgecolors='0.15', marker='o', s=22, linewidths=0.8, zorder=5)

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), constrained_layout=False)

        axes[0].plot(X, p_x / p_divisor, color='#0072B2', lw=1.5, label='FEM')
        if ref_csv is not None:
            ref = pd.read_csv(ref_csv, skipinitialspace=True)
            axes[0].scatter(ref['x'].values * ref_x_scale / Lx,
                            ref['y'].values * ref_p_scale / p_divisor,
                            label=ref_label, **ref_style)
        axes[0].set_ylabel(f'$p$ [{p_unit}]')

        axes[1].plot(X, rho_eff_x, color='#0072B2', lw=1.5)
        if ref_rho_csv is not None:
            ref = pd.read_csv(ref_rho_csv, skipinitialspace=True)
            axes[1].scatter(ref['x'].values * ref_x_scale / Lx,
                            ref['y'].values * rho_eff_x[0], **ref_style)
        axes[1].set_ylabel(r'$\rho_\mathrm{eff}$ [kg/m$^3$]')

        for ax in axes:
            ax.set_xlabel('$X$')
            ax.set_xlim(0, 1)
        _style_axes(axes)

        handles, names = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        fig.legend(handles, names, loc='upper center', bbox_to_anchor=(0.5, 1.0),
                   ncol=len(handles), frameon=False)
        plt.show()


def plot_almqvist_validation(results, ref_dir=Path('../../tests/ref_data')):
    """Plot pressure profiles of the inclined slider against Almqvist reference data.

    Parameters
    ----------
    results : dict
        Keys (U, kind) with U in m/s and kind in {'comp', 'incomp'}; values (X, p)
        with normalized position X and pressure p in Pa.
    ref_dir : Path
        Directory holding the digitized Almqvist_<U>_<kind>.csv files
        (x in % of Lx, p in kPa).
    """
    colors = {5.: '#0072B2', 50.: '#D55E00', 125.: '#009E73'}
    linestyles = {5.: '-', 50.: '--', 125.: '-.'}
    markers = {5.: 'o', 50.: 's', 125.: '^'}
    panels = {'comp': 'compressible', 'incomp': 'incompressible-like'}

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), constrained_layout=False)

        for ax, (kind, name) in zip(axes, panels.items()):
            for U in colors:
                X, p = results[(U, kind)]
                ax.plot(X, p / 1e5, color=colors[U], ls=linestyles[U], lw=1.0)

                ref = pd.read_csv(Path(ref_dir) / f'Almqvist_{U:g}_{kind}.csv', skipinitialspace=True)
                ref = ref.sort_values('x')
                ax.scatter(ref['x'] / 100, ref['y'] * 1e3 / 1e5, facecolors='none',
                           edgecolors=colors[U], marker=markers[U], s=22, linewidths=0.8, zorder=5)

            ax.text(0.05, 0.95, name, transform=ax.transAxes, ha='left', va='top')
            ax.set_xlabel('$X$')
            ax.set_ylabel('$p$ [bar]')
            ax.set_xlim(0, 1)
        _style_axes(axes)

        handles = [Line2D([0], [0], color=colors[U], ls=linestyles[U], marker=markers[U], lw=1.0,
                          markersize=5, markerfacecolor='none', markeredgewidth=0.8,
                          label=f'$U={U:g}$ m/s') for U in colors]
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.0),
                   ncol=len(handles), frameon=False)
        plt.show()


def plot_reynolds_comparison_1d(results, ref_csv=None, ref_label=None,
                                ref_x_scale=1.0, ref_p_scale=1.0,
                                p_unit='bar', p_divisor=1e5):
    """Plot pressure and effective density of the Navier-Stokes and Reynolds
    solutions for a 1D (y-periodic) case.

    Parameters
    ----------
    results : dict
        Output of run_reynolds_comparison, keys 'ns' and 'reynolds'.
    ref_csv : str or Path, optional
        Path to a CSV with columns 'x' and 'y' for reference pressure data.
    ref_label : str, optional
        Legend label for the reference data.
    ref_x_scale : float
        Multiplier applied to the reference x-column to obtain the normalized position X.
    ref_p_scale : float
        Multiplier applied to the reference y-column to convert to Pa.
    p_unit, p_divisor : str, float
        Pressure unit used on the y-axis label and divisor applied to the pressure.
    """
    styles = {'ns': dict(color='#0072B2', ls='-', label='Navier-Stokes'),
              'reynolds': dict(color='#D55E00', ls='--', label='Reynolds')}

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), constrained_layout=False)

        for name, res in results.items():
            X = res['x'][:, 0] / res['Lx']
            axes[0].plot(X, res['p'].mean(axis=1) / p_divisor, lw=1.5, **styles[name])
            axes[1].plot(X, res['rho_eff'].mean(axis=1), lw=1.5, **styles[name])

        if ref_csv is not None:
            ref = pd.read_csv(ref_csv, skipinitialspace=True)
            axes[0].scatter(ref['x'].values * ref_x_scale, ref['y'].values * ref_p_scale / p_divisor,
                            facecolors='none', edgecolors='0.15', marker='o', s=22, linewidths=0.8,
                            zorder=5, label=ref_label)

        axes[0].set_ylabel(f'$p$ [{p_unit}]')
        axes[1].set_ylabel(r'$\rho_\mathrm{eff}$ [kg/m$^3$]')
        for ax in axes:
            ax.set_xlabel('$X$')
            ax.set_xlim(0, 1)
        _style_axes(axes)

        handles, names = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        fig.legend(handles, names, loc='upper center', bbox_to_anchor=(0.5, 1.0),
                   ncol=len(handles), frameon=False)
        plt.show()


def plot_reynolds_comparison_2d(results, p_unit='bar', p_divisor=1e5):
    """Plot the pressure fields of the Navier-Stokes and Reynolds solutions
    and their mid-sections (y = Ly/2) for a genuinely 2D case.

    Parameters
    ----------
    results : dict
        Output of run_reynolds_comparison, keys 'ns' and 'reynolds'.
    p_unit, p_divisor : str, float
        Pressure unit used on the labels and divisor applied to the pressure.
    """
    styles = {'ns': dict(color='#0072B2', ls='-', label='Navier-Stokes'),
              'reynolds': dict(color='#D55E00', ls='--', label='Reynolds')}
    p_fields = {name: res['p'] / p_divisor for name, res in results.items()}
    Nx, Ny = p_fields['ns'].shape
    Lx = results['ns']['Lx']
    x = results['ns']['x'][:, 0] / Lx
    y = results['ns']['y'][0, :] * 1e3
    vmin = min(f.min() for f in p_fields.values())
    vmax = max(f.max() for f in p_fields.values())

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 3, figsize=(9.75, 3.2), constrained_layout=True)

        for ax, name in zip(axes[:2], ['ns', 'reynolds']):
            im = ax.pcolormesh(x * Lx * 1e3, y, p_fields[name].T, cmap='viridis',
                               vmin=vmin, vmax=vmax, shading='auto')
            ax.text(0.05, 0.95, styles[name]['label'], transform=ax.transAxes, ha='left', va='top',
                    bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=2))
            ax.set_xlabel('$x$ [mm]')
            ax.set_ylabel('$y$ [mm]')
        fig.colorbar(im, ax=axes[:2], label=f'$p$ [{p_unit}]')

        for name, f in p_fields.items():
            axes[2].plot(x, f[:, Ny // 2], lw=1.5, **styles[name])
        axes[2].set_xlabel('$X$')
        axes[2].set_ylabel(f'$p$ [{p_unit}]')
        axes[2].set_xlim(0, 1)
        _style_axes(axes)

        handles, names = axes[2].get_legend_handles_labels()
        fig.legend(handles, names, loc='outside upper center', ncol=len(handles), frameon=False)
        plt.show()


def _style_axes(axes):
    for ax in np.ravel(axes):
        for spine in ax.spines.values():
            spine.set_visible(True)
        ax.tick_params(direction='in', top=True, right=True)


def _plot_channel_validation(problem, y, u_analytical):
    """Shared 2-panel figure for the in-plane shear cases (Poiseuille, Couette):
    velocity profile and 2D velocity field."""
    fields = problem.fem_solver.fields
    rho = fields.get_field('rho')
    jx = fields.get_field('jx', grid='Q1')
    vx = (jx / rho).mean(axis=0)

    l2_error = np.sqrt(((vx - u_analytical) ** 2).mean()) / u_analytical.max()
    print(f"L2 relative error between simulation and analytic: {l2_error:.2e}")

    X, Y = fields.get_field('x_physical'), fields.get_field('y_physical')
    me = max(1, len(vx) // 40)

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), constrained_layout=False)

        axes[0].plot(u_analytical, y, color='black', lw=1.5, label='Analytical')
        axes[0].plot(vx, y, color='#0072B2', ls='none', marker='o', ms=4, mew=0.8,
                     mfc='none', markevery=me, label='Simulated')
        axes[0].set(xlabel='$v_x(y)$ [m/s]', ylabel='$y$ [m]')

        im = axes[1].pcolormesh(X, Y, jx / rho, cmap='viridis', shading='auto')
        axes[1].set(xlabel='$x$ [m]', ylabel='$y$ [m]')
        fig.colorbar(im, ax=axes[1], label='$v_x(x,y)$ [m/s]')

        _style_axes(axes)
        handles, names = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        fig.legend(handles, names, loc='upper center', bbox_to_anchor=(0.5, 1.0),
                   ncol=len(handles), frameon=False)
        plt.show()


def plot_poiseuille_validation(problem):
    """Compare Poiseuille simulation against the analytical parabolic profile.

    Analytical solution: u(y) = (rho * f_x) / (2*mu) * y * (Ly - y),
    with no-slip walls at the boundary nodes y = 0 and y = Ly.

    Prints the L2 relative error and shows a 2-panel figure:
    velocity profile and 2D velocity field.
    """
    Ly = problem.grid['Ly']
    mu = problem.prop['shear']
    f_x = problem.prop['force_x']
    rho_m = float(problem.fem_solver.fields.get_field('rho').mean())

    y = problem.fem_solver.fields.get_field('y_physical')[0, :]
    u_analytical = (rho_m * f_x) / (2 * mu) * y * (Ly - y)
    _plot_channel_validation(problem, y, u_analytical)


def plot_couette_validation(problem):
    """Compare Couette simulation against the analytical linear profile.

    Analytical solution: u(y) = U_wall * y / Ly, where U_wall is inferred
    from the north Dirichlet BC value divided by mean density.

    Prints the L2 relative error and shows a 2-panel figure:
    velocity profile and 2D velocity field.
    """
    Ly = problem.grid['Ly']
    rho_m = float(problem.fem_solver.fields.get_field('rho').mean())
    U_wall = problem.grid['bc_yN_D_val'][1] / rho_m

    y = problem.fem_solver.fields.get_field('y_physical')[0, :]
    u_analytical = U_wall * y / Ly
    _plot_channel_validation(problem, y, u_analytical)


def plot_bernoulli_validation(problem,
                              x_ramp_start=0.03, x_ramp_end=0.07,
                              h_inlet=1.0e-3, h_throat=0.5e-3):
    """Compare Bernoulli venturi simulation against mass-conservation velocity
    and Bernoulli pressure predictions.

    Parameters
    ----------
    problem : Problem
        GaPFlow Problem instance after simulation.
    x_ramp_start, x_ramp_end : float
        x-coordinates [m] of the start and end of the venturi contraction.
    h_inlet, h_throat : float
        Gap heights [m] at inlet and throat.

    Prints velocity ratio and pressure drop errors, shows a 2×2 figure:
    gap height, velocity, pressure, and momentum flux.
    """
    fields = problem.fem_solver.fields
    rho_b = fields.get_field('rho')
    jx_b = fields.get_field('jx', grid='Q1')
    h_b = fields.get_field('h')
    j_center = rho_b.shape[1] // 2

    x_b = fields.get_field('x_physical')[:, j_center]
    vx_b = jx_b[:, j_center] / rho_b[:, j_center]
    p_b = fields.get_field('p')[:, j_center]
    rho_ref = problem.prop['rho_ref']

    v_inlet = float(vx_b[x_b < x_ramp_start].mean())

    # Theory: mass conservation + Bernoulli
    v_theory = v_inlet * h_inlet / h_b[:, j_center]
    p_ref = float(p_b[-1])
    v_ref = v_inlet * h_inlet / float(h_b[-1, j_center])
    p_theory = p_ref + 0.5 * rho_ref * (v_ref ** 2 - v_theory ** 2)

    # Error metrics over flat inlet and throat regions
    x_throat = (x_ramp_start + x_ramp_end) / 2
    inlet_mask = x_b < x_ramp_start
    throat_mask = np.abs(x_b - x_throat) < (x_ramp_end - x_ramp_start) * 0.1

    v_in_sim = float(vx_b[inlet_mask].mean())
    v_throat_sim = float(vx_b[throat_mask].mean())
    p_in_sim = float(p_b[inlet_mask].mean())
    p_throat_sim = float(p_b[throat_mask].mean())

    v_throat_theory = v_inlet * h_inlet / h_throat
    dp_theory = 0.5 * rho_ref * (v_throat_theory ** 2 - v_inlet ** 2)
    dp_sim = p_in_sim - p_throat_sim

    print(f"Velocity at throat: {v_throat_sim:.2f} m/s (theory: {v_throat_theory:.2f} m/s)")
    print(f"Velocity ratio: {v_throat_sim / v_in_sim:.3f} (theory: {v_throat_theory / v_inlet:.3f})")
    print(f"Pressure drop: {dp_sim:.1f} Pa (theory: {dp_theory:.1f} Pa)")
    print(f"Pressure drop error: {abs(dp_sim - dp_theory) / dp_theory * 100:.2f}%")

    x_mm = x_b * 1000
    x_rs, x_re = x_ramp_start * 1000, x_ramp_end * 1000

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(2, 2, figsize=(6.5, 5.0), constrained_layout=False)

        axes[0, 0].plot(x_mm, h_b[:, j_center] * 1000, color='0.2', lw=1.5)
        axes[0, 0].set(xlabel='$x$ [mm]', ylabel='$h$ [mm]')

        axes[0, 1].plot(x_mm, vx_b, color='#D55E00', lw=1.5, label='Simulation')
        axes[0, 1].plot(x_mm, v_theory, color='#0072B2', ls='--', lw=1.5, label='Theory')
        axes[0, 1].set(xlabel='$x$ [mm]', ylabel='$v$ [m/s]')

        axes[1, 0].plot(x_mm, p_b / 1000, color='#D55E00', lw=1.5)
        axes[1, 0].plot(x_mm, p_theory / 1000, color='#0072B2', ls='--', lw=1.5)
        axes[1, 0].set(xlabel='$x$ [mm]', ylabel='$p$ [kPa]')

        axes[1, 1].plot(x_mm, jx_b[:, j_center], color='#D55E00', lw=1.5)
        axes[1, 1].set(xlabel='$x$ [mm]', ylabel='$j_x$ [kg/(m$^2$s)]')

        for ax in axes.ravel():
            ax.axvline(x_rs, color='0.6', ls=':', lw=0.8)
            ax.axvline(x_re, color='0.6', ls=':', lw=0.8)

        _style_axes(axes)
        handles, names = axes[0, 1].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.legend(handles, names, loc='upper center', bbox_to_anchor=(0.5, 1.0),
                   ncol=len(handles), frameon=False)
        plt.show()


def plot_einm_convergence(hist_einm, hist_picard, n_iter=10):
    """Plot the inner Newton history of mean pressure and mean gap height, EINM vs Picard.

    Parameters
    ----------
    hist_einm : dict
        {'p': array, 'h': array} per Newton iteration, pressure in Pa and gap height in m.
    hist_picard : dict
        alpha_underrelax -> {'p': array, 'h': array}.
    n_iter : int
        Number of Newton iterations shown.
    """
    picard_colors = ['#D55E00', '#009E73', '#CC79A7']
    picard_ls = ['--', ':', '-.']
    style = dict(marker='o', markersize=3.5, markerfacecolor='none', markeredgewidth=0.8, lw=1.2)

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), constrained_layout=False)

        for key, scale, ylabel, ax in [('p', 1e-8, r'mean $p$ [$10^{8}$ Pa]', axes[0]),
                                       ('h', 1e6, r'mean $h$ [$\mu$m]', axes[1])]:
            ax.plot(hist_einm[key][:n_iter] * scale, color='#0072B2', ls='-', zorder=3,
                    label=r'EINM, $\alpha=1.0$', **style)
            for color, ls, (alpha, hist) in zip(picard_colors, picard_ls, hist_picard.items()):
                ax.plot(hist[key][:n_iter] * scale, color=color, ls=ls,
                        label=rf'Picard, $\alpha={alpha}$', **style)
            ax.set_xlim(-0.5, n_iter - 0.5)
            ax.set_xlabel('Newton iteration')
            ax.set_ylabel(ylabel)
            ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        _style_axes(axes)

        handles, names = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        fig.legend(handles, names, loc='upper center', bbox_to_anchor=(0.5, 1.0),
                   ncol=len(handles), frameon=False)
        plt.show()


def plot_line_contact(problem, ref_dir=Path('../../tests/ref_data')):
    """Plot dimensionless pressure P = p/p_h and film thickness H = h Rx/a^2 of a finished
    line contact run over X = (x - x_c)/a, compared with reference data.

    a and p_h are the Hertz half-width and maximum pressure of the dry line contact.
    """
    E_star = problem.prop['elastic']['E'] / (1 - problem.prop['elastic']['v'] ** 2)
    Rx = problem.geo['Rx']
    F = problem.force_balance['force']
    a = np.sqrt(4 * F * Rx / (np.pi * E_star))
    p_h = 2 * F / (np.pi * a)

    fields = problem.fem_solver.fields
    X = (fields.get_field('x_physical')[:, 0] - problem.geo['x_contact_center']) / a
    P = fields.get_field('p')[:, 0] / p_h
    H = fields.get_field('h')[:, 0] * Rx / a ** 2

    ref_p = np.loadtxt(ref_dir / 'ref_line_contact_p.csv', delimiter=',', skiprows=1)
    ref_h = np.loadtxt(ref_dir / 'ref_line_contact_h.csv', delimiter=',', skiprows=1)

    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.2), constrained_layout=False)

        for ax, y, ref, ylabel in [(axes[0], P, ref_p, '$P = p/p_h$'),
                                   (axes[1], H, ref_h, '$H = h R_x/a^2$')]:
            ax.plot(X, y, color='#0072B2', lw=1.2, label='GaPFlow')
            ax.plot(ref[:, 0], ref[:, 1], ls='none', marker='o', markersize=4,
                    markerfacecolor='none', color='k', label='Reference (Habchi)')
            ax.set_xlabel('$X$')
            ax.set_ylabel(ylabel)
            ax.set_xlim(-2.5, 1.5)
        axes[1].set_ylim(0, 0.5)
        _style_axes(axes)

        handles, names = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.90))
        fig.legend(handles, names, loc='upper center', bbox_to_anchor=(0.5, 1.0),
                   ncol=len(handles), frameon=False)
        plt.show()
