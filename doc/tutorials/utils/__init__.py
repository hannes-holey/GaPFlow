#
# Copyright 2025 Christoph Huber
#
# ### MIT License
#
"""Utility functions for tutorials."""

from .topography import (
    regen_bernoulli_venturi,
    regen_conv_slider_pocket_1d,
    regen_conv_slider_pocket_1d_hansen,
    regen_twin_parabolic_slider,
    regen_twin_parabolic_slider_id,
)
from .plotting import (
    plot_almqvist_validation,
    plot_bernoulli_validation,
    plot_couette_validation,
    plot_einm_convergence,
    plot_line_contact,
    plot_overview_1d,
    plot_poiseuille_validation,
    plot_reynolds_comparison_1d,
    plot_reynolds_comparison_2d,
    plot_solver_comparison_rho_jx,
)
from .solver_comparison import (
    build_config,
    load_template,
    print_timing,
    run_all_solvers,
    run_pressure_profile,
    run_reynolds_comparison,
    run_reynolds_solver,
    run_solver,
)

__all__ = [
    'regen_bernoulli_venturi',
    'regen_conv_slider_pocket_1d',
    'regen_conv_slider_pocket_1d_hansen',
    'regen_twin_parabolic_slider',
    'regen_twin_parabolic_slider_id',
    'plot_almqvist_validation',
    'plot_bernoulli_validation',
    'plot_couette_validation',
    'plot_einm_convergence',
    'plot_line_contact',
    'plot_overview_1d',
    'plot_poiseuille_validation',
    'plot_reynolds_comparison_1d',
    'plot_reynolds_comparison_2d',
    'plot_solver_comparison_rho_jx',
    'build_config',
    'load_template',
    'print_timing',
    'run_all_solvers',
    'run_pressure_profile',
    'run_reynolds_comparison',
    'run_reynolds_solver',
    'run_solver',
]
