Implicit Solver (FEM)
=====================

Tutorials 1 to 4 lead to a first simulation: the equations and the grid, the configuration, boundary conditions and
cavitation. Tutorials 5 to 8 change a simulation from Python: own models, the gap height with elastic walls and load,
the time loop with checkpoints and new runs, and own equations. Tutorials 9 to 11 validate the solver against
analytic solutions, published results and other solvers.

.. toctree::
    :maxdepth: 1

    fem_01_overview.ipynb
    fem_02_config.ipynb
    fem_03_boundary_conditions.ipynb
    fem_04_cavitation.ipynb
    fem_05_fields_models.ipynb
    fem_06_gap_height.ipynb
    fem_07_time_loop.ipynb
    fem_08_own_equations.ipynb
    fem_09_validation_analytic.ipynb
    fem_10_validation_literature.ipynb
    fem_11_solver_comparison.ipynb

Reference
---------

Notebook A lists all options of the input file, notebook B the calls for scripting, and notebook C the equations of the term library.

.. toctree::
    :maxdepth: 1

    A_config.ipynb
    B_scripting.ipynb
    C_equations.ipynb
