Quick start
===========

Installation
------------

``GaPFlow`` can be installed via

::

    pip install GaPFlow

This installs GaPFlow without LAMMPS, which is sufficient for continuum
simulations and for GP surrogate models trained on mock MD data or on existing
training data. To run MD simulations, GaPFlow needs LAMMPS with the packages
EXTRA-FIX, MANYBODY and MOLECULE. There are two ways to provide it:

1. Install GaPFlow from source, which builds LAMMPS with MPI. You need MPI
   (e.g. via ``apt install openmpi-bin libopenmpi-dev`` on Debian-based systems,
   or the MPI module on a cluster) and a C++ compiler. Then run

   ::

       pip install --no-binary GaPFlow GaPFlow[parallel]

2. Use an installed LAMMPS Python module (``import lammps``), e.g. from your
   cluster, conda-forge or your own LAMMPS build (as a shared library, with
   the packages above). GaPFlow uses it if it was not installed with LAMMPS.

You can check your installation by running ``gpf_info`` from the command line.

::

    ==========
    GaPFlow
    ==========
    Version: ...
    
    ==========
    LAMMPS
    ==========
    Source: built with GaPFlow
    Version: ...
    Shared lib: <path-to-your-python-env>/lib/pythonX.Y/site-packages/GaPFlow/_vendor/lammps/liblammps_mpi.so
    Python module: <path-to-your-python-env>/lib/pythonX.Y/site-packages/GaPFlow/_vendor/lammps
    Executable: <path-to-your-python-env>/lib/pythonX.Y/site-packages/GaPFlow/_vendor/lammps/lmp_mpi
    MPI: True
    mpi4py: True
    packages: ['EXTRA-FIX', 'MANYBODY', 'MOLECULE']
    
    ==========
    muGrid
    ==========
    Version:  ...
    NetCDF4: True
    MPI: False

Installations from source also contain the LAMMPS executable, which can be run with
``gpf_lmp``, e.g. ``mpirun -n 4 gpf_lmp -in in.lmp``.

We currently do not use parallel functionalities of µGrid, so MPI support is not required.

Minimal example
---------------

Simulation inputs are commonly provided in YAML files. A typical input
file might look like this:

.. code:: yaml

   # examples/journal.yaml
   options:
       output: data/journal
       write_freq: 10
   grid:
       dx: 1.e-5
       dy: 1.
       Nx: 100
       Ny: 1
       xE: ['D', 'N', 'N']
       xW: ['D', 'N', 'N']
       yS: ['P', 'P', 'P']
       yN: ['P', 'P', 'P']
       xE_D: 877.7007
       xW_D: 877.7007
   geometry:
       type: journal
       CR: 1.e-2
       eps: 0.7
       U: 0.1
       V: 0.
   numerics:
       tol: 1e-9
       dt: 1e-10
       max_it: 200
   properties:
       shear: 0.0794
       bulk: 0.
       EOS: DH
       P0: 101325
       rho0: 877.7007
       T0: 323.15
       C1: 3.5e10
       C2: 1.23

Note that this example uses fixed-form constitutive laws without GP
surrogate models or MD data. More example input files can be found in
the examples directory.

The input files can be used to start a simulation from the command line

.. code:: bash

   python -m GaPFlow -i my_input_file.yaml

or from a Python script

.. code:: python

   from GaPFlow.problem import Problem

   myProblem = Problem.from_yaml('my_input_file.yaml')
   myProblem.run()

Simulation output is stored under the location specified in the input
file. After successful completion, you should find the following files.
- ``config.yml``: A sanitized version of your simulation input. 
- ``topo.nc``: NetCDF file containing the gap height and gradients. 
- ``sol.nc``: NetCDF file containing the solution and stress fields. 
- ``history.csv``: Contains the time series of scalar quantities (step, Ekin, residual, …) 
- ``gp_[xz,yz,zz].csv`` (Optional): Contains the time series of GP hyperparameters, database size, etc. 
- ``Xtrain.npy`` (Optional): Training data inputs
- ``Ytrain.npy`` (Optional): Training data observations
- ``Ytrain_err.npy`` (Optional): Training data observation error

GaPFlow also provides command line tools for visualizing and animating
simulation results. See :doc:`visualization` for details.