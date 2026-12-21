Running the initial MD database as separate jobs
================================================

When a simulation with GP surrogate models starts with fewer training
datasets than ``init_size``, GaPFlow generates the missing initial MD
runs (sampled with ``init_method``) and by default runs them one after
the other before the continuum simulation starts. These runs are
independent of each other. With ``parallel: true`` in the ``db``
section, GaPFlow only prepares them, so that you can run them at the
same time as separate jobs, e.g. as a SLURM array job.

.. code:: yaml

   db:
       dtool_path: data/train   # required with parallel: true
       init_size: 5
       init_method: lhc
       parallel: true           # default: false

``parallel: true`` requires a ``dtool_path``, because the prepared runs
must be found again on the next start. The option only applies to the
initial database. MD runs added later during active learning still run
one after the other. With mock MD data (no ``md`` section), the option is
ignored with a warning.

Workflow
--------

1. **Prepare.** Start GaPFlow as usual:

   .. code:: bash

      python -m GaPFlow -i my_input_file.yaml

   GaPFlow writes the LAMMPS input files of each missing run into a dtool
   dataset in ``dtool_path`` (not frozen yet), writes the files
   ``md_runs.txt`` and ``run_md.sh`` into ``dtool_path``, prints how to
   run them, and stops. The output directory of this start contains no
   results yet and is removed (also without time stamps), so the next
   start can write into the same location.

2. **Run.** Run the prepared MD simulations with the generated script,
   in whatever way suits your computer (see below).

3. **Continue.** Start GaPFlow again with the same input file. Finished
   runs are read, their README is written and the datasets are frozen.
   If all runs have finished, the continuum simulation starts. Otherwise
   GaPFlow stops again, and ``md_runs.txt`` lists the runs that are still
   missing. Runs that are already prepared are not prepared again.

Running the jobs
----------------

Each line of ``md_runs.txt`` holds the number of MPI processes (``ncpu``
in the ``md`` section), the data directory and the LAMMPS input file of
one run. ``run_md.sh`` runs either all of them or a single one:

.. code:: bash

   bash data/train/run_md.sh       # all runs, one after the other
   bash data/train/run_md.sh 3     # only run 3 (line 3 of md_runs.txt)

Each run is started in its data directory with the LAMMPS of the GaPFlow
installation that prepared the runs. For installations from source, this
is the LAMMPS executable built with GaPFlow (the one ``gpf_lmp`` runs,
see ``gpf_info``):

.. code:: bash

   mpirun -n <ncpu> <path>/GaPFlow/_vendor/lammps/lmp_mpi -in <input file>

With an external LAMMPS Python module, GaPFlow's MD runner is used
instead, with the Python interpreter that prepared the runs:

.. code:: bash

   mpirun -n <ncpu> <python> -m GaPFlow.md.runner <input file>

Both are called with absolute paths, so the jobs do not depend on the
environment being activated. For runs on several cores, GaPFlow needs to
be installed with parallel LAMMPS (see :doc:`quickstart`), and the jobs
need to run where this installation is available. The MPI launcher can
be replaced with the environment variable ``MPIRUN``, e.g. to use
``srun``:

.. code:: bash

   MPIRUN="srun -n" bash data/train/run_md.sh 3

With an empty ``MPIRUN``, the runs are started without MPI launcher (on
one core), e.g. with the serial LAMMPS build:

.. code:: bash

   MPIRUN= bash data/train/run_md.sh 3

On a cluster with SLURM, all runs can be submitted as one array job,
with one array task per line of ``md_runs.txt``:

.. code:: bash

   #!/bin/bash
   #SBATCH --job-name=gapflow-md
   #SBATCH --array=1-5          # number of runs
   #SBATCH --ntasks=4           # ncpu (maximum of the first column of md_runs.txt)
   #SBATCH --time=12:00:00

   # load the modules (MPI) that GaPFlow was built with here

   MPIRUN="srun -n" bash data/train/run_md.sh $SLURM_ARRAY_TASK_ID

For the gold/alkane system, ``ncpu`` is an upper limit and the number of
processes of each run can be smaller (see ``atoms_per_core``), which is
why it is read from ``md_runs.txt``.

Alternatively, submit one job per run, or run them on a workstation in
the background.

Notes
-----

- A run counts as finished when its ``log.lammps`` contains the final
  line of a LAMMPS run (``Total wall time``). Runs that failed stay in
  ``md_runs.txt`` until they are rerun. To skip a run, delete its dataset
  directory from ``dtool_path``.
- If you increase ``init_size`` between starts, GaPFlow prepares the
  additional runs on the next start.
- In a Python script, ``Problem.run()`` raises ``GaPFlow.PendingMDRuns``
  (with the instructions as its message) instead of stopping the
  interpreter.
