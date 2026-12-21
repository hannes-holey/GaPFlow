#
# Copyright 2026 Dan Waxman
#           2025 Hannes Holey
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
import re
import sys
import shlex
import dtoolcore
from urllib.parse import urlparse
from ruamel.yaml import YAML
from dtool_lookup_api import query
from typing import Any
import numpy as np
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Float
from jax import Array
from scipy.stats import qmc

from .utils import progressbar
from .logging import get_logger

logger = get_logger("gapflow.md")

ArrayX = Float[Array, "Ntrain Nfeat"]   # Input features
ArrayY = Float[Array, "Ntrain 13"]  # Output features

yaml = YAML()
yaml.explicit_start = True
yaml.indent(mapping=4, sequence=4, offset=2)

# Schema version of the dtool README layout (bump when the meaning/shape of
# the stored 'X' columns changes, and add a migration step to
# GaPFlow/cli/migrate_readme.py). New READMEs are written in this version.
README_SCHEMA_VERSION = 2

# Schema versions that can be read. Version 2 stores named inputs and outputs
# and may contain gap-averaged lateral normal stresses (see _parse_readme and
# the examples in GaPFlow/cli/migrate_readme.py).
READABLE_SCHEMA_VERSIONS = (1, 2)

# Inputs of schema version 2, in the order of the base features.
_INPUT_NAMES = ('density', 'flux_x', 'flux_y', 'gap_height',
                'gap_slope_x', 'gap_slope_y', 'wall_velocity_x', 'wall_velocity_y')

# Wall stresses of schema version 2 (besides the normal pressure zz) and their
# index in the 13 output columns, for each wall.
_WALL_COLUMNS = {'bottom': {'yz': 4, 'xz': 5}, 'top': {'yz': 10, 'xz': 11}}

# Lateral normal stresses (gap averages) and their column in the lateral outputs.
LATERAL_COMPONENTS = ('xx', 'yy')

# Annotations of datasets prepared for MD runs outside of GaPFlow (db.parallel)
TARGET_ANNOTATION = 'gapflow_target_input'
NCPU_ANNOTATION = 'gapflow_ncpu'

# Job files written into the training path for prepared MD runs
JOB_LIST = 'md_runs.txt'
JOB_SCRIPT = 'run_md.sh'

_JOB_SCRIPT = r"""#!/bin/bash
# Run the MD simulations prepared by GaPFlow for the initial database.
#
# Each line of md_runs.txt holds the number of MPI processes, the data
# directory and the LAMMPS input file of one run (tab-separated).
#
#   bash run_md.sh       # all runs, one after the other
#   bash run_md.sh 3     # only run 3 (line 3), e.g. in a SLURM array job:
#                        #   #SBATCH --array=1-<number of runs>
#                        #   bash run_md.sh $SLURM_ARRAY_TASK_ID
#
# The runs use the LAMMPS of the GaPFlow installation that prepared them: its
# LAMMPS executable (as gpf_lmp), or with an external LAMMPS Python module
# GaPFlow's MD runner.
# The MPI launcher can be changed with the environment variable MPIRUN, e.g.
#   MPIRUN="srun -n" bash run_md.sh 3
#   MPIRUN= bash run_md.sh 3             (without MPI launcher, serial)
#
# Afterwards, start GaPFlow again with the same input file.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOBS="$HERE/md_runs.txt"
MPIRUN="${MPIRUN-mpirun -n}"
LMP="${LMP:-@LMP@}"

run() {
    IFS=$'	' read -r ncpu dir infile <<< "$(sed -n "${1}p" "$JOBS")"
    if [ -z "$dir" ]; then
        echo "No run $1 in $JOBS" >&2
        return 1
    fi
    echo "Run $1: $dir"
    if [ -n "$MPIRUN" ]; then
        (cd "$dir" && $MPIRUN "$ncpu" $LMP "$infile")
    else
        (cd "$dir" && $LMP "$infile")
    fi
}

if [ $# -gt 0 ]; then
    run "$1"
else
    for i in $(seq 1 "$(wc -l < "$JOBS")"); do
        run "$i"
    done
fi
"""


def _lammps_command() -> str:
    """Command of the job script to run a LAMMPS input file (followed by its name).

    The LAMMPS executable built with GaPFlow (the one gpf_lmp runs), else GaPFlow's
    MD runner with the Python interpreter of this process (e.g. with an external
    LAMMPS Python module). Both with absolute paths, so the jobs do not depend on
    the environment being activated.
    """
    from .md._lammps import executable_path  # here to avoid a circular import

    exe = executable_path()
    if exe is not None:
        return f"{shlex.quote(exe)} -in"
    return f"{shlex.quote(sys.executable)} -m GaPFlow.md.runner"


class PendingMDRuns(RuntimeError):
    """Raised when MD runs of the initial database have been prepared but not run yet (db.parallel)."""


# Maps human-readable names to base feature indices.
# Index layout: 0-2 solution (rho, jx, jy), 3-5 topography (h, dhdx, dhdy),
#               6-7 wall velocities (U, V), 8+ extra features.
_FEATURE_NAMES = {
    'rho': 0, 'jx': 1, 'jy': 2,
    'h': 3, 'dhdx': 4, 'dhdy': 5,
    'U': 6, 'V': 7,
}


def _eval_derived_expr(expr: str, features: Array) -> Array:
    """Evaluate a derived feature expression against a feature array.

    ``features`` must be indexed along its first axis (feature index), e.g.
    shape ``(num_features, N)`` for a batch or ``(num_features, Nx, Ny)`` for
    spatial fields.

    Supports named tokens (rho, jx, jy, h, dhdx, dhdy, U, V) and index
    notation ``f[i]`` for extra features (i >= 8). Any valid Python arithmetic
    expression using ``jnp`` is allowed.

    Examples: ``"U / h"``, ``"f[8] / h"``, ``"1. / rho"``,
              ``"(jx**2 + jy**2)**0.5 / rho"``
    """
    code = re.sub(r'f\[(\d+)\]', r'features[\1]', expr)
    for name, idx in _FEATURE_NAMES.items():
        code = re.sub(rf'\b{name}\b', f'features[{idx}]', code)
    return eval(code, {"__builtins__": {}}, {"features": features, "jnp": jnp})


def _check_readme_version(rm: dict, source: str = "dataset") -> None:
    """Fail loudly if a loaded README is not in the schema this code expects.

    READMEs are versioned via a top-level 'schema_version' tag (missing means
    version 0, i.e. predating the tag). This code does not attempt to migrate
    them on the fly; run the 'gpf_migrate_readme' CLI script on the dataset's
    dtool base URI first.
    """
    version = rm.get('schema_version', 0)

    if version not in READABLE_SCHEMA_VERSIONS:
        raise ValueError(
            f"README for '{source}' has schema_version {version}, but this "
            f"installation reads {READABLE_SCHEMA_VERSIONS}. Run "
            "'gpf_migrate_readme' on the dataset's dtool base URI before loading it."
        )


def wall_outputs_to_Y(wall: dict) -> tuple:
    """The 13 GaPFlow outputs (pressure and wall stresses) from the stresses on each wall.

    The pressure is the mean normal pressure (zz) of both walls. Its standard error
    is the root mean square of the standard errors of both walls.

    Parameters
    ----------
    wall : dict
        For 'bottom' and 'top', the components 'zz', 'xz' and 'yz' (missing ones
        are zero), each a dict with 'mean' and 'stderr' (README schema version 2).

    Returns
    -------
    Y, Yerr : numpy.ndarray
        Mean and standard error of the 13 outputs.
    """
    Y, Yerr = np.zeros(13), np.zeros(13)
    zero = {'mean': 0., 'stderr': 0.}

    zz = [wall[side].get('zz', zero) for side in ('bottom', 'top')]
    Y[0] = (zz[0]['mean'] + zz[1]['mean']) / 2.
    Yerr[0] = np.sqrt((zz[0]['stderr']**2 + zz[1]['stderr']**2) / 2.)

    for side, columns in _WALL_COLUMNS.items():
        for name, index in columns.items():
            value = wall[side].get(name, zero)
            Y[index], Yerr[index] = value['mean'], value['stderr']

    return Y, Yerr


def wall_outputs_from_Y(Y, Yerr) -> dict:
    """The stresses on each wall from the 13 GaPFlow outputs (inverse of wall_outputs_to_Y).

    Both walls get the pressure and its standard error, since the 13 outputs
    do not contain the normal pressure of each wall.
    """
    wall = {}
    for side, columns in _WALL_COLUMNS.items():
        wall[side] = {'zz': {'mean': float(Y[0]), 'stderr': float(Yerr[0])}}
        for name in ('xz', 'yz'):
            wall[side][name] = {'mean': float(Y[columns[name]]), 'stderr': float(Yerr[columns[name]])}

    return wall


def _parse_readme(rm: dict) -> tuple:
    """Return inputs, outputs and standard errors stored in a README.

    Parameters
    ----------
    rm : dict
        README content (schema version 1 or 2).

    Returns
    -------
    X : list
        Inputs (base features followed by extra features).
    Y, Yerr : list
        Mean and standard error of the 13 outputs (pressure and wall stresses).
    Ylat, Ylat_err : list
        Mean and standard error of the gap-averaged lateral normal stresses
        (xx, yy), NaN if not measured. They refer to the input gap height, i.e.
        ``h * Ylat`` is the lateral force per width carried by the fluid.
    """
    nan = float('nan')

    if rm.get('schema_version', 0) < 2:
        return rm['X'], rm['Y'], rm['Yerr'], [nan, nan], [nan, nan]

    inputs = rm['inputs']
    X = [inputs[name] for name in _INPUT_NAMES] + list(inputs.get('extra', []))

    Y, Yerr = (values.tolist() for values in wall_outputs_to_Y(rm['outputs']))

    Ylat, Ylat_err = [nan, nan], [nan, nan]
    gap = rm['outputs'].get('gap')
    if gap is not None:
        for i, name in enumerate(LATERAL_COMPONENTS):
            if name in gap:
                Ylat[i] = gap[name]['mean']
                Ylat_err[i] = gap[name]['stderr']

    return X, Y, Yerr, Ylat, Ylat_err


def readme_entries(X, wall: dict, Ylat=None, Ylat_err=None, unit: str | None = None) -> dict:
    """Inputs and outputs of a README in schema version 2.

    Parameters
    ----------
    X : array_like
        Inputs (base features followed by extra features). The gap height is
        the measured one.
    wall : dict
        Stresses on each wall ('bottom', 'top'), see ``wall_outputs_to_Y``.
    Ylat, Ylat_err : array_like, optional
        Mean and standard error of the gap-averaged lateral normal stresses
        (xx, yy) over the gap height of X. Omitted if missing or not finite.
    unit : str, optional
        Unit of the stresses, as used by the MD runner (not written if None).

    Returns
    -------
    dict
        The entries 'inputs' and 'outputs'.
    """
    X = [float(x) for x in X]
    inputs = dict(zip(_INPUT_NAMES, X))
    inputs['extra'] = X[len(_INPUT_NAMES):]

    outputs = {} if unit is None else {'unit': unit}
    outputs.update({side: {name: {'mean': float(value['mean']), 'stderr': float(value['stderr'])}
                           for name, value in wall[side].items()}
                    for side in ('bottom', 'top')})

    if Ylat is not None and all(jnp.isfinite(jnp.asarray(Ylat))):
        gap = {name: {'mean': float(Ylat[i]), 'stderr': float(Ylat_err[i])}
               for i, name in enumerate(LATERAL_COMPONENTS)}
        outputs['gap'] = gap

    return {'inputs': inputs, 'outputs': outputs}


class Database:
    """
    Container for GP training datasets.

    Handles dataset initialization, normalization, data addition,
    and optional dtool integration for persistent dataset storage.

    Parameters
    ----------
    md : GaPFlow.md.MolecularDynamics
        An instance of the MD runner object. Adding a data point will lead to calling its `run` method.
    db : dict
        Configuration dictionary with keys:

        - ``'dtool_path'`` : str, path where training data is stored and loaded from.
        - ``'init_size'`` : int, minimum dataset size.
        - ``'init_width'`` : float, relative sampling width.
        - ``'init_method'`` : str, name of the (quasi-)random initialization method ('lhc', 'rand', 'sobol').
        - ``'init_seed'`` : int, random seed for initialization.
    num_extra_features : int, number of additional features (next to solution, gap height + gradients)
        stored with the database (default is 1)

    """

    def __init__(
        self,
        md: Any,
        db: dict,
        num_extra_features: int = 0,
        num_derived_features: int = 0,
        derived_expressions: list[str] = []
    ) -> None:

        self._md = md
        self._db = db
        self._derived_expressions = derived_expressions

        self._output_path = None
        _training_path = db.get('dtool_path')

        if _training_path is not None:
            self._temporary_training_path = False

            if isinstance(_training_path, list):
                _training_paths = _training_path
            else:
                _training_paths = [_training_path]

            readme_list = []
            for path in _training_paths:
                readme_list.extend(self.get_readme_list_local(path))

            self.set_training_path(_training_paths[0])
        else:
            self._temporary_training_path = True
            self.set_training_path('/tmp/')
            readme_list = []

        if len(readme_list) > 0:
            Xtrain, Ytrain, Yerr, Ylat, Ylat_err = (jnp.array(values) for values in
                                                    zip(*(_parse_readme(rm) for rm in readme_list)))

            # Infer num_extra_features from the loaded data so the database is
            # self-describing regardless of the constructor default.
            num_extra_features = Xtrain.shape[1] - 8

        else:
            # Empty arrays use base feature count; derived cols are computed on-the-fly.
            Xtrain = jnp.empty((0, 8 + num_extra_features))
            Ytrain = jnp.empty((0, 13))
            Yerr = jnp.empty((0, 13))
            Ylat = jnp.empty((0, len(LATERAL_COMPONENTS)))
            Ylat_err = jnp.empty((0, len(LATERAL_COMPONENTS)))

        self._num_extra_features = num_extra_features
        # 6 base features (rho, jx, jy, h, dhdx, dhdy)
        # + 2 wall velocities (U, V)
        # + extra features (e.g. slip length)
        self._num_base_features = 8 + num_extra_features
        # + derived features (computed combinations, never stored persistently)
        self._num_features = self._num_base_features + num_derived_features

        self._Xtrain = Xtrain
        self._Xtrain_target = Xtrain
        self._Ytrain = Ytrain
        self._Ytrain_err = Yerr
        self._Ytrain_lateral = Ylat
        self._Ytrain_lateral_err = Ylat_err

        if self.size == 0:
            input_norm = 'none'
            output_norm = 'none'
        else:
            input_norm = self._db['normalizer_X']
            output_norm = self._db['normalizer_Y']

        # Normalizer covers all features (base + derived).
        self._X_shift, self._X_scale = self._normalizer(
            self._augment_with_derived(self._Xtrain), mode=input_norm)
        self._Y_shift, self._Y_scale = self._normalizer(self._Ytrain, mode=output_norm)
        self._update_lateral_normalizer(output_norm)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------
    @property
    def config(self) -> dict:
        """Configuration parameters of the database object."""
        return self._db

    @property
    def md_config(self) -> dict:
        """Configuration parameters of the attached MD runner object."""
        return self._md.params

    def _augment_with_derived(self, X: ArrayX) -> ArrayX:
        """Append derived feature columns to X (base features only).

        Accepts either a 1-D array of shape ``(num_base_features,)`` for a
        single sample, or a 2-D array of shape ``(N, num_base_features)``.
        Returns an array with ``num_derived`` extra columns appended.
        """
        if not self._derived_expressions:
            return X
        is_1d = X.ndim == 1
        if is_1d:
            X = X[jnp.newaxis, :]
        # features indexed along first axis so features[i] selects feature i.
        features = X.T
        derived_cols = jnp.vstack([
            _eval_derived_expr(expr, features)
            for expr in self._derived_expressions
        ]).T
        result = jnp.concatenate([X, derived_cols], axis=1)
        return result.squeeze(0) if is_1d else result

    @property
    def Xtrain(self) -> ArrayX:
        """Normalized input features of shape (Ntrain, Nfeat)."""
        return (self._augment_with_derived(self._Xtrain) - self._X_shift) / self.X_scale

    @property
    def Xtrain_target(self) -> ArrayX:
        """Normalized target input features of shape (Ntrain, Nfeat)."""
        return (self._augment_with_derived(self._Xtrain_target) - self._X_shift) / self.X_scale

    @property
    def Ytrain(self) -> ArrayY:
        """Normalized observations of shape (Ntrain, 13)."""
        return (self._Ytrain - self._Y_shift) / self.Y_scale

    @property
    def Ytrain_err(self) -> ArrayY:
        """Normalized observation error of shape (Ntrain, 13)."""
        return self._Ytrain_err / self.Y_scale

    @property
    def has_lateral_stress(self) -> bool:
        """True if any training sample contains the lateral normal stresses."""
        return bool(jnp.any(self.lateral_mask))

    @property
    def lateral_mask(self) -> Array:
        """True for the training samples that contain both lateral normal stresses, shape (Ntrain,)."""
        return jnp.all(jnp.isfinite(self._Ytrain_lateral), axis=1)

    @property
    def Ytrain_lateral(self) -> Array:
        """Normalized lateral normal stresses (xx, yy) of shape (Ntrain, 2), NaN if missing."""
        return (self._Ytrain_lateral - self._Ylat_shift) / self._Ylat_scale

    @property
    def Ytrain_lateral_err(self) -> Array:
        """Normalized standard error of the lateral normal stresses of shape (Ntrain, 2)."""
        return self._Ytrain_lateral_err / self._Ylat_scale

    @property
    def Ylat_shift(self) -> Array:
        """Normalization shift of the lateral normal stresses."""
        return self._Ylat_shift

    @property
    def Ylat_scale(self) -> Array:
        """Normalization scale of the lateral normal stresses."""
        return self._Ylat_scale

    @property
    def size(self) -> int:
        """Number of training samples currently stored."""
        return self._Xtrain.shape[0]

    @property
    def X_scale(self) -> ArrayX:
        """Normalization constants for input features."""
        return self._X_scale

    @property
    def Y_scale(self) -> ArrayY:
        """Normalization constants for observations"""
        return self._Y_scale

    @property
    def X_shift(self) -> ArrayX:
        """Normalization constants for input features."""
        return self._X_shift

    @property
    def Y_shift(self) -> ArrayY:
        """Normalization constants for observations"""
        return self._Y_shift

    @property
    def num_features(self) -> int:
        """Number of possible features, actual ones are selected from GP's active_dims."""
        return self._num_features

    @property
    def num_extra_features(self) -> int:
        """Number of extra (statically provided) features beyond the 8 base features."""
        return self._num_extra_features

    @property
    def has_mock_md(self) -> bool:
        """Flag that indicates whether the attached MD runner is a 'mock' object."""
        return self._md.is_mock

    @property
    def output_path(self) -> str:
        """Simulation output path"""
        return self._output_path

    @output_path.setter
    def output_path(self, path) -> None:
        """Simulation output path setter."""
        self._output_path = path

    @property
    def training_path(self) -> str:
        """Local storage location of dtool datasets."""
        return self._training_path

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def get_readme_list_local(self, training_path=None):
        """Get list of dtool README files for existing MD runs
        from a local directory.

        The datasets are sorted by name (for datasets written by GaPFlow, by
        creation time), independent of the order of the directory listing.

        Returns
        -------
        list
            List of dicts containing the readme content
        """

        if training_path is None:
            training_path = self.training_path

        readme_list = []
        datasets = sorted(dtoolcore.iter_datasets_in_base_uri(training_path), key=lambda ds: ds.name)
        for ds in datasets:
            rm = yaml.load(ds.get_readme_content())
            _check_readme_version(rm, source=ds.name)
            readme_list.append(rm)
            logger.info('- %s (%s)', ds.uuid, ds.name)

        logger.info("Loading %d local datasets in '%s'.", len(readme_list), training_path)

        return readme_list

    def get_readme_list_remote(self):
        """Get list of dtool README files for existing MD runs
        from a remote data server (via dtool_lookup_api)

        In the future, one should be able to pass a valid MongoDB
        query string to select data.

        Returns
        -------
        list
            List of dicts containing the readme content
        """

        # TODO: Pass a textfile w/ uuids or yaml with query string
        query_dict = {"readme.description": {"$regex": "Dummy"}}
        remote_ds_list = query(query_dict)

        remote_ds = [dtoolcore.DataSet.from_uri(ds['uri'])
                     for ds in progressbar(remote_ds_list,
                                           prefix="Loading remote datasets based on dtool query: ")]

        readme_list = []
        for ds in remote_ds:
            rm = yaml.load(ds.get_readme_content())
            _check_readme_version(rm, source=ds.name)
            readme_list.append(rm)

        return readme_list

    def set_training_path(self,
                          new_path: str,
                          check_temporary: bool = False) -> None:
        """Set training path.

        This modifies the storage location of dtool basepaths,
        also for the attached MD runner object.

        Parameters
        ----------
        new_path : str
            Training path
        """

        if check_temporary:
            overwrite = self._temporary_training_path
        else:
            overwrite = True

        if overwrite:
            if not os.path.exists(new_path):
                os.makedirs(new_path)

            self._training_path = new_path
            self._md._dtool_basepath = new_path
            self._db['dtool_path'] = new_path

    def _update_lateral_normalizer(self, mode) -> None:
        """Normalization of the lateral normal stresses, from the samples that contain them."""
        if self.has_lateral_stress:
            self._Ylat_shift, self._Ylat_scale = self._normalizer(self._Ytrain_lateral[self.lateral_mask], mode=mode)
        else:
            self._Ylat_shift, self._Ylat_scale = self._normalizer(self._Ytrain_lateral, mode='none')

    def _normalizer(self, x: ArrayX, mode) -> ArrayX:
        """Compute feature-wise normalization factors."""

        shift = jnp.zeros(x.shape[1])
        scale = jnp.ones(x.shape[1])

        if mode == 'max':
            scale = jnp.maximum(jnp.max(jnp.abs(x - shift), axis=0), 1e-12)
        elif mode == 'minmax':
            shift = jnp.min(x, axis=0)
            scale = jnp.maximum(jnp.max(x - shift, axis=0), 1e-12)
        elif mode == 'standard':
            shift = jnp.mean(x, axis=0)
            scale = jnp.maximum(jnp.std(x, axis=0), 1e-12)

        return shift, scale

    def write(self) -> None:
        """Write the dataset arrays to disk (if the simulation output path is specified)."""
        if self.output_path is not None:
            jnp.save(os.path.join(self.output_path, "Xtrain.npy"), self._Xtrain)
            jnp.save(os.path.join(self.output_path, "Ytrain.npy"), self._Ytrain)
            jnp.save(os.path.join(self.output_path, "Ytrain_err.npy"), self._Ytrain_err)
            if self.has_lateral_stress:
                jnp.save(os.path.join(self.output_path, "Ytrain_lateral.npy"), self._Ytrain_lateral)
                jnp.save(os.path.join(self.output_path, "Ytrain_lateral_err.npy"), self._Ytrain_lateral_err)

    # ------------------------------------------------------------------
    # Data management
    # ------------------------------------------------------------------
    def initialize(
        self,
        Xtest: ArrayX,
        dim: int = 1
    ) -> None:
        """
        Initialize database.

        With ``parallel: true`` in the db config, the MD runs are not run here but only
        prepared (input files in dtool proto datasets in the training path), to be run
        as separate jobs (see the generated ``run_md.sh``). Prepared runs that have
        finished are added when the database is initialized again.

        Parameters
        ----------
        Xtest : jax.Array
            Candidate test points of shape (n_test, 6).
        dim : int
            Dimension of the fluid problem (either 1 or 2, defaults to 1)

        Raises
        ------
        PendingMDRuns
            If prepared MD runs have not finished yet (only with ``parallel: true``).
        """

        parallel = self._db.get('parallel', False)
        if parallel and self._md.is_mock:
            logger.warning("Mock MD runs are not run separately, ignore 'parallel' option.")
            parallel = False

        pending = self._collect_prepared_runs() if parallel else []

        init_size = self._db['init_size']
        Nsample = init_size - self.size - len(pending)

        if Nsample > 0:
            logger.info("Database contains less than %d MD runs.", init_size)
            logger.info("Generate new training data in %s", self.training_path)

            Xnew = self._initial_samples(Xtest, dim, Nsample)

            if parallel:
                pending += self._prepare_runs(Xnew, first_tag=self.size + len(pending) + 1)
            else:
                self.add_data(Xnew)
        else:
            # Also write training data to file when no new data is added
            self.write()

        if pending:
            self._write_job_files(pending)
            raise PendingMDRuns(self._pending_message(pending))

    def _initial_samples(self, Xtest: ArrayX, dim: int, Nsample: int) -> ArrayX:
        """(Quasi-)random inputs for the initial database around the mean of the test inputs."""

        init_method = self._db['init_method']
        init_halfwidth = self._db['init_halfwidth']
        init_seed = self._db['init_seed']

        if dim == 1:
            active = jnp.array([0, 1])
        else:
            active = jnp.array([0, 1, 2])

        central_values = jnp.mean(Xtest, axis=0)
        ref_values = jnp.array([central_values[0],
                                jnp.hypot(central_values[1], central_values[2]),
                                jnp.hypot(central_values[1], central_values[2])])[active]
        half_widths = jnp.array(init_halfwidth)[active]
        l_bounds = central_values[active] - half_widths * ref_values
        u_bounds = central_values[active] + half_widths * ref_values

        key = jr.key(init_seed)
        key, subkey = jr.split(key)

        if init_method == 'rand':
            _samples = _get_random_samples(subkey, Nsample, l_bounds, u_bounds)
        elif init_method == 'lhc':
            _samples = _get_lhc_samples(Nsample, l_bounds, u_bounds)
        elif init_method == 'sobol':
            _samples = _get_sobol_samples(Nsample, l_bounds, u_bounds)
            Nsample = _samples.shape[0]

        key, subkey = jr.split(key)
        choice = jr.choice(subkey, Xtest.shape[0], shape=(Nsample,), replace=False).tolist()

        return jnp.column_stack([
            jnp.hstack([_samples, jnp.zeros((Nsample, 1))]) if len(active) == 2 else _samples,  # rho, jx, jy
            Xtest[choice, 3:],  # h dh_dx dh_dy + ...
        ])

    def _collect_prepared_runs(self) -> list:
        """Add the finished MD runs prepared in the training path, and return the unfinished ones.

        Returns
        -------
        list
            (proto dataset, local path, target input, number of MPI processes) of each unfinished run.
        """
        prepared = []
        for ds in sorted(dtoolcore.iter_proto_datasets_in_base_uri(self.training_path), key=lambda ds: ds.name):
            if TARGET_ANNOTATION not in ds.list_annotation_names():
                continue
            location = urlparse(ds.uri).path
            if os.name == 'nt':
                location = location[1:]
            X_target = jnp.array(ds.get_annotation(TARGET_ANNOTATION))
            ncpu = int(ds.get_annotation(NCPU_ANNOTATION))
            prepared.append((ds, location, X_target, ncpu))

        pending = []
        finished = 0
        for ds, location, X_target, ncpu in prepared:
            if self._md.is_complete(location):
                logger.info("Add finished MD run %s", ds.name)
                self._append(X_target, self._md.finalize(ds, location, X_target))
                finished += 1
            else:
                pending.append((ds, location, X_target, ncpu))

        if prepared:
            logger.info("Found %d prepared MD runs in %s (%d finished, %d not finished).",
                        len(prepared), self.training_path, finished, len(pending))
        if finished:
            self.write()

        return pending

    def _prepare_runs(self, Xnew: ArrayX, first_tag: int) -> list:
        """Prepare MD runs without running them (see :meth:`_collect_prepared_runs` for the returned list)."""
        prepared = []
        for i, Xi in enumerate(Xnew):
            Xi_base = Xi[:self._num_base_features]
            ds, location = self._md.prepare(Xi_base, first_tag + i)
            logger.info("Prepared MD run %s", ds.name)
            prepared.append((ds, location, Xi_base, max(int(self._md.num_worker), 1)))

        return prepared

    def _write_job_files(self, pending: list) -> None:
        """Write the list of unfinished MD runs and a script to run them into the training path."""
        with open(os.path.join(self.training_path, JOB_LIST), 'w') as f:
            for _, location, _, ncpu in pending:
                f.write(f"{max(ncpu, 1)}\t{os.path.join(location, 'data')}\t{self._md.main_file}\n")

        script = os.path.join(self.training_path, JOB_SCRIPT)
        with open(script, 'w') as f:
            f.write(_JOB_SCRIPT.replace('@LMP@', _lammps_command()))
        os.chmod(script, 0o755)

    def _pending_message(self, pending: list) -> str:
        script = os.path.join(os.path.abspath(self.training_path), JOB_SCRIPT)
        n = len(pending)
        return "\n".join([
            f"{n} MD run(s) of the initial database are prepared but not finished, "
            f"see {os.path.join(os.path.abspath(self.training_path), JOB_LIST)}.",
            "Run them as separate jobs, e.g.",
            f"    bash {script}        # all, one after the other",
            f"    bash {script} <i>    # run i = 1..{n}, e.g. in a SLURM array job (--array=1-{n})",
            "and start GaPFlow again with the same input file once they have finished.",
        ])

    def _append(self, X_target: ArrayX, result: tuple) -> None:
        """Append the result of an MD run and update the normalization."""
        X, Y, Ye, Ylat, Ylat_err = result

        self._Xtrain_target = jnp.vstack([self._Xtrain_target, X_target])
        self._Xtrain = jnp.vstack([self._Xtrain, X])
        self._Ytrain = jnp.vstack([self._Ytrain, Y])
        self._Ytrain_err = jnp.vstack([self._Ytrain_err, Ye])
        self._Ytrain_lateral = jnp.vstack([self._Ytrain_lateral, Ylat])
        self._Ytrain_lateral_err = jnp.vstack([self._Ytrain_lateral_err, Ylat_err])

        self._X_shift, self._X_scale = self._normalizer(
            self._augment_with_derived(self._Xtrain), mode=self._db['normalizer_X'])
        self._Y_shift, self._Y_scale = self._normalizer(self._Ytrain, mode=self._db['normalizer_Y'])
        self._update_lateral_normalizer(self._db['normalizer_Y'])

    def add_data(
        self,
        Xnew: ArrayX,
    ) -> None:
        """
        Add new data entries to the database.

        Parameters
        ----------
        Xnew : jax.Array
            New samples of shape (Nnew, Nfeat).
        """
        size_before = self.size

        for Xi in Xnew:
            size_before += 1

            # Strip any derived feature columns — MD only needs base features.
            Xi_base = Xi[:self._num_base_features]

            # Lateral normal stresses are NaN if the MD run does not measure them
            self._append(Xi_base, self._md.run(Xi_base, size_before))

        self.write()


def _get_random_samples(key, N, lo, hi):
    """Random samples

    Parameters
    ----------
    key : int
        Random seed
    N : int
        Number of samples
    lo : array-like
        Lower bounds
    hi : array-like
        Upper bounds

    Returns
    -------
    numpy.ndarray
        Scaled samples
    """
    dim = len(lo)
    samples = jr.uniform(
        key,
        shape=(N, dim),
        minval=lo[None, :],
        maxval=hi[None, :],
    )

    return samples


def _get_lhc_samples(N, lo, hi):
    """Latin hypercube sampler

    Parameters
    ----------
    N : int
        Number of samples
    lo : array-like
        Lower bounds
    hi : array-like
        Upper bounds

    Returns
    -------
    numpy.ndarray
        Scaled samples
    """

    dim = len(lo)
    sampler = qmc.LatinHypercube(d=dim)
    sample = sampler.random(n=N)
    scaled_samples = qmc.scale(sample, lo, hi)

    return scaled_samples


def _get_sobol_samples(N, lo, hi):
    """Sobol sampler

    Parameters
    ----------
    N : int
        Number of samples
    lo : array-like
        Lower bounds
    hi : array-like
        Upper bounds

    Returns
    -------
    numpy.ndarray
        Scaled samples
    """

    dim = len(lo)
    sampler = qmc.Sobol(d=dim)
    m = int(jnp.log2(N))
    if int(2**m) != N:
        m = int(jnp.ceil(jnp.log2(N)))
        logger.info("Sample size should be a power of 2 for Sobol sampling. Use Ninit=%d.", 2**m)
    sample = sampler.random_base2(m=m)
    scaled_samples = qmc.scale(sample, lo, hi)

    return scaled_samples
