#
# Copyright 2025-2026 Hannes Holey
#           2026 Dan Waxman
#           2025-2026 Christoph Huber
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
import io
import numpy as np
from copy import deepcopy
from datetime import datetime
from collections import deque
from muGrid import GlobalFieldCollection, FileIONetCDF

from typing import Self, Type
import numpy.typing as npt

from . import __version__
from .db import Database, PendingMDRuns
from .topography import Topography
from .io import read_yaml_input, write_yaml, create_output_directory, remove_output_directory, history_to_csv
from .utils import handle_signals, get_termination_signals, above_tolerance
from .models import WallStress, BulkStress, Pressure, LateralStress
from .models.kernels import copy_kernel_files
from .integrate import predictor_corrector, source
from .md import Mock, LennardJones, GoldAlkane
from .viz.plotting import _plot_height_1d_from_field, _plot_height_2d_from_field
from .viz.plotting import _plot_sol_from_field_1d, _plot_sol_from_field_2d
from .viz.animations import animate_1d, animate_1d_gp, animate_2d
from .logging import get_logger

# Configure module logger writing to gapflow_problem.log via centralized helper
logger = get_logger("gapflow.problem")


class Problem:
    """
    Problem driver for GaPFlow simulations.

    Sets up field collections, constitutive models (pressure, wall stress,
    bulk stress), optional Gaussian-process surrogate databases, time-stepping
    parameters, and I/O.

    Notes
    -----
    Calling the constructor :meth:`__init__` directly expects properly formatted input dictionaries.
    It is recommended to use the :meth:`from_yaml` or :meth:`from_string` class methods, which automatically
    sanitize the simulation input.

    Examples
    --------
        >>> from GaPFlow import Problem
        >>> myProblem = Problem.from_yaml('my_input_file.yaml')

    """

    def __init__(self,
                 options: dict,
                 grid: dict,
                 numerics: dict,
                 prop: dict,
                 geo: dict,
                 gp: dict | None = None,
                 database: Database | None = None,
                 extra_field: npt.NDArray | None = None
                 ) -> None:
        """Constructor.

        Parameters
        ----------
        options : dict
            general simulation options.
        grid : dict
            Parameters controlling spatial discretization.
        numerics : dict
            Time integration parameters.
        prop : dict
            Material properties.
        geo : dict
            Geometry settings.
        gp : dict or None
            Parameters controlling the GP surrogate models.
        database : GaPFlow.db.Database or None
            A database object, handling the GP training data with an attached MD runner.
        extra_field: numpy.ndarray or None
            An additional field, whose entries can be used as GP features
            (besides the solution itself and the topography).
        """

        self._database = database

        if database is not None:
            if not database.has_mock_md:
                prop['shear'] = 0.
                prop['bulk'] = 0.

        self.options = options
        self.grid = grid
        self.numerics = numerics
        self.geo = geo
        self.prop = prop

        # Initialize field collection
        nb_grid_pts = (self.grid['Nx'] + 2,
                       self.grid['Ny'] + 2)
        self._fc = GlobalFieldCollection(nb_grid_pts)

        # Solution field
        self.step = None
        self.__field = self._fc.real_field('solution', (3,))
        self._initialize(rho0=prop['rho0'], U=geo['U'], V=geo['V'])

        # Initialize extra field (only allocate if extra data is actually present).
        if database is not None:
            num_extra_features = database.num_extra_features
        elif extra_field is not None:
            num_extra_features = extra_field.shape[0]
        else:
            num_extra_features = 0
        extra = self._fc.real_field('extra', (num_extra_features,))
        if extra_field is not None:
            extra.p[...] = extra_field

        # Forward declaration of cross-dependent fields
        self._fc.register_real_field('x')
        self._fc.register_real_field('y')
        self._fc.register_real_field('pressure')
        self._fc.register_real_field('topography', (4,))

        # Initialize stress and topography models
        self.has_gp_model = gp is not None
        gpx, gpy, gpz, gpxx, gpyy = self._select_gp_config(gp)
        self.pressure = Pressure(self._fc, prop, geo, data=database, gp=gpz)
        self.lateral_stress_xx = LateralStress(self._fc, prop, geo, direction='x', data=database, gp=gpxx)
        # yy follows the GP for the mean lateral stress, otherwise its own GP or the pressure
        follow = self.lateral_stress_xx if gpxx is not None and gpxx['components'] == 'mean' else None
        self.lateral_stress_yy = LateralStress(self._fc, prop, geo, direction='y', data=database, gp=gpyy,
                                               follow=follow)
        self.bulk_stress = BulkStress(self._fc, prop, geo, data=None, gp=None)
        self.wall_stress_xz = WallStress(self._fc, prop, geo, direction='x', data=database, gp=gpx)
        self.wall_stress_yz = WallStress(self._fc, prop, geo, direction='y', data=database, gp=gpy)

        self.topo = Topography(self._fc, self.grid, geo, prop)

        # I/O
        if not self.options['silent']:

            self.outdir, self._outdir_created = create_output_directory(options['output'], options['use_tstamp'],
                                                                        return_created=True)
            self.filename = os.path.join(self.outdir, 'sol.nc')
            self.topofilename = os.path.join(self.outdir, 'topo.nc')

            # Reconfigure module loggers to write into the simulation output directory
            # so all components write into the same outdir logfile(s).
            get_logger("gapflow.problem", outdir=self.outdir, force=True)

            if database is not None:
                # Set training path inside output path
                # if database.overwrite_training_path:
                database.set_training_path(os.path.join(self.outdir, 'train'),
                                           check_temporary=True)

                database.output_path = self.outdir
                options['output'] = self.outdir

                get_logger("gapflow.gp", outdir=self.outdir, force=True)
                get_logger("gapflow.md", outdir=self.outdir, force=True)

            # Reconstruct dict
            full_dict = {}
            full_dict.update(version=__version__)

            for k, v in zip(['options', 'grid', 'numerics', 'geo', 'prop'],
                            [options, grid, numerics, geo, prop]):
                full_dict[k] = v

            if database is not None:
                # Kernel files are copied to the output directory, config.yml refers to the copies
                full_dict['gp'] = copy_kernel_files(gp, self.outdir)
                full_dict['db'] = database.config
                full_dict['md'] = database.md_config

            write_yaml(full_dict, os.path.join(self.outdir, 'config.yml'))

            # Write gap height and gradients
            self.topofile = FileIONetCDF(self.topofilename, open_mode='overwrite')
            self.topofile.register_field_collection(self._fc, field_names=['topography'])
            self.topofile.append_frame().write()

            # Solution fields
            self.file = FileIONetCDF(self.filename, open_mode='overwrite')
            self.field_names = ['solution', 'pressure', 'wall_stress_xz', 'wall_stress_yz']

            if gpx is not None:
                self.field_names.append('wall_stress_xz_var')
            if gpy is not None:
                self.field_names.append('wall_stress_yz_var')
            if gpz:
                self.field_names.append('pressure_var')
            if self.is_anisotropic:
                self.field_names += ['stress_xx', 'stress_yy']
            if gpxx is not None:
                self.field_names.append('stress_xx_var')
            if gpyy is not None:
                self.field_names.append('stress_yy_var')

            self.file.register_field_collection(self._fc, field_names=self.field_names)

            # We open the solution file and close it immediately
            # The write method will re-open the file in 'append' mode
            self.file.close()
            self.topofile.close()

    # ---------------------------
    # Constructors
    # ---------------------------

    @staticmethod
    def _get_mandatory_input(input_dict):

        # Mandatory inputs
        options = input_dict['options']
        grid = input_dict['grid']
        numerics = input_dict['numerics']
        prop = input_dict['properties']
        geo = input_dict['geometry']

        return options, grid, numerics, prop, geo

    @staticmethod
    def _get_optional_input(input_dict):

        # Optional inputs
        gp = input_dict.get('gp', None)
        md = input_dict.get('md', None)
        db = input_dict.get('db', None)

        # Initialize database
        if db is not None:
            if md is None:
                prop = input_dict['properties']
                geo = input_dict['geometry']
                MD = Mock(prop, geo, gp)
            else:
                if md['system'] == 'lj':
                    MD = LennardJones(md)
                elif md['system'] == 'mol':
                    MD = GoldAlkane(md)

            derived_exprs = gp.get('derived_features', []) if gp else []
            database = Database(MD, db,
                                num_derived_features=len(derived_exprs),
                                derived_expressions=derived_exprs)
        else:
            database = None

        return {'gp': gp,
                'database': database,
                'extra_field': None}

    @classmethod
    def from_yaml(cls: Type[Self], fname: str) -> Self:
        """
        Create a Problem instance from a YAML file.

        Parameters
        ----------
        fname : str
            Path to YAML configuration file.

        Returns
        -------
        Problem
            Instantiated `Problem` object.
        """
        logger.info(f"Reading input file: {fname}")
        with open(fname, "r") as ymlfile:
            input_dict = read_yaml_input(ymlfile)

        return cls._from_dict(input_dict)

    @classmethod
    def from_string(cls: Type[Self], ymlstring: str) -> Self:
        """
        Create a Problem instance from a YAML string.

        Parameters
        ----------
        ymlstring : str
            YAML content as a string.

        Returns
        -------
        Problem
            Instantiated `Problem` object.
        """
        with io.StringIO(ymlstring) as ymlfile:
            input_dict = read_yaml_input(ymlfile)

        return cls._from_dict(input_dict)

    @classmethod
    def _from_dict(cls: Type[Self], input_dict: dict) -> Self:
        """
        Create a Problem instance from a sanitized input dictionary.

        Parameters
        ----------
        input_dict : dict
            Sanitized input dictionary

        Returns
        -------
        Problem
            Instantiated `Problem` object.
        """
        return cls(*cls._get_mandatory_input(input_dict),
                   **cls._get_optional_input(input_dict))

    # ---------------------------
    # Convenience properties (field accessors)
    # ---------------------------

    @property
    def q(self) -> npt.NDArray[np.floating]:
        """Full density field"""
        return self.__field.p

    @property
    def q_has_nan(self) -> bool:
        """Check for NaNs in the solution field."""
        return np.any(np.isnan(self.q))

    @property
    def q_has_negative_density(self) -> bool:
        """Check for negative densities in the solution field."""
        return np.any(self.q[0] < 0.)

    @property
    def q_is_valid(self) -> bool:
        """Validity flag for the solution field."""
        return ~self.q_has_nan and ~self.q_has_negative_density

    @property
    def mass(self) -> np.floating:
        """Total mass integrated over domain (scalar)."""
        return np.sum(self.__field.p[0] * self.topo.h * self.grid['dx'] * self.grid['dy'])

    @property
    def kinetic_energy(self) -> np.floating:
        """Total kinetic energy (scalar)."""
        return np.sum((self.__field.p[1]**2 + self.__field.p[2]**2) / self.__field.p[0] / 2.)

    @property
    def v_max(self) -> np.floating:
        """Maximum speed in the domain (scalar)."""
        return np.sqrt((self.__field.p[1]**2 + self.__field.p[2]**2) / self.__field.p[0]).max()

    @property
    def is_anisotropic(self) -> bool:
        """True if the lateral normal stresses have their own GP models."""
        return self.lateral_stress_xx.is_gp_model or self.lateral_stress_yy.is_gp_model

    @property
    def v_sound(self) -> np.floating:
        """Sound speed, from the stress in the momentum flux (lateral if anisotropic)."""
        if self.is_anisotropic:
            return max(model.v_sound for model in (self.lateral_stress_xx, self.lateral_stress_yy)
                       if model.is_gp_model)
        return self.pressure.v_sound

    @property
    def _gp_models(self) -> dict:
        """Active GP models by the name of their output."""
        models = {'zz': self.pressure, 'xz': self.wall_stress_xz, 'yz': self.wall_stress_yz}
        models.update({model.name: model for model in (self.lateral_stress_xx, self.lateral_stress_yy)})
        return {name: model for name, model in models.items() if model.is_gp_model}

    @property
    def _pressure_parts(self) -> dict:
        """Pressure parts of the stress for the source term.

        Empty (viscous stresses only) if isotropic.
        """
        if not self.is_anisotropic:
            return {}
        return {'pressure': np.stack([self.lateral_stress_xx.stress, self.lateral_stress_yy.stress]),
                'pressure_wall': self.pressure.pressure}

    @property
    def dt_crit(self) -> np.floating:
        """Critical timestep determined by grid spacing and sound speed."""
        return min(self.grid["dx"], self.grid["dy"]) / (self.v_max + self.v_sound)

    @property
    def cfl(self) -> np.floating:
        """Current CFL number."""
        return self.dt / self.dt_crit

    @property
    def converged(self) -> bool:
        """Return True if residuals in the buffer are below tolerance."""
        return not above_tolerance(self.residual_buffer, self.tol, num=5)

    # ---------------------------
    # Simulation run utilities
    # ---------------------------

    def run(self,
            keep_open: bool = False) -> None:
        """
        Run the time-stepping loop until convergence, maximum iterations,
        or until a termination signal is received.

        Parameters
        ----------
        keep_open : bool, optional
            If True, keeps files open after run for following runs to be
            written in the same files, by default False.
        """
        if self.step is None:
            try:
                self._pre_run()
            except PendingMDRuns:
                # The MD runs of the initial database run as separate jobs (db.parallel). Nothing is
                # simulated yet, the next start writes into a new output directory.
                self._remove_output_directory()
                raise

        self._stop = False

        self.history = {
            "step": [],
            "time": [],
            "ekin": [],
            "residual": [],
            "vsound": []
        }

        if not self.options['silent']:
            logger.info(61 * '-')
            logger.info(f"{'Step':6s} {'Timestep':10s} {'Time':10s} {'CFL':10s} {'Residual':10s}")
            logger.info(61 * '-')
            self.write()

        # Run
        self._tic = datetime.now()
        while not self.converged and self.step < self.max_it and not self._stop:
            self.update()

            if self.step % self.options['write_freq'] == 0 and not self.options['silent']:
                self.write()

            handle_signals(self._receive_signal)

        if not keep_open:
            self._post_run()

    def _pre_run(self) -> None:
        """Initialize time-stepping and GP models.

        Has to be called before the first call to :meth:`update`.
        """

        self.pressure.init_database(self.grid['dim'])
        self.wall_stress_xz.init_database(self.grid['dim'])
        self.wall_stress_yz.init_database(self.grid['dim'])

        self.pressure.init()
        self.wall_stress_xz.init()
        self.wall_stress_yz.init()
        self.lateral_stress_xx.init()
        self.lateral_stress_yy.init()

        # The lateral stresses follow the pressure in isotropic models
        self.lateral_stress_xx.update(residuals=None)
        self.lateral_stress_yy.update(residuals=None)

        if not self.options['silent']:
            for model in self._gp_models.values():
                model.save_state()

        # Numerics
        self.step = 0
        self.simtime = 0.
        self.residual = 1.
        self.residual_buffer = deque([self.residual, ], maxlen=100)

        if self.numerics["adaptive"]:
            self.dt = self.numerics["CFL"] * self.dt_crit
        else:
            self.dt = self.numerics['dt']

        self.tol = self.numerics['tol']
        self.max_it = self.numerics['max_it']

    def _remove_output_directory(self) -> None:
        """Remove the output directory of a run that stopped before the first step."""
        if self.options['silent'] or self.outdir is None or self._database is None:
            return

        # Never remove the prepared MD runs
        outdir = os.path.abspath(self.outdir)
        training_path = os.path.abspath(self._database.training_path)
        if os.path.commonpath([outdir, training_path]) == outdir:
            logger.info("Keep output directory %s, it contains the training data.", self.outdir)
            return

        remove_output_directory(self.outdir, created=self._outdir_created)
        logger.info("Removed output directory %s (no simulation run yet).", self.outdir)

        self._database.output_path = None
        self.outdir = None

    def _receive_signal(self, signum, frame) -> None:
        """
        Signal handler: set the `_stop` flag on termination signals.
        """
        signals = get_termination_signals()
        if signum in signals:
            self._stop = True

    def _post_run(self) -> None:
        """
        Finalize run: write history, print timing and GP timing info.
        """

        walltime = datetime.now() - self._tic

        if self.step % self.options['write_freq'] != 0 and not self.options['silent']:
            self.write()

        speed = self.step / walltime.total_seconds()

        # Print runtime
        logger.info(33 * '=')
        logger.info("Total walltime   : %s", str(walltime).split('.')[0])
        logger.info("(%0.2f steps/s)", speed)

        for name, model in self._gp_models.items():
            logger.info(" - GP train (%s) : %s", name, str(model.cumtime_train).split('.')[0])
            logger.info(" - GP infer (%s) : %s", name, str(model.cumtime_infer).split('.')[0])

        logger.info(33 * '=')

        if not self.options['silent']:
            for name, model in self._gp_models.items():
                with open(os.path.join(self.outdir, f'gp_{name}.txt'), 'w') as f:
                    print(model.gp, file=f)

    # ---------------------------
    # Single time step (update)
    # ---------------------------

    def update(self) -> None:
        """
        Performs a single time step using the MacCormack [1]_ predictor corrector scheme.

        References
        ----------
        .. [1] MacCormack, R. W. (2003).
               The effect of viscosity in hypervelocity impact cratering
               Journal of Spacecraft and Rockets (reprint)
               https://doi.org/10.2514/2.6901
        """

        switch = (self.step % 2 == 0) * 2 - 1 if self.numerics["MC_order"] == 0 else self.numerics["MC_order"]
        directions = [[-1, 1], [1, -1]][(switch + 1) // 2]

        dx = self.grid["dx"]
        dy = self.grid["dy"]
        dt = self.dt

        q0 = self.__field.p.copy()

        # Without active learning, compute variance only before writing
        one_step_before_output = (self.step + 1) % self.options['write_freq'] == 0

        for i, d in enumerate(directions):

            # update surrogates / constitutive models (predictor on first pass)
            self.pressure.update(residuals=self.residual_buffer,
                                 predictor=i == 0,
                                 compute_var=one_step_before_output)

            self.wall_stress_xz.update(residuals=self.residual_buffer,
                                       predictor=i == 0,
                                       compute_var=one_step_before_output)

            self.wall_stress_yz.update(residuals=self.residual_buffer,
                                       predictor=i == 0,
                                       compute_var=one_step_before_output)

            # after the pressure, which they follow in isotropic models
            for model in (self.lateral_stress_xx, self.lateral_stress_yy):
                model.update(residuals=self.residual_buffer,
                             predictor=i == 0,
                             compute_var=one_step_before_output)

            self.bulk_stress.update()

            # fluxes (lateral normal stresses) and source terms (wall stresses)
            fX, fY = predictor_corrector(
                self.__field.p,
                self.lateral_stress_xx.stress,
                self.bulk_stress.stress,
                d,
                p_yy=self.lateral_stress_yy.stress,
            )

            src = source(
                self.__field.p,
                self.topo.full,
                self.bulk_stress.stress,
                self.wall_stress_xz.lower + self.wall_stress_yz.lower,
                self.wall_stress_xz.upper + self.wall_stress_yz.upper,
                **self._pressure_parts,
            )

            self.__field.p[...] = self.__field.p - dt * (fX / dx + fY / dy - src)

            self._communicate_ghost_buffers()

        # second-order temporal averaging
        self.__field.p[...] = (self.__field.p + q0) / 2.0

        if self.q_is_valid:
            self.topo.update()
            self._post_update()
        else:
            self._finalize(q0)

    def _post_update(self) -> None:
        """
        Operations executed after each timestep: ghost cell comms, residual
        update, time advance, and adaptive dt update if enabled.
        """
        self._communicate_ghost_buffers()

        self.residual = abs(self.kinetic_energy - self.kinetic_energy_old) / self.kinetic_energy_old / self.cfl
        self.residual_buffer.append(float(self.residual))
        self.kinetic_energy_old = deepcopy(self.kinetic_energy)

        self.step += 1
        self.simtime += self.dt

        if self.numerics["adaptive"]:
            self.dt = self.numerics["CFL"] * self.dt_crit

    def _finalize(self, q0: npt.NDArray) -> None:
        """
        Reset the solution field to the one of the old time step and update stresses.
        Sets the _stop flag to abort the simulation run.

        Parameters
        ----------
        q0 : np.ndarray
            Solution field
        """
        if self.q_has_nan:
            logger.warning('NaN detected.')
        elif self.q_has_negative_density:
            logger.warning('Negative density detected.')

        self.__field.p[...] = q0
        self.pressure.update(self.residual_buffer, predictor=False, compute_var=True)
        self.wall_stress_xz.update(self.residual_buffer, predictor=False, compute_var=True)
        self.wall_stress_yz.update(self.residual_buffer, predictor=False, compute_var=True)
        self.lateral_stress_xx.update(self.residual_buffer, predictor=False, compute_var=True)
        self.lateral_stress_yy.update(self.residual_buffer, predictor=False, compute_var=True)
        self.bulk_stress.update()

        logger.info('Writing previous step and aborting simulation.')
        self._stop = True

    # ---------------------------
    # I/O and state writing
    # ---------------------------

    def _save_scalars(self):
        self.history["step"].append(self.step)
        self.history["time"].append(self.simtime)
        self.history["ekin"].append(self.kinetic_energy)
        self.history["residual"].append(self.residual)
        self.history["vsound"].append(self.v_sound)

    def write(self, scalars: bool = True, fields: bool = True) -> None:
        """
        Write scalars, fields and hyperparameters to disk as configured.
        """
        if scalars:
            logger.info(f"{self.step:<6d} {self.dt:.4e} {self.simtime:.4e} {self.cfl:.4e} {self.residual:.4e}")
            self._save_scalars()
            history_to_csv(os.path.join(self.outdir, 'history.csv'), self.history)

            for name, model in self._gp_models.items():
                model.save_state()
                history_to_csv(os.path.join(self.outdir, f'gp_{name}.csv'), model.history)

        if fields:
            self.file = FileIONetCDF(self.filename, open_mode='append')
            self.file.register_field_collection(self._fc, field_names=self.field_names)
            self.file.append_frame().write()
            self.file.close()

        if self.prop['elastic']['enabled']:
            self.topofile = FileIONetCDF(self.topofilename, open_mode='append')
            self.topofile.register_field_collection(self._fc, field_names=['topography'])
            self.topofile.append_frame().write()
            self.topofile.close()

    # ---------------------------
    # Initialization and update helpers
    # ---------------------------

    def _select_gp_config(self, gp):
        """
        Select active GP models
        """
        if gp is not None:
            derived = gp.get('derived_features', [])

            if self.grid['dim'] == 1:
                gpz = gp.get('press')
                gpx = gp.get('shear')
                gpy = None
                gpxx = gp.get('lateral')
                gpyy = None
            elif self.grid['dim'] == 2:
                gpz = gp.get('press')
                gpx = gp.get('shear')
                gpy = gp.get('shear')
                gpxx = gp.get('lateral')
                separate = gpxx is not None and gpxx['components'] == 'separate'
                gpyy = deepcopy(gpxx) if separate else None

            # Inject top-level derived_features into each model sub-dict.
            for sub in [gpx, gpy, gpz, gpxx, gpyy]:
                if sub is not None:
                    sub['derived_features'] = derived
        else:
            gpx, gpy, gpz, gpxx, gpyy = None, None, None, None, None

        return gpx, gpy, gpz, gpxx, gpyy

    def _initialize(self, rho0: float, U: float, V: float) -> None:
        """
        Initialize solution field with given base density and mean velocities.
        """
        self.__field.p[0] = rho0
        self.__field.p[1] = rho0 * U / 2.0
        self.__field.p[2] = rho0 * V / 2.0

        self.kinetic_energy_old = deepcopy(self.kinetic_energy)

    # ---------------------------
    # Ghost cell handling
    # ---------------------------

    def _communicate_ghost_buffers(self) -> None:
        """
        Update ghost-cell values according to boundary conditions stored in
        `self.grid`. This mutates the solution field `self.__field.p`.
        """
        # x0 (left)
        if np.all(self.grid["bc_xW_P"]):
            self.__field.p[:, 0, :] = self.__field.p[:, -2, :].copy()
        else:
            self.__field.p[self.grid["bc_xW_D"], :1, :] = self._get_ghost_cell_values("D", axis=0, direction=-1)
            self.__field.p[self.grid["bc_xW_N"], :1, :] = self._get_ghost_cell_values("N", axis=0, direction=-1)

        # x1 (right)
        if np.all(self.grid["bc_xE_P"]):
            self.__field.p[:, -1, :] = self.__field.p[:, 1, :].copy()
        else:
            self.__field.p[self.grid["bc_xE_D"], -1:, :] = self._get_ghost_cell_values("D", axis=0, direction=1)
            self.__field.p[self.grid["bc_xE_N"], -1:, :] = self._get_ghost_cell_values("N", axis=0, direction=1)

        # y0 (bottom)
        if np.all(self.grid["bc_yS_P"]):
            self.__field.p[:, :, 0] = self.__field.p[:, :, -2].copy()
        else:
            self.__field.p[self.grid["bc_yS_D"], :, :1] = self._get_ghost_cell_values("D", axis=1, direction=-1)
            self.__field.p[self.grid["bc_yS_N"], :, :1] = self._get_ghost_cell_values("N", axis=1, direction=-1)

        # y1 (top)
        if np.all(self.grid["bc_yN_P"]):
            self.__field.p[:, :, -1] = self.__field.p[:, :, 1].copy()
        else:
            self.__field.p[self.grid["bc_yN_D"], :, -1:] = self._get_ghost_cell_values("D", axis=1, direction=1)
            self.__field.p[self.grid["bc_yN_N"], :, -1:] = self._get_ghost_cell_values("N", axis=1, direction=1)

    def _get_ghost_cell_values(self,
                               bc_type: str,
                               axis: int,
                               direction: int,
                               num_ghost: int = 1) -> npt.NDArray[np.floating]:
        """
        Computes ghost cell values for Dirichlet ('D') or Neumann ('N') boundary
        conditions.

        Parameters
        ----------
        bc_type : str
            'D' for Dirichlet or 'N' for Neumann.
        axis : int
            0 for x-axis, 1 for y-axis.
        direction : int
            Upstream (<0) or downstream (>0) direction.
        num_ghost : int
            Number of ghost cells (<= 2 supported).

        Returns
        -------
        Array
            Ghost cell values extracted/computed for the selected mask.
        """
        assert bc_type in ["D", "N"]

        if axis == 0:  # x-axis
            if direction > 0:  # downstream
                mask = self.grid[f"bc_xE_{bc_type}"]
                q_target = self.grid["bc_xE_D_val"]
                q_adj = self.__field.p[mask, -(num_ghost + num_ghost): -num_ghost, :]
            else:  # upstream
                mask = self.grid[f"bc_xW_{bc_type}"]
                q_target = self.grid["bc_xW_D_val"]
                q_adj = self.__field.p[mask, num_ghost: num_ghost + num_ghost, :]

        elif axis == 1:  # y-axis
            if direction > 0:  # downstream
                mask = self.grid[f"bc_yN_{bc_type}"]
                q_target = self.grid["bc_yN_D_val"]
                q_adj = self.__field.p[mask, :, -(num_ghost + num_ghost): -num_ghost]
            else:  # upstream
                mask = self.grid[f"bc_yS_{bc_type}"]
                q_target = self.grid["bc_yS_D_val"]
                q_adj = self.__field.p[mask, :, num_ghost: num_ghost + num_ghost]
        else:
            raise RuntimeError("axis must be either 0 (x) or 1 (y)")

        a1 = 0.5
        a2 = 0.0
        q1 = q_adj
        q2 = 0.0

        if bc_type == "D":
            Q = (q_target - a1 * q1 + a2 * q2) / (a1 - a2)
        else:
            Q = ((1.0 - a1) * q1 + a2 * q2) / (a1 - a2)

        return Q

    # ---------------------------
    # Plotting and animations
    # ---------------------------
    def plot(self, ax=None) -> None:
        """Plot a snapshot of the solution and the current stress state.

        Parameters
        ----------
        ax : matplotlib.pyplot.axis, optional
            An axis to plot into, if None or wrong shape a new axis is created
        """

        if self.grid['dim'] == 1:
            if ax is not None and ax.shape != (2, 3):
                ax = None

            _plot_sol_from_field_1d(self.q,
                                    self.pressure.pressure,
                                    self.wall_stress_xz.lower[4],
                                    self.wall_stress_xz.upper[4],
                                    var_press=self.pressure.variance
                                    if self.pressure.is_gp_model
                                    else None,
                                    var_shear=self.wall_stress_xz.variance
                                    if self.wall_stress_xz.is_gp_model
                                    else None,
                                    var_tol_press=self.pressure.variance_tol
                                    if self.pressure.is_gp_model and self.pressure.use_active_learning
                                    else None,
                                    var_tol_shear=self.wall_stress_xz.variance_tol
                                    if self.wall_stress_xz.is_gp_model and self.wall_stress_xz.use_active_learning
                                    else None,
                                    ax=ax,
                                    stress_xx=self.lateral_stress_xx.stress
                                    if self.is_anisotropic
                                    else None,
                                    var_stress_xx=self.lateral_stress_xx.variance
                                    if self.lateral_stress_xx.is_gp_model
                                    else None)

        elif self.grid['dim'] == 2:
            if ax is not None and ax.shape != (3, 3):
                ax = None

            # TODO: plots for GPs
            _plot_sol_from_field_2d(self.q,
                                    self.pressure.pressure,
                                    self.wall_stress_xz.lower[4],
                                    self.wall_stress_xz.upper[4],
                                    self.wall_stress_yz.lower[3],
                                    self.wall_stress_yz.upper[3],
                                    var_press=None,
                                    var_shear_xz=None,
                                    var_shear_yz=None,
                                    ax=ax)

    def plot_topo(self,
                  show_defo=False,
                  show_pressure=False) -> None:
        """Plot the gap topography, optionally in deformed state and with pressure profile.

        Parameters
        ----------
        show_defo: bool
            Flag for showing deformation, default is False
        show_pressure: bool
            Flag for showing pressure, default is False
        """

        if self.grid['dim'] == 1:
            _plot_height_1d_from_field(self.topo.full,
                                       self.pressure.pressure,
                                       show_defo=show_defo,
                                       show_pressure=show_pressure)
        elif self.grid['dim'] == 2:
            # TODO: show defo in 2D
            _plot_height_2d_from_field(self.topo.full)

    def animate(self,
                save: bool = False,
                seconds: float = 10.0
                ) -> None:
        """Create an animation of the solution time series.

        Checks if simulation has run already and if output has been generated.
        For 1D elastic simulations, height and deformation are included.

        Parameters
        ----------
        save: bool, optional
            Whether to save the animation as an .mp4 file, by default False.
        seconds: float, optional
            Duration of the animation in seconds (if saved), by default 10.0
        """
        if not getattr(self, "step", 0) > 0:
            raise RuntimeError("Cannot animate before running the simulation.")

        if self.options['silent']:
            raise RuntimeError("Cannot animate in silent mode.")

        filename_sol = os.path.join(self.outdir, 'sol.nc')
        filename_topo = os.path.join(self.outdir, 'topo.nc')

        if self.grid['Ny'] == 1:
            if self.has_gp_model:
                return animate_1d_gp(filename_sol,
                                     seconds=seconds,
                                     save=save)
            else:
                return animate_1d(filename_sol,
                                  filename_topo,
                                  seconds=seconds,
                                  save=save)

        else:
            return animate_2d(filename_sol,
                              seconds=seconds,
                              save=save)
