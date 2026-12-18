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
from collections import deque
from datetime import datetime
from muGrid import FileIONetCDF
from .parallel import DomainDecomposition, MPI

from typing import Self, Type
import numpy.typing as npt

from . import __version__, implicit_output, implicit_setup
from .db import Database
from .topography import Topography
from .io import read_yaml_input, write_yaml, create_output_directory, history_to_csv
from .analysis import compute_metrics, print_metrics, create_overview_plot
from .utils import handle_signals, get_termination_signals, above_tolerance
from .models import WallStress, BulkStress, Pressure, LateralStress, Energy
from .models.kernels import copy_kernel_files
from .md import Mock, LennardJones, GoldAlkane
from .viz.plotting import _plot_height_1d_from_field, _plot_height_2d_from_field
from .viz.plotting import _plot_sol_from_field_1d, _plot_sol_from_field_2d
from .viz.animations import animate_1d, animate_1d_gp, animate_2d
from .viz.utils import tolerance_per_frame
from .logging import get_logger

# Configure module logger writing to log.run via centralized helper
logger = get_logger("gapflow.run")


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
                 fem_config: dict,
                 energy_spec: dict,
                 gp: dict | None = None,
                 database: Database | None = None,
                 extra_field: npt.NDArray | None = None,
                 force_balance: dict | None = None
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
        fem_config : dict
            FEM solver settings (YAML section `implicit_solver`).
        energy_spec : dict
            Energy equation settings.
        gp : dict or None
            Parameters controlling the GP surrogate models.
        database : GaPFlow.db.Database or None
            A database object, handling the GP training data with an attached MD runner.
        extra_field: numpy.ndarray or None
            An additional field, whose entries can be used as GP features
            (besides the solution itself and the topography).
        force_balance : dict or None
            Force balance / load control settings. Contains 'force', 'pressure',
            and 'init_dry_contact' sub-dict.
        """

        if database is not None:
            if not database.has_mock_md:
                prop['shear'] = 0.
                prop['bulk'] = 0.

        self.options = options
        self.grid = grid
        self.numerics = numerics
        self.geo = geo
        self.prop = prop
        self.fem_config = fem_config
        self.energy_spec = energy_spec
        self.force_balance = force_balance

        # Callback functions called after each time step
        self._callbacks = []
        self._running = False  # only used by `is_running`

        # Initialize domain decomposition and field collection
        self.decomp = DomainDecomposition.from_grid(grid, numerics)
        self.fc = self.decomp.fc
        grid['dx'], grid['dy'] = self.decomp.dx, self.decomp.dy

        # Initialize solver. `solver` is the explicit or the implicit one, `fem_solver` only the implicit one
        self.fem_solver = None
        self.load_control = None
        if self.numerics['solver'] == 'explicit':
            from .solver_explicit.solver_explicit import ExplicitSolver
            self.solver = ExplicitSolver(self)
        elif self.numerics['solver'] == 'fem':
            from .solver_implicit.solver import FEMSolver
            self.solver = self.fem_solver = FEMSolver(self.decomp, self.fem_config)
            implicit_setup.add_equations(self, gp)

        # Solution field, one row per entry of `solution_keys`
        variables = self.fem_solver.variables if self.fem_solver is not None else ['jx', 'jy']
        self.solution_keys = ['rho'] + [name for name in variables if name != 'p']
        self.step = None
        self.simtime = 0.
        self.__field = self.fc.real_field('solution', (len(self.solution_keys),))
        self._initialize()

        # Initialize extra field (only allocate if extra data is actually present).
        if database is not None:
            num_extra_features = database.num_extra_features
        elif extra_field is not None:
            num_extra_features = extra_field.shape[0]
        else:
            num_extra_features = 0

        extra = self.fc.real_field('extra', (num_extra_features,))
        if extra_field is not None:
            extra.pg[:] = extra_field

        # Forward declaration of cross-dependent fields
        # Populate x, y fields with actual coordinates from domain decomposition
        x_field = self.fc.real_field('x')
        x_field.pg[:] = self.decomp.xx
        y_field = self.fc.real_field('y')
        y_field.pg[:] = self.decomp.yy
        self.fc.real_field('pressure')
        self.fc.real_field('topography', components=(4,))

        # Initialize stress and topography models
        self.has_gp_model = gp is not None
        gpx, gpy, gpz, gpxx, gpyy = self._select_gp_config(gp)
        self.pressure = Pressure(self.fc, prop, geo, data=database, gp=gpz)
        self.lateral_stress_xx = LateralStress(self.fc, prop, geo, direction='x', data=database, gp=gpxx)
        # yy follows the GP for the mean lateral stress, otherwise its own GP or the pressure
        follow = self.lateral_stress_xx if gpxx is not None and gpxx['components'] == 'mean' else None
        self.lateral_stress_yy = LateralStress(self.fc, prop, geo, direction='y', data=database, gp=gpyy,
                                               follow=follow)
        self.bulk_stress = BulkStress(self.fc, prop, geo, data=None, gp=None)
        self.wall_stress_xz = WallStress(self.fc, prop, geo, direction='x', data=database, gp=gpx)
        self.wall_stress_yz = WallStress(self.fc, prop, geo, direction='y', data=database, gp=gpy)
        for model in (self.pressure, self.wall_stress_xz, self.wall_stress_yz,
                      self.lateral_stress_xx, self.lateral_stress_yy):
            model.clock = lambda: self.simtime
        self.topo = Topography(self.fc, self.grid, geo, prop, decomp=self.decomp,
                               force_balance=force_balance, solver=self.numerics['solver'])

        if self.numerics['solver'] == 'fem':
            implicit_setup.add_fields(self)
            implicit_setup.add_models(self)
            implicit_setup.set_conditions(self)
            implicit_setup.add_callbacks(self)
            self.load_control = implicit_setup.add_force_balance(self)

        self.bEnergy = (self.numerics['solver'] == 'fem' and self.fem_config['equations']['energy'])
        if self.bEnergy:
            self.energy = Energy(self.fc, energy_spec, grid)
            self.energy.initialize()

        # I/O
        self._gp_config = gp
        self._database = database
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
        self._init_output()

    def _init_output(self) -> None:
        """Create the output directory with log files, config.yml, topo.nc and sol.nc, as configured."""
        # Create output directory if saving data or plots
        if self.options['save_output'] or self.options['output_plots']:
            self.outdir = create_output_directory(self.options['output'], self.options['use_tstamp'])

        # Data files only when save_output is enabled
        if self.options['save_output']:
            self.filename = os.path.join(self.outdir, 'sol.nc')
            self.topofilename = os.path.join(self.outdir, 'topo.nc')

            # Reconfigure module loggers to write into the simulation output directory
            # so all components write into the same outdir logfile(s).
            get_logger("gapflow.run", outdir=self.outdir, force=True)

            database = self._database
            if database is not None:
                # Set training path inside output path, kept for a new run
                if self.step is None:
                    database.set_training_path(os.path.join(self.outdir, 'train'),
                                               check_temporary=True)

                database.output_path = self.outdir
                self.options['output'] = self.outdir

                get_logger("gapflow.gp", outdir=self.outdir, force=True)
                get_logger("gapflow.md", outdir=self.outdir, force=True)

            # Reconstruct dict
            full_dict = {}
            full_dict.update(version=__version__)

            for k, v in zip(['options', 'grid', 'numerics', 'geo', 'prop'],
                            [self.options, self.grid, self.numerics, self.geo, self.prop]):
                full_dict[k] = v

            if database is not None:
                # Kernel files are copied to the output directory, config.yml refers to the copies
                full_dict['gp'] = copy_kernel_files(self._gp_config, self.outdir)
                full_dict['db'] = database.config
                full_dict['md'] = database.md_config

            write_yaml(full_dict, os.path.join(self.outdir, 'config.yml'))

            # Write gap height and gradients
            self.topofile = FileIONetCDF(self.topofilename, open_mode='overwrite')
            self.topofile.register_field_collection(self.fc, field_names=['topography'])
            self.topofile.append_frame().write()

            # Solution fields
            self.file = FileIONetCDF(self.filename, open_mode='overwrite')
            self.file.register_field_collection(self.fc, field_names=self.field_names)

            # We open the solution file and close it immediately
            # The write method will re-open the file in 'append' mode
            self.file.close()
            self.topofile.close()

            # Energy and temperature fields
            if self.bEnergy:
                self.file.register_field_collection(self.fc, field_names=['total_energy', 'temperature'])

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
        fem_config = input_dict['fem_solver']
        energy_spec = input_dict['energy_spec']

        return options, grid, numerics, prop, geo, fem_config, energy_spec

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
                'extra_field': None,
                'force_balance': input_dict.get('force_balance', None)}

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
        with open(fname, "r", encoding="utf-8") as ymlfile:
            yaml_dir = os.path.dirname(os.path.abspath(fname))
            input_dict = read_yaml_input(ymlfile)

        return cls._from_dict(input_dict, dir=yaml_dir)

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

        return cls._from_dict(input_dict, dir=os.getcwd())

    @classmethod
    def _from_dict(cls: Type[Self], input_dict: dict, dir: str = os.getcwd()) -> Self:
        """
        Create a Problem instance from a sanitized input dictionary.

        Parameters
        ----------
        input_dict : dict
            Sanitized input dictionary.
        dir : str
            Directory of the input YAML file or cwd, used for resolving relative paths.

        Returns
        -------
        Problem
            Instantiated `Problem` object.
        """

        # If geometry type is from_file, set basepath to dir of YAML/cwd
        if input_dict['geometry']['type'] == 'from_file':
            input_dict['geometry']['basepath'] = dir

        # Init with dry contact done before main because input dicts changes
        force_balance = input_dict.get('force_balance') or {}
        init_dry_contact = force_balance.get('init_dry_contact') or {}

        if init_dry_contact.get('enabled'):
            from .models.dry_contact import init_dry_contact
            input_dict = init_dry_contact(input_dict, dir)

        return cls(*cls._get_mandatory_input(input_dict),
                   **cls._get_optional_input(input_dict))

    # ---------------------------
    # Convenience properties (field accessors)
    # ---------------------------

    @property
    def q(self) -> npt.NDArray[np.floating]:
        """Full density field"""
        return self.__field.pg

    @q.setter
    def q(self, sol_field: npt.NDArray[np.floating]) -> None:
        self.__field.pg[:] = sol_field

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
        """Total mass integrated over domain (scalar), globally reduced across MPI ranks."""
        local_mass = np.sum(self.__field.pg[0] * self.topo.h * self.grid['dx'] * self.grid['dy'])
        return self.decomp.comm.allreduce(local_mass, op=MPI.SUM)

    @property
    def kinetic_energy(self) -> np.floating:
        """Total kinetic energy (scalar), globally reduced across MPI ranks.
        0 if the solution field has no jx/jy rows (e.g. Reynolds mode)."""
        if 'jx' not in self.solution_keys:
            return np.float64(0.)
        local_ekin = np.sum((self.__field.pg[1]**2 + self.__field.pg[2]**2) / self.__field.pg[0] / 2.)
        return self.decomp.comm.allreduce(local_ekin, op=MPI.SUM)

    @property
    def v_max(self) -> np.floating:
        """Maximum speed in the domain (scalar), globally reduced across MPI ranks.
        0 if the solution field has no jx/jy rows (e.g. Reynolds mode)."""
        if 'jx' not in self.solution_keys:
            return np.float64(0.)
        local_vmax = np.sqrt((self.__field.pg[1]**2 + self.__field.pg[2]**2) / self.__field.pg[0]).max()
        return self.decomp.comm.allreduce(local_vmax, op=MPI.MAX)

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
            If True, skips the final output (last step, overview plot, timing) because another
            run follows, by default False.
        """
        self._start_run()
        while not self._is_finished:
            self.make_timestep()

        if not keep_open:
            self._post_run()

    def is_running(self) -> bool:
        """
        Condition of an own time loop, with the same steps and output as :meth:`run`.

        The first call starts the run (initialization, callbacks and output for the initial state), the last one writes
        the final output. Use it only as loop condition.

        Examples
        --------
            >>> while problem.is_running():
            ...     problem.make_timestep()

        Returns
        -------
        bool
            False if converged, at the maximum number of steps, or after a termination signal.
        """
        if not self._running:
            self._start_run()
        self._running = not self._is_finished
        if not self._running:
            self._post_run()
        return self._running

    def make_timestep(self) -> None:
        """
        One time step with callbacks, and status and output every `write_freq` steps, see :meth:`is_running`.
        """
        self.update()

        if self.step % self.options['write_freq'] == 0:
            self._print_status()
            if self.options['save_output']:
                self.write()

        handle_signals(self._receive_signal)

    def prepare_new_run(self, output: str | None = None) -> None:
        """
        Continue from the current state, e.g. a steady state, as a new simulation with its own output.

        Step and time start at 0, with a new history and new output files. The solution, gap height, models, boundary
        conditions, callbacks and the GP models with their training data are kept. Change the input with
        :meth:`set_input` before, then config.yml contains the new values.

        Parameters
        ----------
        output : str, optional
            Output directory of the new run, as `output` in the YAML section `options`. Mandatory if the problem
            writes output (`save_output` or `output_plots`).
        """
        if self.step is None:
            raise RuntimeError("prepare_new_run continues a previous run, there is none yet")
        if output is None and (self.options['save_output'] or self.options['output_plots']):
            raise ValueError("prepare_new_run needs the output directory of the new run")

        if output is not None:
            self.options['output'] = output
        self._init_output()

        self.step = 0
        self.simtime = 0.
        self._running = False
        self._init_convergence()
        if self.fem_solver is not None:
            self.fem_solver.reset_time()
        for model in self._gp_models.values():
            model.reset_history()

    @property
    def _is_finished(self) -> bool:
        return self.converged or self.step >= self.numerics['max_it'] or self._stop

    def _start_run(self) -> None:
        """Initialization before the first run, callbacks and output for the initial state."""
        if self.step is None:
            self._pre_run()

        self._stop = False
        self._running = False

        self.history = {}

        # Call callbacks once before the main loop to capture initial state (t=0)
        for callback in self._callbacks:
            callback()

        self._print_status_header()

        self._tic = datetime.now()

    def _init_convergence(self) -> None:
        self.residual = 1.
        self.residual_buffer = deque([self.residual, ], maxlen=100)
        self.tol = self.numerics['tol']
        self.max_it = self.numerics['max_it']

    def _pre_run(self) -> None:
        """Initialize time-stepping and GP models.

        Has to be called before the first call to :meth:`update`.
        """
        self.step = 0
        self.dt = self.numerics['dt']
        self.simtime = 0.
        self._init_convergence()

        if self.fem_solver is not None:
            implicit_setup.init_gap_height(self)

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

        if self.options['save_output']:
            for model in self._gp_models.values():
                model.save_state()

        if self.fem_solver is not None:
            implicit_setup.init_gp(self)
            self.fem_solver.link()
            implicit_output.update_fields(self)
        else:
            self.solver.pre_run()

    def _receive_signal(self, signum, frame) -> None:
        """
        Signal handler: set the `_stop` flag on termination signals.
        """
        signals = get_termination_signals()
        if signum in signals:
            self._stop = True

    def _post_run(self) -> None:
        """
        Finalize run: print timing and GP timing info.
        """
        # Print metrics if requested
        if self.options.get('print_metrics', False):
            metrics = compute_metrics(self)
            print_metrics(metrics, MPI.COMM_WORLD)

        # Output overview plot if requested
        if self.options.get('output_plots', False):
            plot_path = os.path.join(self.outdir, 'overview.png')
            create_overview_plot(self, plot_path)

        walltime = datetime.now() - self._tic

        if self.step % self.options['write_freq'] != 0 and self.options['save_output']:
            self._print_status()
            self.write()

        speed = self.step / walltime.total_seconds()

        # Print runtime (only on rank 0)
        if self.decomp.rank == 0 and self.options['print_progress']:
            logger.info(33 * '=')
            logger.info("Total walltime   : %s", str(walltime).split('.')[0])
            logger.info("(%0.2f steps/s)", speed)

        for name, model in self._gp_models.items():
            logger.info(" - GP train (%s) : %s", name, str(model.cumtime_train).split('.')[0])
            logger.info(" - GP infer (%s) : %s", name, str(model.cumtime_infer).split('.')[0])

        logger.info(33 * '=')

        if self.options['save_output']:
            for name, model in self._gp_models.items():
                with open(os.path.join(self.outdir, f'gp_{name}.txt'), 'w') as f:
                    print(model.gp, file=f)

    # ---------------------------
    # Callbacks
    # ---------------------------

    def add_callback(self, fun) -> None:
        """Add a callback function to be called after initialization and after each time step.

        Parameters
        ----------
        fun : callable
            Function with no arguments.
        """
        self._callbacks.append(fun)

    def get_input(self, key: str):
        """Entry of the (checked) input, e.g. ``'geometry.U_bot'``, see :meth:`set_input`."""
        entries, name = self._input_entry(key)
        return entries[name]

    def set_input(self, key: str, value) -> None:
        """Change an entry of the input after loading.

        Wall velocities, body forces, slip length, the time step and the gap geometry can be changed at any time,
        material and solver parameters only before :meth:`run`. Grid and boundary conditions are fixed, and with the
        implicit solver also the flags that select equations.

        Parameters
        ----------
        key : str
            ``'<section>.<entry>'`` as in the YAML file with the sections ``geometry``, ``properties``,
            ``numerics`` and ``implicit_solver``, e.g. ``'geometry.U_bot'`` or ``'properties.elastic.E'``.
        value
            New value.
        """
        entries, name = self._input_entry(key)
        implicit = self.numerics['solver'] == 'fem'
        if implicit:
            implicit_setup.check_input(self, key)
        entries[name] = value

        velocities = ('geometry.U_bot', 'geometry.V_bot', 'geometry.U_top', 'geometry.V_top')
        if key.startswith('geometry.') and key not in velocities:
            self.topo.set_initial_height(self.grid, self.geo, self.force_balance)
        if implicit:
            implicit_setup.apply_input(self, key)

        if self.step is None and key in (*velocities, 'properties.rho_init'):
            self._initialize()
        elif self.step is not None and key == 'numerics.dt':
            self.dt = value

    def _input_entry(self, key: str) -> tuple:
        """Dict that contains the entry, and its name."""
        sections = {'geometry': self.geo, 'properties': self.prop, 'numerics': self.numerics,
                    'implicit_solver': self.fem_config}
        section, *path, name = key.split('.')
        if section not in sections:
            raise KeyError(f"'{key}': the first part must be one of {list(sections)}")
        entries = sections[section]
        for part in path:
            entries = entries[part]
        if name not in entries:
            raise KeyError(f"'{key}' is not part of the input, available: {list(entries)}")
        return entries, name

    # ---------------------------
    # Single time step (update)
    # ---------------------------

    def update(self) -> None:
        """
        Single update iteration delegated to the solver.
        """
        if self.fem_solver is not None:
            self.fem_solver.advance(self.dt)
            implicit_output.update_fields(self)
            self._post_update()
        else:
            self.solver.update()
        for callback in self._callbacks:
            callback()

    def _post_update(self) -> None:
        """
        Operations executed after each timestep: residual
        update, time advance, and adaptive dt update if enabled.
        """
        E_kin_old = self.kinetic_energy_old
        self.residual = abs(self.kinetic_energy - E_kin_old) / (E_kin_old + 1e-12) / self.cfl
        self.residual_buffer.append(float(self.residual))
        self.kinetic_energy_old = deepcopy(self.kinetic_energy)

        if self.fem_solver is not None:
            self.step, self.simtime = self.fem_solver.step, self.fem_solver.t
        else:
            self.step += 1
            self.simtime += self.dt

        if self.numerics["adaptive"] and self.numerics["solver"] == "explicit":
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

        self.q = q0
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

    def _print_status_header(self) -> None:
        if self.fem_solver is None:
            self.solver.print_status_header()
            return
        implicit_output.print_status_header(self)
        self._print_status()
        if self.options['save_output']:
            self.write()

    def _print_status(self) -> None:
        if self.fem_solver is None:
            self.solver.print_status()
        else:
            implicit_output.print_status(self)

    def status_record(self) -> dict:
        """Time, time step and residuals of the current step, as recorded to history.csv."""
        return self.solver.status_record() if self.fem_solver is None else implicit_output.status_record(self)

    def physical_record(self) -> dict:
        """Domain integrals and maximum sound velocity of the current step, as recorded to history.csv."""
        return self.solver.physical_record() if self.fem_solver is None else implicit_output.physical_record(self)

    def write(self, fields: bool = True) -> None:
        """
        Record history and write fields to disk as configured.
        """
        record = {**self.status_record(), **self.physical_record()}
        for key, value in record.items():
            self.history.setdefault(key, []).append(value)
        history_to_csv(os.path.join(self.outdir, 'history.csv'), self.history)

        if fields:
            self.file = FileIONetCDF(self.filename, open_mode='append')
            self.file.register_field_collection(self.fc, field_names=self.field_names)
            self.file.append_frame().write()
            self.file.close()

            for name, model in self._gp_models.items():
                model.save_state()
                history_to_csv(os.path.join(self.outdir, f'gp_{name}.csv'), model.history)

        gap_moves = (self.prop['elastic']['enabled']
                     or (self.force_balance is not None
                         and self.force_balance['rigid_height_variation']['enabled'])
                     or (self.fem_config is not None and self.fem_config['physics']['squeeze']))
        if gap_moves:
            self.topofile = FileIONetCDF(self.topofilename, open_mode='append')
            self.topofile.register_field_collection(self.fc, field_names=['topography'])
            self.topofile.append_frame().write()
            self.topofile.close()

    def save_state(self, path: str) -> None:
        """
        Save a full simulation checkpoint for a later warm restart via :meth:`load_state`.

        Independent of the regular trajectory output (:meth:`write`); captures everything
        needed to continue the simulation seamlessly, including solver-internal state not
        otherwise written to disk. Currently only supported for the FEM solver.

        Parameters
        ----------
        path : str
            Destination file path (``.npz``).
        """
        if self.numerics['solver'] != 'fem':
            raise NotImplementedError("save_state is only implemented for the FEM solver.")
        self.solver.save_state(path, {
            'dt': self.dt, 'residual': self.residual, 'residual_buffer': list(self.residual_buffer),
            'kinetic_energy_old': self.kinetic_energy_old})

    def load_state(self, path: str) -> None:
        """
        Restore a simulation checkpoint written by :meth:`save_state`.

        Must be called on a freshly constructed `Problem` (same grid/geometry/config as the
        checkpointed run), before :meth:`run`. Currently only supported for the FEM solver.

        Parameters
        ----------
        path : str
            Path to a checkpoint file written by :meth:`save_state`.
        """
        if self.numerics['solver'] != 'fem':
            raise NotImplementedError("load_state is only implemented for the FEM solver.")
        if self.step is None:
            self._pre_run()
        state = self.solver.load_state(path)
        self.residual_buffer = deque(state.pop('residual_buffer').tolist(), maxlen=self.residual_buffer.maxlen)
        for name, value in state.items():
            setattr(self, name, value)
        self.step, self.simtime = self.fem_solver.step, self.fem_solver.t
        implicit_output.update_fields(self)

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

    def _initialize(self) -> None:
        """
        Initialize solution field with given base density and mean velocities.
        No jx/jy rows if the solution field has no jx/jy DOFs (e.g. Reynolds mode).
        """
        geo, rho_init = self.geo, self.prop['rho_init']
        self.__field.pg[0] = rho_init
        for name, velocity in (('jx', 'U'), ('jy', 'V')):
            if name in self.solution_keys:
                mean = geo[f'{velocity}_bot'] + geo[f'{velocity}_top']
                self.__field.pg[self.solution_keys.index(name)] = rho_init * mean / 2.1

        self.kinetic_energy_old = self.kinetic_energy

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
                                    energy=[self.energy.energy, self.energy.temperature]
                                    if self.bEnergy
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

        if not self.options['save_output']:
            raise RuntimeError("Cannot animate without saved output (save_output=False).")

        filename_sol = os.path.join(self.outdir, 'sol.nc')
        filename_topo = os.path.join(self.outdir, 'topo.nc')

        if self.grid['Ny'] == 1:
            if self.has_gp_model:
                tol_p, tol_s = [tolerance_per_frame(model.history['step'],
                                                    model.history['variance_tol'],
                                                    self.history['step'])
                                if model.is_gp_model else None
                                for model in (self.pressure, self.wall_stress_xz)]
                return animate_1d_gp(filename_sol,
                                     seconds=seconds,
                                     save=save,
                                     tol_p=tol_p,
                                     tol_s=tol_s)
            else:
                return animate_1d(filename_sol,
                                  filename_topo,
                                  seconds=seconds,
                                  save=save)

        else:
            return animate_2d(filename_sol,
                              seconds=seconds,
                              save=save)
