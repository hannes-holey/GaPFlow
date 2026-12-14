#
# Copyright 2026 Hannes Holey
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

from .base import MolecularDynamics
from .utils import read_output_files, read_output_files_X, read_gap_stress, read_wall_outputs
from .moltemplate import write_template, build_template
from .alkanes import write_alkane_lt, resolve

import numpy as np
import os
import shutil
import tempfile
import scipy.constants as sci
from copy import deepcopy


class GoldAlkane(MolecularDynamics):
    """Run MD simulations with LAMMPS for alkanes confined between gold surfaces.

    Input files are build with the help of ASE and moltemplate. The molecule is
    given by ``molecule`` in the ``md`` section. Its moltemplate file is either
    ``topo`` (a path), or, if ``topo`` is omitted, generated as a TraPPE-UA alkane
    from the name (see :mod:`GaPFlow.md.alkanes`), e.g. ``squalane`` or ``C24``.
    Either way, the file is stored in each dataset under ``moltemplate_files``.
    """

    name = 'mol'
    stress_unit = 'g/mol/A/fs^2'
    _stress_scale = sci.calorie * 1e-4  # from kcal/mol/A^3 (LAMMPS real units)

    def __init__(self, params):
        """Constructor.

        Parameters
        ----------
        params : dict
            Parameters to control the setup of the MD simulations (read from YAML input).
        """
        self.is_mock = False
        self.main_file = 'run.in.all'
        self.params = params
        self.num_worker = params['ncpu']

        if params.get('topo') is None:
            resolve(params['molecule'])  # fail early for unknown molecules

    def build_input_files(self, dataset, location, X):
        proto_ds_datapath = os.path.join(location, 'data')

        # Move inputfiles to proto dataset
        os.makedirs(os.path.join(proto_ds_datapath,
                                 'moltemplate_files'))

        os.makedirs(os.path.join(proto_ds_datapath,
                                 'static'))

        dataset.put_item(self.params['fftemplate'],
                         os.path.join("moltemplate_files",
                                      os.path.basename(self.params['fftemplate'])
                                      )
                         )

        if self.params.get('topo') is not None:
            dataset.put_item(self.params['topo'],
                             os.path.join("moltemplate_files",
                                          os.path.basename(self.params['topo'])
                                          )
                             )
        else:
            # generate the molecule (TraPPE-UA alkane) from its name
            with tempfile.TemporaryDirectory() as tmp:
                dataset.put_item(write_alkane_lt(self.params['molecule'], tmp),
                                 os.path.join("moltemplate_files", f"{self.params['molecule']}.lt"))

        for f in os.listdir(self.params["staticFiles"]):
            dataset.put_item(os.path.join(self.params["staticFiles"], f),
                             os.path.join("static", f))

        args = deepcopy(self.params)
        args["density"] = float(X[0])
        args["fluxX"] = float(X[1])
        args["fluxY"] = float(X[2])
        args["gap_height"] = float(X[3])

        if self.params['wall_rotation']:
            dh_dx = float(X[4])
            args["rotation"] = np.arctan(dh_dx) / np.pi * 180.

        cwd = os.getcwd()
        os.chdir(proto_ds_datapath)
        self.num_worker = write_template(args)
        build_template(args)
        shutil.rmtree('output_ttree')
        os.chdir(cwd)

        self._X = X

    def read_output(self):
        X = read_output_files_X(self._X)
        Y, Ye = read_output_files(sf=self._stress_scale)

        return X, Y, Ye

    def read_wall_output(self, Y, Ye):
        return read_wall_outputs(sf=self._stress_scale)

    def read_lateral_output(self, X):
        """Gap averages of the lateral normal stresses, if the sampling run wrote
        the stress sums (stress_sum.dat, see examples/lmp/mol/static/in.run.sample.lmp)."""
        if not os.path.exists('stress_sum.dat'):
            return super().read_lateral_output(X)

        return read_gap_stress(float(X[3]))
