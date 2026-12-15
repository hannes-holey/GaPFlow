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
"""Standard models: factories `make_<key>(prop, ...)` that return the model function."""
from .compose import compose
from .elastic import make_elastic_deformation
from .eos import make_rho, make_rho_invert
from .inversion import invert
from .reynolds import make_epsilon, make_epsilon_invert
from .stabilization import (make_a_vec_x, make_a_vec_y, make_f_x_flux, make_f_x_velocity, make_f_y_flux,
                            make_f_y_velocity, make_fc_tau, make_tau_a_x, make_tau_a_y)
from .viscosity import make_eta
from .wall_stress import (make_wall_stress_xz, make_wall_stress_xz_gp, make_wall_stress_xz_user,
                          make_wall_stress_yz, make_wall_stress_yz_gp, make_wall_stress_yz_user)

__all__ = ['compose', 'invert', 'make_a_vec_x', 'make_a_vec_y', 'make_elastic_deformation', 'make_epsilon',
           'make_epsilon_invert', 'make_eta', 'make_f_x_flux', 'make_f_x_velocity', 'make_f_y_flux',
           'make_f_y_velocity', 'make_fc_tau',
           'make_rho', 'make_rho_invert', 'make_tau_a_x', 'make_tau_a_y',
           'make_wall_stress_xz', 'make_wall_stress_xz_gp', 'make_wall_stress_xz_user',
           'make_wall_stress_yz', 'make_wall_stress_yz_gp', 'make_wall_stress_yz_user']
