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

"""OSS projection equation, DOF xi: xi = projection of a_vec . grad(theta) (a_vec frozen)."""
from ....terms import term

ADVECTION = 'a_vec . grad(theta)'

advection_x = term(
    name='hans.oss_proj.advection_x', res='oss_proj',
    pde=ADVECTION, label='Advection', part='1/2: x',
    fun=lambda a_vec_x, d_dx_theta: a_vec_x * d_dx_theta,
    der={'d_dx_theta': lambda a_vec_x: a_vec_x})

advection_y = term(
    name='hans.oss_proj.advection_y', res='oss_proj',
    pde=ADVECTION, label='Advection', part='2/2: y',
    fun=lambda a_vec_y, d_dy_theta: a_vec_y * d_dy_theta,
    der={'d_dy_theta': lambda a_vec_y: a_vec_y})

projection = term(
    name='hans.oss_proj.projection', res='oss_proj',
    pde='-xi', label='Projection',
    fun=lambda xi: -xi,
    der={'xi': lambda: -1.0})
