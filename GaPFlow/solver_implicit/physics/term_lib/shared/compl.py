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

"""Complementarity condition of the cavitation model (DOFs p, theta)."""
import numpy as np

from ....terms import term


def _fb(p, theta, p_cav, fb_p_ref):
    a = (p - p_cav) / fb_p_ref
    return np.sqrt(a ** 2 + theta ** 2) - a - theta


def _fb_denom(a, b):
    """sqrt(a²+b²), bumped to machine epsilon at (0,0) to avoid singularity."""
    d = np.sqrt(a**2 + b**2)
    return np.where(d == 0.0, np.finfo(float).eps, d)


def _dfb_dp(p, theta, p_cav, fb_p_ref):
    a = (p - p_cav) / fb_p_ref
    return (a / _fb_denom(a, theta) - 1.0) / fb_p_ref


def _dfb_dtheta(p, theta, p_cav, fb_p_ref):
    a = (p - p_cav) / fb_p_ref
    return theta / _fb_denom(a, theta) - 1.0


fischer_burmeister = term(
    name='shared.compl.fischer_burmeister', res='compl',
    pde='sqrt(a^2 + theta^2) - a - theta, a = (p - p_cav)/fb_p_ref', label='Fischer-Burmeister',
    fun=_fb,
    der={'p': _dfb_dp, 'theta': _dfb_dtheta})
