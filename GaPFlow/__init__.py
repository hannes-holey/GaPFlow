#
# Copyright 2025-2026 Hannes Holey
#           2026 Christoph Huber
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

from importlib.metadata import version, PackageNotFoundError

os.environ['JAX_PLATFORMS'] = 'cpu'  # Suppress CUDA warning, use CPU only

from jax import config  # noqa: E402

config.update("jax_enable_x64", True)

try:
    __version__ = version("GaPFlow")
except PackageNotFoundError:
    # package is not installed
    pass

# Optional dependency flags
try:
    from petsc4py import PETSc
    HAS_PETSC = True
    del PETSc
except ImportError:
    HAS_PETSC = False

from .db import Database  # noqa: F401, E402
from .problem import Problem  # noqa: F401, E402
from .solver_implicit.solver import FEMSolver  # noqa: F401, E402
