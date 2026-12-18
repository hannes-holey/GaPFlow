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

"""Every term in `physics/term_lib` is named after its module path, `<family>.<residual>.<term>`."""
import importlib
import pkgutil

from GaPFlow.solver_implicit.physics import term_lib
from GaPFlow.solver_implicit.terms import TermDef


def test_names_match_module_paths():
    prefix = term_lib.__name__ + '.'
    nb_terms = 0
    for info in pkgutil.walk_packages(term_lib.__path__, prefix):
        path = info.name.removeprefix(prefix)
        for key, obj in vars(importlib.import_module(info.name)).items():
            if isinstance(obj, TermDef):
                nb_terms += 1
                assert obj.name == f'{path}.{key}'
                assert obj.res == path.split('.')[-1]
    assert nb_terms > 0


def test_boundary_part():
    """All terms with a derivative of the test function have a boundary part, except for the stabilization."""
    for term_set in term_lib.SETS.values():
        for d in term_set.terms:
            stabilization = d.name.split('.')[-1].startswith(('upg_', 'oss_', 'ad_', 'fc_'))
            assert all(t.ibp == (d.test_deriv is not None and not stabilization) for t in d.terms), d.name
