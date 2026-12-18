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
"""The equation system of a solver: degrees of freedom and terms."""
import copy
from fnmatch import fnmatchcase
from typing import Dict, List, TYPE_CHECKING

from .terms import Dof, Term, TermDef, TermSet, check_parts, describe_terms

if TYPE_CHECKING:
    from .quad_fields import QuadFieldManager


class Equations:
    """Degrees of freedom and terms, can be changed until the solver is initialized.

    Parameters
    ----------
    fields : QuadFieldManager
        Storage of the nodal values.
    """

    def __init__(self, fields: "QuadFieldManager") -> None:
        self.fields = fields
        self.dofs: List[Dof] = []
        self.defs: List[TermDef] = []
        self._terms: Dict[str, List[Term]] = {}
        self.linked = False

    @property
    def variables(self) -> List[str]:
        return [dof.key for dof in self.dofs]

    @property
    def residuals(self) -> List[str]:
        return [dof.res for dof in self.dofs]

    @property
    def terms(self) -> List[Term]:
        """Term objects of the assembly, owned by this solver."""
        return [t for d in self.defs for t in self._terms[d.name]]

    # =========================================================================
    # Definition of the system
    # =========================================================================

    def add(self, termset: TermSet) -> None:
        """Add all DOFs and terms of a term set."""
        for dof in termset.dofs:
            self.add_dof(dof)
        for termdef in termset.terms:
            self.add_term(termdef)

    def add_dof(self, dof: Dof) -> None:
        """Add a DOF (one block row and column). Its nodal values start at zero or are those before its removal."""
        self._check_not_linked()
        if dof.key in self.variables:
            raise ValueError(f"DOF '{dof.key}' already exists")
        if dof.res in self.residuals:
            raise ValueError(f"DOF '{dof.key}': the residual '{dof.res}' already belongs to another DOF")
        self.fields.add_dof(dof.key, dof.grid)
        self.dofs.append(dof)

    def add_term(self, termdef: TermDef) -> None:
        """Add a term, see `GaPFlow.solver_implicit.terms.term`."""
        self._check_not_linked()
        if termdef.name in self._terms:
            raise ValueError(f"term '{termdef.name}' already exists")
        self.defs.append(termdef)
        self._terms[termdef.name] = [copy.copy(t) for t in termdef.terms]

    def remove_term(self, pattern: str) -> None:
        """Remove all terms that match a name, wildcards are possible (`'hans.mass.upg_*'`)."""
        self._check_not_linked()
        names = [name for name in self._terms if fnmatchcase(name, pattern)]
        if not names:
            raise ValueError(f"no term matches '{pattern}', active: {list(self._terms)}")
        for name in names:
            del self._terms[name]
        self.defs = [d for d in self.defs if d.name in self._terms]

    def remove_dof(self, key: str) -> None:
        """Remove a DOF that is not used by any term."""
        self._check_not_linked()
        dof = {d.key: d for d in self.dofs}[key]
        users = [d.name for d in self.defs if d.res == dof.res or key in d.der_vars]
        if users:
            raise ValueError(f"DOF '{key}' is still used by the terms {users}")
        self.dofs.remove(dof)
        self.fields.remove_dof(key)

    def clear(self) -> None:
        """Remove all terms and DOFs. Boundary conditions and nodal values are used again if a DOF is added again."""
        self._check_not_linked()
        self.defs = []
        self._terms = {}
        for key in self.variables:
            self.remove_dof(key)

    def _check_not_linked(self) -> None:
        if self.linked:
            raise RuntimeError("the equations cannot be changed after the solver is initialized")

    # =========================================================================
    # Check and overview
    # =========================================================================

    def link(self) -> None:
        """Check the system, no changes are possible afterwards."""
        errors = []
        for d in self.defs:
            if d.res not in self.residuals:
                errors.append(f"{d.name}: no DOF has the residual '{d.res}'")
            errors += [f"{d.name}: derivative with respect to '{var}', which is not a DOF"
                       for var in d.der_vars if var not in self.variables]
        for dof in self.dofs:
            if not any(d.res == dof.res for d in self.defs):
                errors.append(f"DOF '{dof.key}': no term in its residual '{dof.res}'")
            if not any(dof.key in d.der_vars for d in self.defs):
                errors.append(f"DOF '{dof.key}': no term has a derivative with respect to it")
        if errors:
            raise ValueError('inconsistent equations:\n  ' + '\n  '.join(errors))
        check_parts(self.defs)
        self.linked = True

    def describe(self) -> None:
        """Print the DOFs and the terms of each residual."""
        if self.fields.decomp.rank == 0:
            print(80 * '─')
            print('DOFs: ' + (', '.join(f'{d.key} ({d.grid}, R_{d.res})' for d in self.dofs) or '-'))
            print()
            print(describe_terms(self.defs, self.dofs, self.fields.models.elastic_jacobian is not None))
            print()
