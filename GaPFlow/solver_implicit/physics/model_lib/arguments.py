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
"""Change the arguments of a model function."""
import inspect
from typing import Callable, List


def _args(fn: Callable) -> List[str]:
    return list(inspect.signature(fn).parameters)


def _with_args(fn: Callable, args: List[str]) -> Callable:
    """Give `fn(*values)` the argument names `args`."""
    fn.__signature__ = inspect.Signature(
        [inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in args])
    return fn


def _call(fn: Callable, values: dict):
    return fn(*(values[name] for name in _args(fn)))


def fix_args(fn: Callable, **fixed) -> Callable:
    """`fn` with the arguments in `fixed` set to this value, they are no longer arguments of the result."""
    args = [name for name in _args(fn) if name not in fixed]
    return _with_args(lambda *values: _call(fn, dict(zip(args, values)) | fixed), args)


def insert_functions(fn: Callable, **functions) -> Callable:
    """`fn` with the arguments in `functions` computed by these functions, whose arguments become arguments of the
    result: `f(rho, h)` with `rho(p)` gives `f(h, p)`."""
    args = [name for name in _args(fn) if name not in functions]
    args += [name for function in functions.values() for name in _args(function)]
    args = list(dict.fromkeys(args))  # without duplicates

    def inserted(*values):
        given = dict(zip(args, values))
        return _call(fn, given | {name: _call(function, given) for name, function in functions.items()})

    return _with_args(inserted, args)
