from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

def _solve_newton(f: Callable[[float], float],
                 fp: Callable[[float], float] | None = None,
                 x0 : float = 1.,  tol=1e-13, relax = 1., maxit=100, verbose=False):
    """
    Raw, nondifferentiable Newton Solver for scalar functions of one variable.
    """
    if fp is None:
        fp = jax.jacfwd(f)

    class State(NamedTuple):
        error: float
        r: float
        x: float
        it: int

    def cond_fn(state: State):
        return jnp.logical_and(state.error > tol, state.it < maxit)

    def body_fn(state: State):
        J = fp(state.x)
        dx = -state.r / J
        x = state.x + relax * dx
        r = f(x)
        error = jnp.abs(r)
        if verbose:
            jax.debug.print('it:{n:4}   x:{x:>+8.2e}   r:{r:>+8.2e}', n=state.it, x=x, r=r)
        return State(error, r, x, state.it + 1)

    r = f(x0)
    state = State(jnp.abs(r),  r, x0, 0)

    final_state = jax.lax.while_loop(cond_fn, body_fn, state)
    return final_state.x

def solve_newton(f: Callable[[float], float],
                 fp: Callable[[float], float] | None = None,
                 x0 : float = 1.,  tol=1e-13, relax = 1., maxit=100, verbose=False):
    '''
    Differentiable scalar newton solver.
    '''
    return  jax.lax.custom_root(f, initial_guess=x0,
                        solve=lambda f, x0: _solve_newton(f, fp, x0, tol, relax, maxit, verbose),
                        tangent_solve=lambda g, y: y / g(1.0),
                        )