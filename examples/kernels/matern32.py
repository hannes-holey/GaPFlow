"""GaPFlow's built-in kernel as a kernel file: anisotropic Matern 3/2.

Template for user-defined kernels. Use it in the YAML input with

    gp:
      press:
        kernel:
          file: kernels/matern32.py   # relative to the YAML file

Both functions get the GP's input context ``ctx`` (``ctx.features``: names of the inputs,
``ctx.dim(name)``: their column, ``ctx.to_physical(x, name)``: undo the normalization) and the
``options`` from the YAML input. GaPFlow adds the observation noise itself.
"""
import jax.numpy as jnp
from tinygp import kernels, transforms


def init_params(ctx, X, Y, options):
    """Starting values: a dict of hyperparameters (or a list of dicts for several starts)."""
    return {
        "log_amp": jnp.log(options.get('amplitude', 1.)),
        "log_scale": jnp.log(jnp.ones(len(ctx.features)) * options.get('lengthscale', 0.5)),
    }


def build_kernel(params, ctx, options):
    """The tinygp kernel for the hyperparameters ``params``."""
    return jnp.exp(params["log_amp"]) * transforms.Linear(
        jnp.exp(-params["log_scale"]),
        kernels.stationary.Matern32(distance=kernels.distance.L2Distance()),
    )
