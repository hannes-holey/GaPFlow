import dataclasses
import inspect
from functools import wraps
from typing import Callable

import jax
import jax.numpy as jnp
from jax import vmap, grad, jit
from jax import Array


class BatchedArgs:
    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        dataclasses.dataclass(frozen=True)(cls)
        jax.tree_util.register_dataclass(cls)

    @classmethod
    def wrap_args(cls, fn, **defaults):

        cls_sig = inspect.signature(cls)
        params = [p for name, p in cls_sig.parameters.items() if name not in defaults]
        # original set of parameters excluding the defaults
        names = [p.name for p in params]
        @wraps(fn)
        def wrapped(*args, **kwargs):
            # We call the class constructor fully with kwargs, allowing to fill in defaults
            return fn(cls(**dict(zip(names, args)), **kwargs, **defaults))

        wrapped.__signature__ = cls_sig.replace(
            parameters=params,
            return_annotation=inspect.signature(fn).return_annotation,
        )
        return wrapped


class HANSState(BatchedArgs):
    p: float
    jx: float
    jy: float
    h: float
    U_bot: float
    U_top: float
    V_bot: float
    V_top: float
    theta: float = 0
    d_dx_h: float = 0
    d_dy_h: float = 0

    @property
    def wall_velocities(self) -> Array:
        """[[U_bot, V_bot], [U_top, V_top]]"""
        return jnp.array([[self.U_bot, self.V_bot], [self.U_top, self.V_top]])

    def replace(self, **kwargs):
        if 'wall_velocities' in kwargs:
            wv = kwargs.pop('wall_velocities')
            kwargs.setdefault('U_bot', wv[0, 0])
            kwargs.setdefault('V_bot', wv[0, 1])
            kwargs.setdefault('U_top', wv[1, 0])
            kwargs.setdefault('V_top', wv[1, 1])
        return dataclasses.replace(self, **kwargs)


class Gap:
    """
    Important ! This class should be treated as immutable, or at least its parameters used in the jited functions !

    """

    class Params(HANSState):
        pass

    def wall_stress(self, params: Gap.Params) -> Array:
        raise NotImplementedError

    def delta_tau_xz(self, params: Gap.Params):
        return self.tau_xz_top(params) - self.tau_xz_bot(params)

    def delta_tau_yz(self, params: Gap.Params):
        return self.tau_yz_top(params) - self.tau_yz_bot(params)

    def tau_xz_bot(self, params: Gap.Params):
        return self.wall_stress(params)[0, 0]

    def tau_yz_bot(self, params: Gap.Params):
        return self.wall_stress(params)[0, 1]

    def tau_xz_top(self, params: Gap.Params):
        return self.wall_stress(params)[1, 0]

    def tau_yz_top(self, params: Gap.Params):
        return self.wall_stress(params)[1, 1]

    def register_custom_functions(self, models, **defaults):
        models.set_custom_function('delta_tau_xz', self.Params.wrap_args(self.delta_tau_xz, **defaults))
        models.set_custom_function('delta_tau_yz', self.Params.wrap_args(self.delta_tau_yz, **defaults))
        models.set_custom_function('tau_xz_bot', self.Params.wrap_args(self.tau_xz_bot, **defaults))
        models.set_custom_function('tau_xz_top', self.Params.wrap_args(self.tau_xz_top, **defaults))
        models.set_custom_function('tau_yz_bot', self.Params.wrap_args(self.tau_yz_bot, **defaults))
        models.set_custom_function('tau_yz_top', self.Params.wrap_args(self.tau_yz_top, **defaults))
