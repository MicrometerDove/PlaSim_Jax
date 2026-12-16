from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0,))
def land_wandr_core(nhor, dls, dwater, dwmax, dwatc, drunoff, deltsec):
    """JAX-native soil bucket moisture and runoff calculation."""
    dt_safe = jnp.where(jnp.abs(deltsec) > 1.0e-30, deltsec, 1.0)
    land = dls > 0.0
    w_upd = dwatc + deltsec * dwater
    roff = jnp.where(land, jnp.maximum(0.0, w_upd - dwmax) / dt_safe, 0.0)
    w_out = jnp.where(land, jnp.maximum(jnp.minimum(dwmax, w_upd), 0.0), dwatc)
    return w_out, roff, deltsec


def land_wandr(nhor, dls, dwater, dwmax, dwatc, drunoff, deltsec):
    return land_wandr_core(nhor, dls, dwater, dwmax, dwatc, drunoff, deltsec)
