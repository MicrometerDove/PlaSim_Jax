"""LAFT JAX translation of plasim_misc::misc_fix0d."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp


@functools.partial(jax.jit, static_argnames=("nhor", "nlev"))
def misc_fix0d_core(nhor, nlev, pqn, pneg, ppos):
    """Column-local negative humidity fixer (fully vectorized over columns)."""
    active = (pneg > 0.0) & (ppos >= pneg)
    safe_ppos = jnp.where(active, ppos, 1.0)
    zfac = jnp.where(active, (ppos - pneg) / safe_ppos, 1.0)
    pqn_new = jnp.where(active[None, :], jnp.maximum(pqn * zfac[None, :], 0.0), pqn)
    pneg_new = jnp.where(active, 0.0, pneg)
    ppos_new = jnp.where(active, ppos * zfac, ppos)
    return pqn_new, pneg_new, ppos_new


def misc_fix0d(nhor, nlev, pqn, pneg, ppos):
    """LAFT wrapper for misc_fix0d."""
    return misc_fix0d_core(
        int(nhor),
        int(nlev),
        jnp.asarray(pqn, dtype=jnp.float64),
        jnp.asarray(pneg, dtype=jnp.float64),
        jnp.asarray(ppos, dtype=jnp.float64),
    )
