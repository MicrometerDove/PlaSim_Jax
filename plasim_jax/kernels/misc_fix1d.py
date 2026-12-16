"""LAFT JAX translation of plasim_misc::misc_fix1d."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp


@functools.partial(jax.jit, static_argnames=("nhor", "nlev", "nlon", "nlat"))
def misc_fix1d_core(nhor, nlev, nlon, nlat, pqn, pneg, ppos):
    """Zonal-band negative humidity fixer (vectorized across latitude bands)."""
    nz = pqn.shape[0]
    ncol = pqn.shape[1]
    if nlon > 0 and nlat > 0 and ncol == nlat * nlon:  # [PY-IF] static shape check
        lat_count = nlat
        lon_count = nlon
    else:
        lat_count = 1
        lon_count = ncol

    pneg_2d = pneg.reshape((lat_count, lon_count))
    ppos_2d = ppos.reshape((lat_count, lon_count))
    pqn_3d = pqn.reshape((nz, lat_count, lon_count))

    zneg = jnp.sum(pneg_2d, axis=1, keepdims=True)
    zpos = jnp.sum(ppos_2d, axis=1, keepdims=True)
    active = (zneg > 0.0) & (zpos >= zneg)
    safe_zpos = jnp.where(active, zpos, 1.0)
    zfac = jnp.where(active, (zpos - zneg) / safe_zpos, 1.0)

    pqn_new = jnp.where(active[None, :, :], jnp.maximum(pqn_3d * zfac[None, :, :], 0.0), pqn_3d).reshape((nz, ncol))
    pneg_new = jnp.where(active, 0.0, pneg_2d).reshape((ncol,))
    ppos_new = jnp.where(active, ppos_2d * zfac, ppos_2d).reshape((ncol,))
    return pqn_new, pneg_new, ppos_new


def misc_fix1d(nhor, nlev, nlon, nlat, pqn, pneg, ppos):
    """LAFT wrapper for misc_fix1d."""
    return misc_fix1d_core(
        int(nhor),
        int(nlev),
        int(nlon),
        int(nlat),
        jnp.asarray(pqn, dtype=jnp.float64),
        jnp.asarray(pneg, dtype=jnp.float64),
        jnp.asarray(ppos, dtype=jnp.float64),
    )
