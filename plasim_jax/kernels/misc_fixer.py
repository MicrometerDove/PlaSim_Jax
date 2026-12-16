"""LAFT JAX translation of plasim_misc::misc_fixer."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp

from .misc_fix0d import misc_fix0d_core
from .misc_fix1d import misc_fix1d_core


@functools.partial(jax.jit, static_argnames=("nhor", "nlev", "nlep", "nlon", "nlat"))
def misc_fixer_core(nhor, nlev, nlep, nlon, nlat, dsigma, zgw, dp, dq, gqdt, delt2, psurf):
    """Mass-conserving 3-stage (column, zonal, global) negative humidity fixer."""
    nz = min(gqdt.shape[0], dsigma.shape[0], dq.shape[0])
    dq_atm = dq[:nz, :]
    dsig = dsigma[:nz, None]
    weight = dp * zgw

    zqn = dq_atm
    zneg = -jnp.sum(jnp.where(zqn < 0.0, zqn * dsig, 0.0), axis=0) * weight
    zpos =  jnp.sum(jnp.where(zqn > 0.0, zqn * dsig, 0.0), axis=0) * weight

    # Stage 1: fix within column (predicated on sum(zneg) > 0)
    zqn_0, zneg_0, zpos_0 = misc_fix0d_core(nhor, nz, zqn, zneg, zpos)
    has_neg0 = jnp.sum(zneg) > 0.0
    zqn = jnp.where(has_neg0, zqn_0, zqn)
    zneg = jnp.where(has_neg0, zneg_0, zneg)
    zpos = jnp.where(has_neg0, zpos_0, zpos)

    # Stage 2: fix within latitude band
    zqn_1, zneg_1, zpos_1 = misc_fix1d_core(nhor, nz, nlon, nlat, zqn, zneg, zpos)
    has_neg1 = jnp.sum(zneg) > 0.0
    zqn = jnp.where(has_neg1, zqn_1, zqn)
    zneg = jnp.where(has_neg1, zneg_1, zneg)
    zpos = jnp.where(has_neg1, zpos_1, zpos)

    # Stage 3: fix globally
    zzneg = jnp.sum(zneg)
    zzpos = jnp.sum(zpos)
    has_neg2 = zzneg > 0.0
    safe_zzpos = jnp.where(has_neg2 & (zzpos > 0.0), zzpos, 1.0)
    zfac = jnp.where(has_neg2 & (zzpos > 0.0), (zzpos - zzneg) / safe_zzpos, 1.0)
    zqn = jnp.where(has_neg2, jnp.maximum(zqn * zfac, 0.0), zqn)

    # Tendencies and updated humidity (preserving extra surface rows without scatter)
    dgq = dp[None, :] * (zqn - dq_atm) / delt2 / psurf
    gqdt = gqdt + jnp.concatenate([dgq, jnp.zeros_like(gqdt[nz:, :])], axis=0)
    dq_out = jnp.concatenate([zqn, dq[nz:, :]], axis=0)

    return dq_out, gqdt, delt2, psurf


def misc_fixer(nhor, nlev, nlep, nlon, nlat, dsigma, zgw, dp, dq, gqdt, delt2, psurf):
    """LAFT wrapper for misc_fixer."""
    return misc_fixer_core(
        int(nhor),
        int(nlev),
        int(nlep),
        int(nlon),
        int(nlat),
        jnp.asarray(dsigma, dtype=jnp.float64),
        jnp.asarray(zgw, dtype=jnp.float64),
        jnp.asarray(dp, dtype=jnp.float64),
        jnp.asarray(dq, dtype=jnp.float64),
        jnp.asarray(gqdt, dtype=jnp.float64),
        jnp.asarray(delt2, dtype=jnp.float64),
        jnp.asarray(psurf, dtype=jnp.float64),
    )
