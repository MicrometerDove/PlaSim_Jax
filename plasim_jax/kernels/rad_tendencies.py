"""LAFT JAX translation of plasim_rad::rad_tendencies."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp


@functools.partial(jax.jit, static_argnames=("nhor", "nlev", "nlep"))
def rad_tendencies_core(
    nhor, nlev, nlep,
    dsigma, dp, dq, dswfl, dlwfl,
    dflux, dtdt, dtdtswr, dtdtlwr,
    ga, acpd, adv,
):
    """Compute net radiative flux and heating rate tendencies."""
    dflux_out = dlwfl + dswfl
    nz = min(dsigma.shape[0], dtdtswr.shape[0], dtdtlwr.shape[0], dflux_out.shape[0] - 1 if dflux_out.shape[0] > 1 else 1)

    denom = dsigma[:nz, None] * dp[None, :] * acpd * (1.0 + adv * dq[:nz, :])
    denom_safe = jnp.where(jnp.abs(denom) > 1.0e-30, denom, 1.0)

    if dflux_out.shape[0] >= nz + 1:  # [PY-IF] standard nlep == nlev + 1
        df_tot = dflux_out[1:nz + 1, :] - dflux_out[:nz, :]
        df_sw = dswfl[1:nz + 1, :] - dswfl[:nz, :]
        df_lw = dlwfl[1:nz + 1, :] - dlwfl[:nz, :]
    else:
        df_tot = jnp.zeros((nz, dp.shape[0]), dtype=jnp.float64)
        df_sw = df_tot
        df_lw = df_tot

    zdtdt = -ga * df_tot / denom_safe
    dtdtswr_calc = -ga * df_sw / denom_safe
    dtdtlwr_calc = -ga * df_lw / denom_safe

    pad_t = jnp.zeros_like(dtdt[nz:, :])
    dtdt = dtdt + jnp.concatenate([zdtdt, pad_t], axis=0)
    dtdtswr_out = jnp.concatenate([dtdtswr_calc, jnp.zeros_like(dtdtswr[nz:, :])], axis=0)
    dtdtlwr_out = jnp.concatenate([dtdtlwr_calc, jnp.zeros_like(dtdtlwr[nz:, :])], axis=0)

    return dflux_out, dtdt, dtdtswr_out, dtdtlwr_out, ga, acpd, adv


def rad_tendencies(
    nhor, nlev, nlep,
    dsigma, dp, dq, dswfl, dlwfl,
    dflux, dtdt, dtdtswr, dtdtlwr,
    ga, acpd, adv,
):
    """LAFT wrapper for rad_tendencies."""
    return rad_tendencies_core(
        int(nhor), int(nlev), int(nlep),
        jnp.asarray(dsigma, dtype=jnp.float64),
        jnp.asarray(dp, dtype=jnp.float64),
        jnp.asarray(dq, dtype=jnp.float64),
        jnp.asarray(dswfl, dtype=jnp.float64),
        jnp.asarray(dlwfl, dtype=jnp.float64),
        jnp.asarray(dflux, dtype=jnp.float64),
        jnp.asarray(dtdt, dtype=jnp.float64),
        jnp.asarray(dtdtswr, dtype=jnp.float64),
        jnp.asarray(dtdtlwr, dtype=jnp.float64),
        jnp.asarray(ga, dtype=jnp.float64),
        jnp.asarray(acpd, dtype=jnp.float64),
        jnp.asarray(adv, dtype=jnp.float64),
    )
