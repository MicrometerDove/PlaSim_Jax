"""LAFT JAX translation of plasim_rad::rad_mko3."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from jax import lax

TWOPI_RAD = 6.28318530718000012
ZRO3 = 2.14
ZFO3 = 100.0 / ZRO3


@functools.partial(
    jax.jit,
    static_argnames=("nhor", "nlev", "nlep", "nlon", "nlat", "no3", "n_days_per_year", "leap_year"),
)
def rad_mko3_core(
    nhor, nlev, nlep, nlon, nlat, no3, n_days_per_year, leap_year,
    zcday, sid, sigmah, dsigma, dp, dt, dqo3,
    ga, gascon, a0o3, a1o3, aco3, bo3, co3, toffo3, o3scale,
):
    """Compute synthetic vertical ozone profile across all columns (lax.scan upward)."""
    nz = min(dqo3.shape[0], sigmah.shape[0], dsigma.shape[0], dt.shape[0])
    ncol = dp.shape[0]
    dqo3_work = dqo3[:nz, :]

    if no3 == 1:  # [PY-IF] static switch
        denom_days = float(n_days_per_year + leap_year) if (n_days_per_year + leap_year) != 0 else 360.0
        cos_day = jnp.cos(TWOPI_RAD * (zcday - toffo3) / denom_days)
        if nlon > 0 and nlat > 0 and ncol == nlat * nlon and sid.shape[0] == nlat:  # [PY-IF] static shape
            za_lat = a0o3 + a1o3 * jnp.abs(sid) + aco3 * sid * cos_day
            za = jnp.repeat(za_lat, nlon)
        else:
            s0 = sid[0]
            za = jnp.full((ncol,), a0o3 + a1o3 * jnp.abs(s0) + aco3 * s0 * cos_day, dtype=jnp.float64)

        zconst = jnp.exp(-bo3 / co3)
        zh0 = jnp.zeros((ncol,), dtype=jnp.float64)
        zo3t0 = za

        if nz > 1:  # [PY-IF] static shape
            # Upward scan from level nz-1 down to 1
            dt_rev = dt[1:nz, :][::-1]
            sigh_upper_rev = sigmah[:nz - 1][::-1]
            sigh_lower_rev = sigmah[1:nz][::-1]
            dsig_rev = dsigma[1:nz][::-1]
            safe_ratio = jnp.maximum(sigh_upper_rev / jnp.where(sigh_lower_rev == 0.0, 1.0, sigh_lower_rev), 1.0e-12)
            log_ratio_rev = jnp.log(safe_ratio)

            def up_step(carry, xs):
                zh, zo3t = carry
                dt_k, log_r, dsig_k = xs
                zh_new = zh - dt_k * gascon / ga * log_r
                exp_arg = jnp.clip((zh_new - bo3) / co3, -500.0, 500.0)
                zo3 = -(za + za * zconst) / (1.0 + jnp.exp(exp_arg)) + zo3t
                dqo3_k = zo3 * ga / (ZFO3 * dsig_k * dp)
                zo3t_new = zo3t - zo3
                return (zh_new, zo3t_new), dqo3_k

            (_, zo3t_top), dqo3_lower_rev = lax.scan(up_step, (zh0, zo3t0), (dt_rev, log_ratio_rev, dsig_rev))
            dqo3_lower = dqo3_lower_rev[::-1]
            dqo3_top = (zo3t_top * ga / (ZFO3 * dsigma[0] * dp))[None, :]
            dqo3_work = jnp.concatenate([dqo3_top, dqo3_lower], axis=0)
        else:
            dqo3_work = (zo3t0 * ga / (ZFO3 * dsigma[0] * dp))[None, :]

    dqo3_work = jnp.where(o3scale != 1.0, o3scale * dqo3_work, dqo3_work)
    dqo3_out = jnp.concatenate([dqo3_work, dqo3[nz:, :]], axis=0)
    return dqo3_out, ga, gascon, a0o3, a1o3, aco3, bo3, co3, toffo3, o3scale


def rad_mko3(
    nhor, nlev, nlep, nlon, nlat, no3, n_days_per_year, leap_year,
    zcday, sid, sigmah, dsigma, dp, dt, dqo3,
    ga, gascon, a0o3, a1o3, aco3, bo3, co3, toffo3, o3scale,
):
    """LAFT wrapper for rad_mko3."""
    return rad_mko3_core(
        int(nhor), int(nlev), int(nlep), int(nlon), int(nlat), int(no3),
        int(n_days_per_year), int(leap_year),
        jnp.asarray(zcday, dtype=jnp.float64),
        jnp.asarray(sid, dtype=jnp.float64),
        jnp.asarray(sigmah, dtype=jnp.float64),
        jnp.asarray(dsigma, dtype=jnp.float64),
        jnp.asarray(dp, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(dqo3, dtype=jnp.float64),
        jnp.asarray(ga, dtype=jnp.float64),
        jnp.asarray(gascon, dtype=jnp.float64),
        jnp.asarray(a0o3, dtype=jnp.float64),
        jnp.asarray(a1o3, dtype=jnp.float64),
        jnp.asarray(aco3, dtype=jnp.float64),
        jnp.asarray(bo3, dtype=jnp.float64),
        jnp.asarray(co3, dtype=jnp.float64),
        jnp.asarray(toffo3, dtype=jnp.float64),
        jnp.asarray(o3scale, dtype=jnp.float64),
    )
