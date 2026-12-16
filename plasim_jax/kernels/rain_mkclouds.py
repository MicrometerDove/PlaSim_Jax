"""LAFT JAX translation of plasim_rain::rain_mkclouds."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from jax import lax

ZCLMAX = 1.0
ZCCA = 0.245
ZCCB = 0.125
ZCCMAX = 0.8
ZCCMIN = 0.05


@functools.partial(jax.jit, static_argnames=("nhor", "nlev", "nlep"))
def rain_mkclouds_core(
    nhor, nlev, nlep,
    sigma, sigmah, dsigma, rcrit,
    dp, dt, dq, dtdt, dqdt, dw, dprc, ricclev, ricctot,
    dcc, dql, dqvi,
    ga, gascon, rdbrv, tmelt, ra1, ra2, ra4, deltsec2, solar_day, clwcrit1, clwcrit2, clwfac,
):
    """GPU-vectorized convective + stratiform cloud cover and liquid water diagnosis."""
    ncol = dp.shape[0]
    nz = min(sigma.shape[0], sigmah.shape[0], dsigma.shape[0], rcrit.shape[0], dw.shape[0], ricclev.shape[0], dt.shape[0])
    nzp = dcc.shape[0]

    sig = sigma[:nz]
    sigh = sigmah[:nz]
    dsig = dsigma[:nz]
    rcr = rcrit[:nz]

    zrfac = solar_day * 1000.0
    has_prc = dprc > 0.0
    dprc_s = jnp.where(has_prc, dprc, 1.0)
    zcctot_raw = jnp.clip(ZCCA + ZCCB * jnp.log(dprc_s * zrfac), ZCCMIN, ZCCMAX)
    zcctot = jnp.where(has_prc, zcctot_raw, ZCCMIN)
    tot_safe = jnp.where(ricctot > 0.0, ricctot, 1.0)
    zccconv = jnp.where(has_prc & (ricctot > 0.0), 1.0 - (1.0 - zcctot) ** (1.0 / tot_safe), ZCCMIN)

    # All atmospheric levels in parallel
    zt = dt[:nz, :] + dtdt[:nz, :] * deltsec2
    zq = dq[:nz, :] + dqdt[:nz, :] * deltsec2
    dt_r = zt - ra4
    dt_rs = jnp.where(jnp.abs(dt_r) > 1.0e-6, dt_r, 1.0)
    p_lev = dp[None, :] * sig[:, None]
    p_ls = jnp.where(jnp.abs(p_lev) > 1.0e-12, p_lev, 1.0)
    zqsat = jnp.minimum(rdbrv * ra1 * jnp.exp(jnp.clip(ra2 * (zt - tmelt) / dt_rs, -500.0, 500.0)) / p_ls, rdbrv)
    zqsat = zqsat / (1.0 - (1.0 / rdbrv - 1.0) * zqsat)
    zrh = zq / jnp.where(jnp.abs(zqsat) > 1.0e-30, zqsat, 1.0)

    icc_i = jnp.rint(ricclev[:nz, :]).astype(jnp.int32)
    dcc_l = jnp.where(icc_i > 0, zccconv[None, :], 0.0)
    dcc_l = jnp.where(
        (icc_i == 2) & (zcctot[None, :] >= 0.3),
        jnp.minimum(dcc_l + 2.0 * (zcctot[None, :] - 0.3), ZCLMAX),
        dcc_l,
    )

    zrh = zrh * (1.0 - dcc_l)
    suppress = (sig[:, None] > 0.8) & (clwfac > 0.0)
    zwfac_sup = jnp.where(clwcrit2 > dw[:nz, :], 1.0, clwfac * jnp.maximum(0.0, clwcrit1 - dw[:nz, :]))
    zwfac = jnp.where(suppress, zwfac_sup, 1.0)
    one_m_rc = jnp.where(jnp.abs(1.0 - rcr[:, None]) > 1.0e-12, 1.0 - rcr[:, None], 1.0)
    zcc = zwfac * (jnp.maximum(0.0, (zrh - rcr[:, None]) / one_m_rc) ** 2)
    dcc_l = jnp.minimum(dcc_l + zcc, ZCLMAX)

    # Precipitable water and full-level geopotential heights zzf (bottom-up)
    dqvi_raw = jnp.sum(dq[:nz, :] * dsig[:, None], axis=0)
    if nz > 1:  # [PY-IF] static shape
        sigh_u_rev = sigh[:-1][::-1]
        sigh_l_rev = sigh[1:][::-1]
        log_r_rev = jnp.log(jnp.maximum(sigh_u_rev / jnp.where(sigh_l_rev != 0.0, sigh_l_rev, 1.0), 1.0e-12))
        dt_rev = dt[1:nz, :][::-1]

        def h_step(zzh, xs):
            dt_k, log_r = xs
            zdh = -dt_k * gascon / ga * log_r
            zzf_k = zzh + zdh * 0.5
            return zzh + zdh, zzf_k

        zzh_top, zzf_lower_rev = lax.scan(h_step, jnp.zeros((ncol,), dtype=jnp.float64), (dt_rev, log_r_rev))
        log_r0 = jnp.log(jnp.maximum(sig[0] / jnp.where(sigh[0] != 0.0, sigh[0], 1.0), 1.0e-12))
        zzf_0 = zzh_top - dt[0, :] * gascon / ga * log_r0 * 0.5
        zzf = jnp.concatenate([zzf_0[None, :], zzf_lower_rev[::-1]], axis=0)
    else:
        log_r0 = jnp.log(jnp.maximum(sig[0] / jnp.where(sigh[0] != 0.0, sigh[0], 1.0), 1.0e-12))
        zzf = (-dt[0, :] * gascon / ga * log_r0 * 0.5)[None, :]

    dqvi_out = dqvi_raw * dp / ga
    zzh_scale = 700.0 * jnp.log(jnp.maximum(1.0 + dqvi_out, 1.0e-12))
    zzh_safe = jnp.where(zzh_scale > 0.0, zzh_scale, 1.0)
    dql_calc = jnp.where(
        (zzh_scale[None, :] > 0.0) & (dcc_l > 0.0),
        jnp.maximum(0.00021 * jnp.exp(jnp.clip(-zzf / zzh_safe[None, :], -500.0, 500.0)) * gascon * dt[:nz, :] / p_ls, 1.0e-9),
        0.0,
    )
    dcc_tot = 1.0 - jnp.prod(1.0 - dcc_l, axis=0)

    dcc_full = jnp.concatenate([dcc_l, dcc_tot[None, :]], axis=0)
    dql_full = jnp.concatenate([dql_calc, jnp.zeros((1, ncol), dtype=jnp.float64)], axis=0)

    if nzp == nz + 1:  # [PY-IF] standard nlep == nlev + 1
        dcc_out, dql_out = dcc_full, dql_full
    elif nzp < nz + 1:
        dcc_out, dql_out = dcc_full[:nzp, :], dql_full[:nzp, :]
    else:
        pad = jnp.zeros((nzp - (nz + 1), ncol), dtype=jnp.float64)
        dcc_out = jnp.concatenate([dcc_full, pad], axis=0)
        dql_out = jnp.concatenate([dql_full, pad], axis=0)

    return (
        dcc_out, dql_out, dqvi_out,
        ga, gascon, rdbrv, tmelt, ra1, ra2, ra4, deltsec2, solar_day, clwcrit1, clwcrit2, clwfac,
    )


def rain_mkclouds(
    nhor, nlev, nlep,
    sigma, sigmah, dsigma, rcrit,
    dp, dt, dq, dtdt, dqdt, dw, dprc, ricclev, ricctot,
    dcc, dql, dqvi,
    ga, gascon, rdbrv, tmelt, ra1, ra2, ra4, deltsec2, solar_day, clwcrit1, clwcrit2, clwfac,
):
    """LAFT wrapper for rain_mkclouds."""
    return rain_mkclouds_core(
        int(nhor), int(nlev), int(nlep),
        jnp.asarray(sigma, dtype=jnp.float64),
        jnp.asarray(sigmah, dtype=jnp.float64),
        jnp.asarray(dsigma, dtype=jnp.float64),
        jnp.asarray(rcrit, dtype=jnp.float64),
        jnp.asarray(dp, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(dq, dtype=jnp.float64),
        jnp.asarray(dtdt, dtype=jnp.float64),
        jnp.asarray(dqdt, dtype=jnp.float64),
        jnp.asarray(dw, dtype=jnp.float64),
        jnp.asarray(dprc, dtype=jnp.float64),
        jnp.asarray(ricclev, dtype=jnp.float64),
        jnp.asarray(ricctot, dtype=jnp.float64),
        jnp.asarray(dcc, dtype=jnp.float64),
        jnp.asarray(dql, dtype=jnp.float64),
        jnp.asarray(dqvi, dtype=jnp.float64),
        jnp.asarray(ga, dtype=jnp.float64),
        jnp.asarray(gascon, dtype=jnp.float64),
        jnp.asarray(rdbrv, dtype=jnp.float64),
        jnp.asarray(tmelt, dtype=jnp.float64),
        jnp.asarray(ra1, dtype=jnp.float64),
        jnp.asarray(ra2, dtype=jnp.float64),
        jnp.asarray(ra4, dtype=jnp.float64),
        jnp.asarray(deltsec2, dtype=jnp.float64),
        jnp.asarray(solar_day, dtype=jnp.float64),
        jnp.asarray(clwcrit1, dtype=jnp.float64),
        jnp.asarray(clwcrit2, dtype=jnp.float64),
        jnp.asarray(clwfac, dtype=jnp.float64),
    )
