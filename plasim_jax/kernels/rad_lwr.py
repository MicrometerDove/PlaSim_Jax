"""LAFT JAX translation of plasim_rad::rad_lwr (Sasamori 1968 longwave scheme)."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp

SBK = 5.66999999999999982e-08
ZMMAIR = 0.0289644
ZMMCO2 = 0.0440098
ZPV2PM = ZMMCO2 / ZMMAIR
ZRCO2 = 1.9635
ZRO3 = 2.14
ZFH2O = 0.1
ZFCO2 = 100.0 / ZRCO2
ZFO3 = 100.0 / ZRO3
ZERO_LWR = 1.0e-6


@functools.partial(jax.jit, static_argnames=("nhor", "nlev", "nlep"))
def rad_lwr_core(
    nhor, nlev, nlep,
    sigma, sigmah, dsigma, dp, dls,
    dt, dq, dql, dcc, dqo3, dqco2,
    dftu, dftd, dlwfl,
    ga, clgray, th2oc, tpofmt, acllwr,
):
    """GPU-vectorized longwave radiative transfer using upper-triangular tensor ops."""
    ncol = dp.shape[0]
    nz = min(sigma.shape[0], sigmah.shape[0], dsigma.shape[0], dqo3.shape[0], dqco2.shape[0], dt.shape[0] - 1 if dt.shape[0] > 1 else 1)
    nzp = dftu.shape[0]

    sig = sigma[:nz]
    sigh = sigmah[:nz]
    dsig = dsigma[:nz]

    # Precomputed continuity constants (exact Fortran expressions)
    zao30 = 0.209 * (7.0e-5) ** 0.436
    zco20 = 0.0676 * (0.01022) ** 0.421
    zh2o0a = 0.846 * (3.59e-5) ** 0.243
    zh2o0 = 0.832 * (0.0286) ** 0.26
    zao3c = 0.209 * (0.01 + 7.0e-5) ** 0.436 - zao30 - 0.0212 * jnp.log10(0.01)
    zaco2c = 0.0676 * (1.01022) ** 0.421 - zco20
    zah2oc = 0.846 * (0.01 + 3.59e-5) ** 0.243 - zh2o0a - 0.24 * jnp.log10(0.02)
    zth2oc = 1.0 - (0.832 * (2.0 + 0.0286) ** 0.26 - zh2o0) + 0.1196 * jnp.log(2.0 - 0.6931)

    zps2 = dp * dp

    # --- 1. SBK * T^4 on full and half levels ---
    dt_p = dt[:nz + 1, :] if dt.shape[0] >= nz + 1 else jnp.concatenate([dt[:nz, :], dt[-1:, :]], axis=0)
    zst4 = SBK * (dt_p ** 4)  # (nz+1, ncol)

    if nz >= 2:  # [PY-IF] static vertical count
        d01 = sig[0] - sig[1]
        d01_s = jnp.where(jnp.abs(d01) > 1.0e-30, d01, -1.0)
        zst4h_0 = zst4[0, :] - (zst4[0, :] - zst4[1, :]) * sig[0] / d01_s

        dm = sig[:-1] - sig[1:]
        dm_s = jnp.where(jnp.abs(dm) > 1.0e-30, dm, -1.0)
        w1 = ((sig[:-1] - sigh[:-1]) / dm_s)[:, None]
        w2 = ((sigh[:-1] - sig[1:]) / dm_s)[:, None]
        zst4h_mid = zst4[1:nz, :] * w1 + zst4[:nz - 1, :] * w2

        zst4h_bot_lin = (
            zst4[nz - 1, :]
            + (zst4[nz - 1, :] - zst4[nz - 2, :]) * (1.0 - sig[nz - 1])
            / jnp.where(jnp.abs(sig[nz - 1] - sig[nz - 2]) > 1.0e-30, sig[nz - 1] - sig[nz - 2], 1.0)
        )
        zst4h_nlev_prev = zst4h_mid[-1, :]
        cond_sfc = (zst4[nz - 1, :] - zst4h_nlev_prev) * (zst4[nz - 1, :] - zst4[nz, :]) > 0.0
        zst4h_sfc = jnp.where(cond_sfc, zst4[nz, :], zst4h_bot_lin)
        zst4h = jnp.concatenate([zst4h_0[None, :], zst4h_mid, zst4h_sfc[None, :]], axis=0)
    else:
        zst4h = zst4

    zeps = dls + 0.98 * (1.0 - dls)
    zbu_sfc = zeps * zst4[nz, :]  # level nlep (index nz in 0-based)
    zbd_toa = jnp.zeros((ncol,), dtype=jnp.float64)  # SBK * 0^4

    # --- 2. Layer absorber amounts & cloud transmissivities ---
    zzf1 = sig * dsig / ga / 100000.0
    zzf2 = ZPV2PM * 1.0e-6
    zzf3 = -1.66 * acllwr * 1000.0 * dsig / ga
    zsfac = zzf1[:, None] * zps2[None, :]
    zq = ZFH2O * zsfac * dq[:nz, :]
    zqo3 = ZFO3 * zsfac * dqo3[:nz, :]
    zqco2 = ZFCO2 * zzf2 * zsfac * dqco2[:nz, :]

    exp_arg_cl = jnp.clip(zzf3[:, None] * dql[:nz, :] * dp[None, :], -500.0, 500.0)
    ztaucc0 = jnp.where(
        clgray > 0.0,
        1.0 - dcc[:nz, :] * clgray,
        1.0 - dcc[:nz, :] * (1.0 - jnp.exp(exp_arg_cl)),
    )

    # --- 3. Upper-triangular (nz, nz, ncol) exact cumulative sums & transmissivities ---
    idx = jnp.arange(nz)
    mask_triu = idx[:, None] <= idx[None, :]  # (nz, nz): True for i <= j
    mask_3d = mask_triu[:, :, None]

    zsumwv = jnp.cumsum(jnp.where(mask_3d, zq[None, :, :], 0.0), axis=1)
    zsumo3 = jnp.cumsum(jnp.where(mask_3d, zqo3[None, :, :], 0.0), axis=1)
    zsumco2 = jnp.cumsum(jnp.where(mask_3d, zqco2[None, :, :], 0.0), axis=1)

    wv_pos = jnp.maximum(zsumwv, 0.0)
    o3_pos = jnp.maximum(zsumo3, 0.0)
    co2_pos = jnp.maximum(zsumco2, 0.0)

    # H2O 6.3mu + continuum
    zah2o = jnp.where(
        wv_pos <= 0.01,
        0.846 * (wv_pos + 3.59e-5) ** 0.243 - zh2o0a,
        0.24 * jnp.log10(wv_pos + 0.01) + zah2oc,
    )
    zah2o = jnp.where(
        th2oc > 0.0,
        jnp.minimum(zah2o + (1.0 - jnp.exp(-jnp.clip(th2oc * wv_pos, -500.0, 500.0))), 1.0),
        zah2o,
    )

    # CO2 absorption
    zaco2 = jnp.where(
        co2_pos <= 1.0,
        0.0676 * (co2_pos + 0.01022) ** 0.421 - zco20,
        0.0546 * jnp.log10(jnp.maximum(co2_pos, 1.0e-30)) + zaco2c,
    )

    # H2O overlap in CO2 band (Boer et al. 1984)
    zth2o = jnp.where(
        wv_pos <= 2.0,
        1.0 - (0.832 * (wv_pos + 0.0286) ** 0.26 - zh2o0),
        jnp.maximum(0.0, zth2oc - 0.1196 * jnp.log(jnp.maximum(wv_pos - 0.6931, 1.0e-30))),
    )

    # O3 absorption
    zao3 = jnp.where(
        o3_pos <= 0.01,
        0.209 * (o3_pos + 7.0e-5) ** 0.436 - zao30,
        0.0212 * jnp.log10(jnp.maximum(o3_pos, 1.0e-30)) + zao3c,
    )

    ztaucs = jnp.clip(1.0 - zah2o - zao3 - zaco2 * zth2o, ZERO_LWR, 1.0 - ZERO_LWR)
    ztaucc = jnp.cumprod(jnp.where(mask_3d, ztaucc0[None, :, :], 1.0), axis=1)
    ztau = jnp.where(mask_3d, ztaucs * ztaucc, 0.0)  # (nz, nz, ncol), zero below diagonal

    # --- 4. Effective upward/downward blackbody emissions zbd, zbu ---
    taucs_row0 = ztaucs[0, :, :]  # (nz, ncol)
    tau0_prev = jnp.concatenate(
        [jnp.full((1, ncol), 1.0 - ZERO_LWR, dtype=jnp.float64), taucs_row0[:-1, :]], axis=0
    )
    ztau0 = jnp.clip(taucs_row0 / tau0_prev * ztaucc0 * tpofmt, ZERO_LWR, 1.0 - ZERO_LWR)

    zst4_l = zst4[:nz, :]
    zst4h_u = zst4h[:nz, :]
    zst4h_l = zst4h[1:nz + 1, :]
    extr_cond = (zst4_l - zst4h_u) * (zst4_l - zst4h_l) > 0.0

    zbd_ext = 0.5 * zst4_l + 0.25 * (zst4h_u + zst4h_l)
    zbd_lin = (zst4h_l - ztau0 * zst4h_u) / (1.0 - ztau0) - (zst4h_u - zst4h_l) / jnp.log(ztau0)
    zbd_mid = jnp.where(extr_cond, zbd_ext, zbd_lin)  # (nz, ncol) for levels 1..nz
    zbu_mid = jnp.where(extr_cond, zbd_ext, zst4h_u + zst4h_l - zbd_lin)

    # Assemble full (0..nz+1) emission arrays:
    # zbu levels 1..nz+1 -> shape (nz+1, ncol)
    zbu_1_to_nzp = jnp.concatenate([zbu_mid, zbu_sfc[None, :]], axis=0)
    # zbd levels 0..nz -> shape (nz+1, ncol)
    zbd_0_to_nz = jnp.concatenate([zbd_toa[None, :], zbd_mid], axis=0)

    # --- 5. Flux integration via batched matrix-vector contraction ---
    delta_zbu = zbu_1_to_nzp[1:, :] - zbu_1_to_nzp[:-1, :]  # zbu[j+1] - zbu[j], (nz, ncol)
    zbdl = zbd_0_to_nz[:-1, :] - zbd_0_to_nz[1:, :]         # zbd[i-1] - zbd[i], (nz, ncol)

    # dftu[i] = -zbu[i] - sum_{j>=i} delta_zbu[j] * ztau[i, j]
    dftu_atm = -zbu_mid - jnp.einsum("ijc,jc->ic", ztau, delta_zbu)
    dftu_sfc = -zbu_sfc

    # dftd[0] = zbd[0]; dftd[j+1] = zbd[j] + sum_{i<=j} zbdl[i] * ztau[i, j]
    dftd_add = jnp.einsum("ijc,ic->jc", ztau, zbdl)  # (nz, ncol) for jlep2 = 2..nlep (idx 1..nz)
    dftd_calc = jnp.concatenate(
        [zbd_0_to_nz[0:1, :], zbd_0_to_nz[1:, :] + dftd_add], axis=0
    )  # (nz+1, ncol)

    # Non-black surface reflection correction
    ztausf = ztau[:, -1, :]  # (nz, ncol)
    zeps_refl = (1.0 - zeps) * dftd_calc[nz, :]
    dftu_atm = dftu_atm - ztausf * zeps_refl[None, :]
    dftu_calc = jnp.concatenate([dftu_atm, dftu_sfc[None, :]], axis=0)
    dlwfl_calc = dftu_calc + dftd_calc

    if nzp == nz + 1:  # [PY-IF] standard PlaSim nlep == nlev + 1
        dftu_out, dftd_out, dlwfl_out = dftu_calc, dftd_calc, dlwfl_calc
    elif nzp < nz + 1:
        dftu_out, dftd_out, dlwfl_out = dftu_calc[:nzp, :], dftd_calc[:nzp, :], dlwfl_calc[:nzp, :]
    else:
        pad = jnp.zeros((nzp - (nz + 1), ncol), dtype=jnp.float64)
        dftu_out = jnp.concatenate([dftu_calc, pad], axis=0)
        dftd_out = jnp.concatenate([dftd_calc, pad], axis=0)
        dlwfl_out = jnp.concatenate([dlwfl_calc, pad], axis=0)

    return dftu_out, dftd_out, dlwfl_out, ga, clgray, th2oc, tpofmt, acllwr


def rad_lwr(
    nhor, nlev, nlep,
    sigma, sigmah, dsigma, dp, dls,
    dt, dq, dql, dcc, dqo3, dqco2,
    dftu, dftd, dlwfl,
    ga, clgray, th2oc, tpofmt, acllwr,
):
    """LAFT wrapper for rad_lwr."""
    return rad_lwr_core(
        int(nhor), int(nlev), int(nlep),
        jnp.asarray(sigma, dtype=jnp.float64),
        jnp.asarray(sigmah, dtype=jnp.float64),
        jnp.asarray(dsigma, dtype=jnp.float64),
        jnp.asarray(dp, dtype=jnp.float64),
        jnp.asarray(dls, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(dq, dtype=jnp.float64),
        jnp.asarray(dql, dtype=jnp.float64),
        jnp.asarray(dcc, dtype=jnp.float64),
        jnp.asarray(dqo3, dtype=jnp.float64),
        jnp.asarray(dqco2, dtype=jnp.float64),
        jnp.asarray(dftu, dtype=jnp.float64),
        jnp.asarray(dftd, dtype=jnp.float64),
        jnp.asarray(dlwfl, dtype=jnp.float64),
        jnp.asarray(ga, dtype=jnp.float64),
        jnp.asarray(clgray, dtype=jnp.float64),
        jnp.asarray(th2oc, dtype=jnp.float64),
        jnp.asarray(tpofmt, dtype=jnp.float64),
        jnp.asarray(acllwr, dtype=jnp.float64),
    )
