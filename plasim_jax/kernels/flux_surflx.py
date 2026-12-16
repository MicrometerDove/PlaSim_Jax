# ---------------------------------------------------------------------------
# Translated by: Gemini 4 Neon (gemini-4-neon)
# Pass: final
# ---------------------------------------------------------------------------
"""LAFT translation of PlaSim flux_surflx (surface fluxes: transfer coeff, stress, shfl, evap)."""

import os
os.environ["JAX_ENABLE_X64"] = "1"
import functools
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

VONKARMAN = 0.4


@functools.partial(
    jax.jit,
    static_argnames=("nhor", "nlev", "nlep", "ntsa", "nstress", "nshfl", "nevap", "ndheat"),
)
def flux_surflx_core(
    nhor, nlev, nlep, ntsa, nstress, nshfl, nevap, ndheat,
    deltsec, deltsec2, akap, ga, gascon, acpd, adv, rdbrv,
    alv, als, tmelt, ra2, ra4,
    sigma, dsigma, dp, dls, dz0, drhs, dwatc,
    dt, dq, du, dv,
    dtdt, dqdt, dudt, dvdt,
    dtsa, dtransh, dtransm,
    dtaux, dtauy, dust3, dshfl, dshdt, dlhfl, dlhdt, devap,
    zumin, vdiff_b, vdiff_c, vdiff_d,
):
    """JIT-compiled GPU-vectorized core for PlaSim surface fluxes.

    Row-major JAX layout: 2D arrays arrive as shape (nlep, nhor),
    1D horizontal arrays as (nhor,), 1D vertical arrays as (nlev,).
    """
    nlev_idx = nlev - 1  # [STATIC-INT] lowest atmospheric level (0-based)
    nlep_idx = nlep - 1  # [STATIC-INT] surface level (0-based)

    dt_bot = dt[nlev_idx, :]
    dt_sfc = dt[nlep_idx, :]
    dq_bot = dq[nlev_idx, :]
    dq_sfc = dq[nlep_idx, :]
    du_bot = du[nlev_idx, :]
    dv_bot = dv[nlev_idx, :]

    zexp = -akap
    sig_bot = sigma[nlev_idx]
    dsig_bot = dsigma[nlev_idx]
    zlnsig = jnp.log(sig_bot)
    rv_ratio_m1 = (1.0 / rdbrv) - 1.0

    # --- Surface air temperature ---
    if ntsa == 1:  # [PY-IF] static switch
        dtsa_new = dt_bot * (sig_bot ** zexp)
    else:
        dtsa_new = dt_bot * (sig_bot ** zexp) * (1.0 + rv_ratio_m1 * dq_bot)

    # --- Squared wind speed, lowest layer height, z/z0 ---
    zabsu2 = jnp.maximum(zumin, du_bot * du_bot + dv_bot * dv_bot)
    znl = -gascon * 0.5 * (dt_bot + dtsa_new) * zlnsig / ga
    zbz0 = znl / dz0

    # --- Bulk Richardson number ---
    if ntsa == 1:  # [PY-IF] static switch
        zri = ga * znl * (dtsa_new - dt_sfc) / (zabsu2 * dtsa_new)
    else:
        zri = (
            ga * znl / (zabsu2 * dtsa_new)
            * (dtsa_new - dt_sfc * (1.0 + rv_ratio_m1 * dq_sfc))
        )

    # --- Stability functions (fully vectorized over all nhor columns) ---
    zkblnz2 = (VONKARMAN / jnp.log(zbz0 + 1.0)) ** 2
    is_unstable = zri <= 0.0

    # Unstable branch (sanitize operands so masked-out entries stay finite)
    neg_zri_safe = jnp.maximum(-1.0 * zri, 0.0)
    zdenom_unst = (
        1.0
        + 3.0 * vdiff_c * vdiff_b * jnp.sqrt(neg_zri_safe * (zbz0 + 1.0)) * zkblnz2
    )
    zrifm_unst = 1.0 - 2.0 * vdiff_b * zri / zdenom_unst

    zdth = -(dtsa_new - dt_sfc * (1.0 + rv_ratio_m1 * dq_sfc))
    zdth_safe = jnp.maximum(zdth, 0.0)
    zrifh_ocean = (
        1.0
        + (0.0016 * (zdth_safe ** (1.0 / 3.0)) / jnp.sqrt(zabsu2) / zkblnz2) ** 1.25
    ) ** 0.8
    zrifh_land = 1.0 - 3.0 * vdiff_b * zri / zdenom_unst
    zrifh_unst = jnp.where(dls < 1.0, zrifh_ocean, zrifh_land)

    # Stable branch (sanitize operand)
    pos_arg_safe = jnp.maximum(1.0 + vdiff_d * zri, 1.0)
    zdenom_st = jnp.sqrt(pos_arg_safe)
    zrifh_st = 1.0 / (1.0 + 3.0 * vdiff_b * zri * zdenom_st)
    zrifm_st = 1.0 / (1.0 + 2.0 * vdiff_b * zri / zdenom_st)

    zrifh = jnp.where(is_unstable, zrifh_unst, zrifh_st)
    zrifm = jnp.where(is_unstable, zrifm_unst, zrifm_st)

    ztrans = jnp.sqrt(zabsu2) * zkblnz2
    dtransh_out = ztrans * zrifh
    dtransm_out = ztrans * zrifm

    zkonst1 = ga * deltsec2 / (gascon * dsig_bot)
    zkonst2 = dsig_bot / deltsec2 / ga

    # Full-array level mask for bottom atmospheric layer (Pattern B: zero scatter)
    k_idx = jnp.arange(dtdt.shape[0])[:, None]
    is_nlev = k_idx == min(nlev_idx, dtdt.shape[0] - 1)

    dtsa_out = dtsa_new
    dtaux_out = dtaux
    dtauy_out = dtauy
    dust3_out = dust3
    dshfl_out = dshfl
    dshdt_out = dshdt
    dlhfl_out = dlhfl
    dlhdt_out = dlhdt
    devap_out = devap

    # --- Surface wind stress (mkstress) ---
    if nstress > 0:  # [PY-IF] static switch
        zkdiff_m = zkonst1 * dtransm_out / dt_sfc
        zun = du_bot / (1.0 + zkdiff_m)
        zvn = dv_bot / (1.0 + zkdiff_m)
        dudt = dudt + jnp.where(is_nlev, ((zun - du[nlev_idx, :]) / deltsec2)[None, :], 0.0)
        dvdt = dvdt + jnp.where(is_nlev, ((zvn - dv[nlev_idx, :]) / deltsec2)[None, :], 0.0)
        zdtdt = (
            -(zun * zun - du_bot * du_bot + zvn * zvn - dv_bot * dv_bot)
            / deltsec2
            * 0.5
            / acpd
            / (1.0 + adv * dq_bot)
        )
        if ndheat > 0:  # [PY-IF] static switch
            dtdt = dtdt + jnp.where(is_nlev, zdtdt[None, :], 0.0)
        dtaux_out = dp * zkonst2 * zkdiff_m * zun
        dtauy_out = dp * zkonst2 * zkdiff_m * zvn
        ust2 = jnp.sqrt(dtaux_out ** 2 + dtauy_out ** 2) * gascon * dt_sfc / dp
        ust1 = jnp.sqrt(jnp.maximum(ust2, 0.0))
        dust3_out = ust1 ** 3

    # --- Surface sensible heat flux (mkshfl) ---
    if nshfl > 0:  # [PY-IF] static switch
        zfac = sig_bot ** zexp
        zkdiff_h = zkonst1 * dtransh_out / dt_sfc
        ztn = (dt_bot + zkdiff_h * dt_sfc) / (1.0 + zkdiff_h * zfac)
        dtdt = dtdt + jnp.where(is_nlev, ((ztn - dt[nlev - 1, :]) / deltsec2)[None, :], 0.0)
        cp_moist = acpd * jnp.maximum(1.0, 1.0 + adv * dq_bot)
        dshfl_out = zkonst2 * zkdiff_h * dp * cp_moist * (ztn * zfac - dt_sfc)
        dshdt_out = -1.0 * zkonst2 * zkdiff_h * dp * cp_moist
        dtsa_out = ztn * zfac

    # --- Surface evaporation and latent heat flux (mkevap) ---
    if nevap > 0:  # [PY-IF] static switch
        zkdiff_q = drhs * zkonst1 * dtransh_out / dt_sfc
        zqn = jnp.maximum(dq_bot, (dq_bot + zkdiff_q * dq_sfc) / (1.0 + zkdiff_q))
        zqn_lim = jnp.minimum(
            zqn, dwatc / deltsec * 1000.0 / dp / zkonst2 + dq_bot
        )
        zqn = jnp.where(dls > 0.0, zqn_lim, zqn)
        dqdt = dqdt + jnp.where(is_nlev, ((zqn - dq[nlev - 1, :]) / deltsec2)[None, :], 0.0)
        devap_out = -dp * zkonst2 / 1000.0 * (zqn - dq_bot)
        is_liq = (dt_sfc > tmelt) | (dls < 0.5)
        lat_heat = jnp.where(is_liq, alv, als)
        dlhfl_out = devap_out * lat_heat * 1000.0
        dlhdt_raw = (
            -1.0 * lat_heat * zkdiff_q * zkonst2 * dp
            * ra2 * (tmelt - ra4) * dq_sfc / ((dt_sfc - ra4) ** 2)
        )
        dlhdt_out = jnp.where(dlhfl_out == 0.0, 0.0, dlhdt_raw)

    return (
        dtdt, dqdt, dudt, dvdt,
        dtsa_out, dtransh_out, dtransm_out,
        dtaux_out, dtauy_out, dust3_out,
        dshfl_out, dshdt_out, dlhfl_out, dlhdt_out, devap_out,
        zumin, vdiff_b, vdiff_c, vdiff_d,
    )


def flux_surflx(
    nhor, nlev, nlep, ntsa, nstress, nshfl, nevap, ndheat,
    deltsec, deltsec2, akap, ga, gascon, acpd, adv, rdbrv,
    alv, als, tmelt, ra2, ra4,
    sigma, dsigma, dp, dls, dz0, drhs, dwatc,
    dt, dq, du, dv,
    dtdt, dqdt, dudt, dvdt,
    dtsa, dtransh, dtransm,
    dtaux, dtauy, dust3, dshfl, dshdt, dlhfl, dlhdt, devap,
    zumin, vdiff_b, vdiff_c, vdiff_d,
):
    """LAFT wrapper for flux_surflx."""
    return flux_surflx_core(
        int(nhor), int(nlev), int(nlep),
        int(ntsa), int(nstress), int(nshfl), int(nevap), int(ndheat),
        jnp.asarray(deltsec, dtype=jnp.float64),
        jnp.asarray(deltsec2, dtype=jnp.float64),
        jnp.asarray(akap, dtype=jnp.float64),
        jnp.asarray(ga, dtype=jnp.float64),
        jnp.asarray(gascon, dtype=jnp.float64),
        jnp.asarray(acpd, dtype=jnp.float64),
        jnp.asarray(adv, dtype=jnp.float64),
        jnp.asarray(rdbrv, dtype=jnp.float64),
        jnp.asarray(alv, dtype=jnp.float64),
        jnp.asarray(als, dtype=jnp.float64),
        jnp.asarray(tmelt, dtype=jnp.float64),
        jnp.asarray(ra2, dtype=jnp.float64),
        jnp.asarray(ra4, dtype=jnp.float64),
        jnp.asarray(sigma, dtype=jnp.float64),
        jnp.asarray(dsigma, dtype=jnp.float64),
        jnp.asarray(dp, dtype=jnp.float64),
        jnp.asarray(dls, dtype=jnp.float64),
        jnp.asarray(dz0, dtype=jnp.float64),
        jnp.asarray(drhs, dtype=jnp.float64),
        jnp.asarray(dwatc, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(dq, dtype=jnp.float64),
        jnp.asarray(du, dtype=jnp.float64),
        jnp.asarray(dv, dtype=jnp.float64),
        jnp.asarray(dtdt, dtype=jnp.float64),
        jnp.asarray(dqdt, dtype=jnp.float64),
        jnp.asarray(dudt, dtype=jnp.float64),
        jnp.asarray(dvdt, dtype=jnp.float64),
        jnp.asarray(dtsa, dtype=jnp.float64),
        jnp.asarray(dtransh, dtype=jnp.float64),
        jnp.asarray(dtransm, dtype=jnp.float64),
        jnp.asarray(dtaux, dtype=jnp.float64),
        jnp.asarray(dtauy, dtype=jnp.float64),
        jnp.asarray(dust3, dtype=jnp.float64),
        jnp.asarray(dshfl, dtype=jnp.float64),
        jnp.asarray(dshdt, dtype=jnp.float64),
        jnp.asarray(dlhfl, dtype=jnp.float64),
        jnp.asarray(dlhdt, dtype=jnp.float64),
        jnp.asarray(devap, dtype=jnp.float64),
        jnp.asarray(zumin, dtype=jnp.float64),
        jnp.asarray(vdiff_b, dtype=jnp.float64),
        jnp.asarray(vdiff_c, dtype=jnp.float64),
        jnp.asarray(vdiff_d, dtype=jnp.float64),
    )
