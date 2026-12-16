"""LAFT JAX translation of plasim_rain::rain_mkrain (phase change + evaporation)."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from jax import lax


@functools.partial(jax.jit, static_argnames=("nhor", "nlev", "nlep", "nevapprec"))
def rain_mkrain_core(
    nhor, nlev, nlep, nevapprec,
    sigma, dsigma, dp, dt, dq,
    dprcl, dprll, dprscl, dprsll,
    dtdt, dqdt, dprc, dprl, dprs,
    ga, acpd, adv, rdbrv, alv, als, tmelt, ra1, ra2, ra4, deltsec2, gamma_ev,
):
    """GPU-vectorized falling rain/snow phase change and sub-cloud evaporation."""
    ncol = dp.shape[0]
    nz = min(sigma.shape[0], dsigma.shape[0], dprcl.shape[0], dprll.shape[0], dt.shape[0])
    dt_sfc = dt[nz, :] if dt.shape[0] > nz else dt[nz - 1, :]
    k_idx = jnp.arange(nz, dtype=jnp.int32)

    def fall_step(carry, xs):
        zprc, zprl, zprsc, zprsl = carry
        k, sig_k, dsig_k, dt_k, dq_k, dtdt_k, dqdt_k, prcl_k, prll_k, prscl_k, prsll_k = xs

        zprc = zprc + prcl_k - prscl_k
        zprl = zprl + prll_k - prsll_k
        zprsc = zprsc + prscl_k
        zprsl = zprsl + prsll_k

        zlcp = (als - alv) / (acpd * (1.0 + adv * dq_k))
        dsig_s = jnp.where(jnp.abs(dsig_k) > 1.0e-30, dsig_k, 1.0)

        # Level temperature melting / freezing
        melt1 = ((zprsc + zprsl) > 0.0) & (dt_k > tmelt)
        frz1 = (~melt1) & ((zprc + zprl) > 0.0) & (dt_k <= tmelt)
        zdtdt_k = jnp.where(
            melt1, -(zprsc + zprsl) / dsig_s * zlcp,
            jnp.where(frz1, (zprc + zprl) / dsig_s * zlcp, 0.0),
        )
        zprc_n = jnp.where(melt1, zprsc + zprc, jnp.where(frz1, 0.0, zprc))
        zprl_n = jnp.where(melt1, zprsl + zprl, jnp.where(frz1, 0.0, zprl))
        zprsc_n = jnp.where(melt1, 0.0, jnp.where(frz1, zprc + zprsc, zprsc))
        zprsl_n = jnp.where(melt1, 0.0, jnp.where(frz1, zprl + zprsl, zprsl))
        zprc, zprl, zprsc, zprsl = zprc_n, zprl_n, zprsc_n, zprsl_n

        # Surface temperature melting / freezing at bottom atmospheric layer (k == nz - 1)
        is_bot = k == (nz - 1)
        melt2 = is_bot & ((zprsc + zprsl) > 0.0) & (dt_sfc > tmelt)
        frz2 = is_bot & (~melt2) & ((zprc + zprl) > 0.0) & (dt_sfc <= tmelt)
        zdtdt_k = zdtdt_k + jnp.where(
            melt2, -(zprsc + zprsl) / dsig_s * zlcp,
            jnp.where(frz2, (zprc + zprl) / dsig_s * zlcp, 0.0),
        )
        zprc_n2 = jnp.where(melt2, zprsc + zprc, jnp.where(frz2, 0.0, zprc))
        zprl_n2 = jnp.where(melt2, zprsl + zprl, jnp.where(frz2, 0.0, zprl))
        zprsc_n2 = jnp.where(melt2, 0.0, jnp.where(frz2, zprc + zprsc, zprsc))
        zprsl_n2 = jnp.where(melt2, 0.0, jnp.where(frz2, zprl + zprsl, zprsl))
        zprc, zprl, zprsc, zprsl = zprc_n2, zprl_n2, zprsc_n2, zprsl_n2

        zdqdtl_k = jnp.zeros((ncol,), dtype=jnp.float64)
        zdqdts_k = jnp.zeros((ncol,), dtype=jnp.float64)

        if nevapprec == 1:  # [PY-IF] static switch
            zq_k = dq_k + dqdt_k * deltsec2
            zt_k = dt_k + dtdt_k * deltsec2
            dt_r = zt_k - ra4
            dt_rs = jnp.where(jnp.abs(dt_r) > 1.0e-6, dt_r, 1.0)
            p_l = dp * sig_k
            p_ls = jnp.where(jnp.abs(p_l) > 1.0e-12, p_l, 1.0)
            zqsat = jnp.minimum(rdbrv * ra1 * jnp.exp(jnp.clip(ra2 * (zt_k - tmelt) / dt_rs, -500.0, 500.0)) / p_ls, rdbrv)
            zcor = 1.0 / (1.0 - (1.0 / rdbrv - 1.0) * zqsat)
            zqsat = jnp.maximum(zqsat * zcor, 0.0)
            subsat = zq_k < zqsat

            zlcpe_l = alv / (acpd * (1.0 + adv * dq_k))
            den_l = 1.0 + zlcpe_l * ra2 * (tmelt - ra4) * zqsat * zcor / (dt_rs * dt_rs)
            ev_rate_l = gamma_ev * (zqsat - zq_k) * dsig_k / deltsec2 / jnp.where(jnp.abs(den_l) > 1.0e-12, den_l, 1.0)

            m_prl = subsat & (zprl > 0.0)
            dq_ev = jnp.where(m_prl, jnp.minimum(ev_rate_l, zprl), 0.0)
            zprl = zprl - dq_ev
            zdtdt_k = zdtdt_k - (dq_ev / dsig_s) * zlcpe_l
            zdqdtl_k = zdqdtl_k + (dq_ev / dsig_s)

            m_prc = subsat & (zprc > 0.0)
            dq_ev = jnp.where(m_prc, jnp.minimum(ev_rate_l, zprc), 0.0)
            zprc = zprc - dq_ev
            zdtdt_k = zdtdt_k - (dq_ev / dsig_s) * zlcpe_l
            zdqdtl_k = zdqdtl_k + (dq_ev / dsig_s)

            zlcpe_s = als / (acpd * (1.0 + adv * dq_k))
            den_s = 1.0 + zlcpe_s * ra2 * (tmelt - ra4) * zqsat * zcor / (dt_rs * dt_rs)
            ev_rate_s = gamma_ev * (zqsat - zq_k) * dsig_k / deltsec2 / jnp.where(jnp.abs(den_s) > 1.0e-12, den_s, 1.0)

            m_prsl = subsat & (zprsl > 0.0)
            dq_ev = jnp.where(m_prsl, jnp.minimum(ev_rate_s, zprsl), 0.0)
            zprsl = zprsl - dq_ev
            zdtdt_k = zdtdt_k - (dq_ev / dsig_s) * zlcpe_s
            zdqdts_k = zdqdts_k + (dq_ev / dsig_s)

            m_prsc = subsat & (zprsc > 0.0)
            dq_ev = jnp.where(m_prsc, jnp.minimum(ev_rate_s, zprsc), 0.0)
            zprsc = zprsc - dq_ev
            zdtdt_k = zdtdt_k - (dq_ev / dsig_s) * zlcpe_s
            zdqdts_k = zdqdts_k + (dq_ev / dsig_s)

        return (zprc, zprl, zprsc, zprsl), (zdtdt_k, zdqdtl_k, zdqdts_k)

    z0 = jnp.zeros((ncol,), dtype=jnp.float64)
    (zprc, zprl, zprsc, zprsl), (zdtdt_all, zdqdtl_all, zdqdts_all) = lax.scan(
        fall_step,
        (z0, z0, z0, z0),
        (
            k_idx, sigma[:nz], dsigma[:nz],
            dt[:nz, :], dq[:nz, :], dtdt[:nz, :], dqdt[:nz, :],
            dprcl[:nz, :], dprll[:nz, :], dprscl[:nz, :], dprsll[:nz, :],
        ),
    )

    dprc_out = (zprc + zprsc) * dp / ga / 1000.0
    dprl_out = (zprl + zprsl) * dp / ga / 1000.0
    dprs_out = (zprsc + zprsl) * dp / ga / 1000.0

    dqdt = dqdt + jnp.concatenate([zdqdtl_all + zdqdts_all, jnp.zeros_like(dqdt[nz:, :])], axis=0)
    dtdt = dtdt + jnp.concatenate([zdtdt_all, jnp.zeros_like(dtdt[nz:, :])], axis=0)

    return (
        dtdt, dqdt, dprc_out, dprl_out, dprs_out,
        ga, acpd, adv, rdbrv, alv, als, tmelt, ra1, ra2, ra4, deltsec2, gamma_ev,
    )


def rain_mkrain(
    nhor, nlev, nlep, nevapprec,
    sigma, dsigma, dp, dt, dq,
    dprcl, dprll, dprscl, dprsll,
    dtdt, dqdt, dprc, dprl, dprs,
    ga, acpd, adv, rdbrv, alv, als, tmelt, ra1, ra2, ra4, deltsec2, gamma_ev,
):
    """LAFT wrapper for rain_mkrain."""
    return rain_mkrain_core(
        int(nhor), int(nlev), int(nlep), int(nevapprec),
        jnp.asarray(sigma, dtype=jnp.float64),
        jnp.asarray(dsigma, dtype=jnp.float64),
        jnp.asarray(dp, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(dq, dtype=jnp.float64),
        jnp.asarray(dprcl, dtype=jnp.float64),
        jnp.asarray(dprll, dtype=jnp.float64),
        jnp.asarray(dprscl, dtype=jnp.float64),
        jnp.asarray(dprsll, dtype=jnp.float64),
        jnp.asarray(dtdt, dtype=jnp.float64),
        jnp.asarray(dqdt, dtype=jnp.float64),
        jnp.asarray(dprc, dtype=jnp.float64),
        jnp.asarray(dprl, dtype=jnp.float64),
        jnp.asarray(dprs, dtype=jnp.float64),
        jnp.asarray(ga, dtype=jnp.float64),
        jnp.asarray(acpd, dtype=jnp.float64),
        jnp.asarray(adv, dtype=jnp.float64),
        jnp.asarray(rdbrv, dtype=jnp.float64),
        jnp.asarray(alv, dtype=jnp.float64),
        jnp.asarray(als, dtype=jnp.float64),
        jnp.asarray(tmelt, dtype=jnp.float64),
        jnp.asarray(ra1, dtype=jnp.float64),
        jnp.asarray(ra2, dtype=jnp.float64),
        jnp.asarray(ra4, dtype=jnp.float64),
        jnp.asarray(deltsec2, dtype=jnp.float64),
        jnp.asarray(gamma_ev, dtype=jnp.float64),
    )
