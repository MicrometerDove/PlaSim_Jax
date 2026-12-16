"""LAFT JAX translation of plasim_rain::rain_mkshallow."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from jax import lax


def _qsat_tetens(t, p_lev, rdbrv, ra1, ra2, ra4, tmelt):
    """Saturation specific humidity with safe Tetens exponent."""
    denom_t = t - ra4
    denom_t_safe = jnp.where(jnp.abs(denom_t) > 1.0e-6, denom_t, 1.0)
    arg = jnp.clip(ra2 * (t - tmelt) / denom_t_safe, -500.0, 500.0)
    p_safe = jnp.where(jnp.abs(p_lev) > 1.0e-12, p_lev, 1.0)
    qs = jnp.minimum(rdbrv * ra1 * jnp.exp(arg) / p_safe, rdbrv)
    zcor = 1.0 / (1.0 - (1.0 / rdbrv - 1.0) * qs)
    return qs * zcor


def _solve_tridiag_std(zf, zkdiff, dsigma):
    """Semi-implicit ECHAM tridiagonal diffusion solver (moisture/momentum/KE)."""
    nz = zf.shape[0]
    if nz == 1:  # [PY-IF] static guard
        return zf
    denom0 = dsigma[0] + zkdiff[0]
    zebs0 = zkdiff[0] / denom0
    zf0 = dsigma[0] * zf[0] / denom0

    if nz > 2:  # [PY-IF] static guard
        def fwd_step(carry, xs):
            zebs_prev, zf_prev, k_prev = carry
            zf_curr, ds_curr, k_curr = xs
            denom = ds_curr + k_curr + k_prev * (1.0 - zebs_prev)
            zebs_curr = k_curr / denom
            zf_new = (zf_curr * ds_curr + k_prev * zf_prev) / denom
            return (zebs_curr, zf_new, k_curr), (zebs_curr, zf_new)

        (zebs_last, zf_last, k_last), (zebs_mid, zf_mid) = lax.scan(
            fwd_step, (zebs0, zf0, zkdiff[0]), (zf[1:-1], dsigma[1:-1], zkdiff[1:nz - 1])
        )
        zebs_all = jnp.concatenate([zebs0[None, :], zebs_mid], axis=0)
        zf_fwd = jnp.concatenate([zf0[None, :], zf_mid], axis=0)
    else:
        zebs_last, zf_last, k_last = zebs0, zf0, zkdiff[0]
        zebs_all = zebs0[None, :]
        zf_fwd = zf0[None, :]

    zf_bot = (zf[-1] * dsigma[-1] + k_last * zf_last) / (dsigma[-1] + k_last * (1.0 - zebs_last))

    def bwd_step(zf_next, xs_b):
        zebs_k, zf_k = xs_b
        zf_sol = zf_k + zebs_k * zf_next
        return zf_sol, zf_sol

    _, zf_upper_rev = lax.scan(bwd_step, zf_bot, (zebs_all[::-1], zf_fwd[::-1]))
    return jnp.concatenate([zf_upper_rev[::-1], zf_bot[None, :]], axis=0)


def _solve_tridiag_temp(zt, zkdiff, dsigma, zskap):
    """Semi-implicit ECHAM tridiagonal diffusion solver for potential temperature."""
    nz = zt.shape[0]
    if nz == 1:  # [PY-IF] static guard
        return zt
    denom0 = dsigma[0] + zkdiff[0] / zskap[0]
    zebs0 = zkdiff[0] / denom0
    zt0 = dsigma[0] * zt[0] / denom0

    if nz > 2:  # [PY-IF] static guard
        def fwd_step(carry, xs):
            zebs_prev, zt_prev, k_prev, sk_prev = carry
            zt_curr, ds_curr, k_curr, sk_curr = xs
            denom = ds_curr + (k_curr + k_prev * (1.0 - zebs_prev / sk_prev)) / sk_curr
            zebs_curr = k_curr / denom
            zt_new = (zt_curr * ds_curr + (k_prev / sk_prev) * zt_prev) / denom
            return (zebs_curr, zt_new, k_curr, sk_curr), (zebs_curr, zt_new)

        (zebs_last, zt_last, k_last, sk_last), (zebs_mid, zt_mid) = lax.scan(
            fwd_step,
            (zebs0, zt0, zkdiff[0], zskap[0]),
            (zt[1:-1], dsigma[1:-1], zkdiff[1:nz - 1], zskap[1:-1]),
        )
        zebs_all = jnp.concatenate([zebs0[None, :], zebs_mid], axis=0)
        zt_fwd = jnp.concatenate([zt0[None, :], zt_mid], axis=0)
    else:
        zebs_last, zt_last, k_last, sk_last = zebs0, zt0, zkdiff[0], zskap[0]
        zebs_all = zebs0[None, :]
        zt_fwd = zt0[None, :]

    zt_bot = (zt[-1] * dsigma[-1] + k_last * zt_last / sk_last) / (
        dsigma[-1] + (k_last / zskap[-1]) * (1.0 - zebs_last / sk_last)
    )

    def bwd_step(zt_next, xs_b):
        zebs_k, zt_k, sk_p = xs_b
        zt_sol = zt_k + zebs_k * zt_next / sk_p
        return zt_sol, zt_sol

    _, zt_upper_rev = lax.scan(bwd_step, zt_bot, (zebs_all[::-1], zt_fwd[::-1], zskap[1:][::-1]))
    return jnp.concatenate([zt_upper_rev[::-1], zt_bot[None, :]], axis=0)


@functools.partial(
    jax.jit,
    static_argnames=("nhor", "nlev", "nlep", "nmoment", "ndheat"),
)
def rain_mkshallow_core(
    nhor, nlev, nlep, nmoment, ndheat,
    sigma, sigmah, dsigma, dp, dt, dq, du, dv,
    pt, pq, rshallow, rlift, rtop,
    pdtdt, pdqdt, dudt, dvdt,
    ga, gascon, acpd, adv, akap, rdbrv, tmelt, ra1, ra2, ra4, deltsec2, pdeepth, rkshallow,
):
    """GPU-vectorized shallow convection semi-implicit vertical diffusion."""
    nz = min(pt.shape[0], pq.shape[0], sigma.shape[0], sigmah.shape[0], dsigma.shape[0], pdtdt.shape[0])
    ncol = dp.shape[0]
    sig = sigma[:nz]
    sigh = sigmah[:nz]
    dsig = dsigma[:nz]
    zt = pt[:nz, :]
    zq = pq[:nz, :]

    kshallow = jnp.rint(rshallow).astype(jnp.int32)
    klift = jnp.rint(rlift).astype(jnp.int32)
    ktop = jnp.rint(rtop).astype(jnp.int32)
    is_sh = kshallow > 0

    zkonst1 = ga * deltsec2 / gascon
    zkonst2 = rkshallow * zkonst1 * ga / gascon
    zskap = jnp.maximum(sig, 1.0e-12) ** akap
    zskaph = jnp.maximum(sigh, 1.0e-12) ** akap

    # Modified ktop according to pdeepth (jlev = 2..nlem in 1-based)
    if nz > 2:  # [PY-IF] static shape
        lev_mid = jnp.arange(2, nz, dtype=jnp.int32)[:, None]  # 2..nlem
        cond_deep = is_sh[None, :] & (dp[None, :] * sig[1:nz - 1, None] < pdeepth)
        kktop = jnp.max(jnp.where(cond_deep, lev_mid, 1), axis=0)
    else:
        kktop = jnp.ones((ncol,), dtype=jnp.int32)
    ktop = jnp.maximum(ktop, kktop)
    rtop_out = ktop.astype(jnp.float64)

    # Diffusion coefficients zkdiff (nz-1, ncol) for jlev = 1..nlem (0..nz-2)
    if nz > 1:  # [PY-IF] static shape
        sig_u = sig[:-1]
        sig_l = sig[1:]
        ds_diff = sig_l - sig_u
        zrdsig = 1.0 / jnp.where(jnp.abs(ds_diff) > 1.0e-30, ds_diff, 1.0)
        zfac = (zkonst2 * sigh[:-1] * sigh[:-1] * zrdsig)[:, None]

        zt_u = zt[:-1, :]
        zt_l = zt[1:, :]
        zq_u = zq[:-1, :]
        zq_l = zq[1:, :]
        ds_u = dsig[:-1, None]
        ds_l = dsig[1:, None]
        denom_th = zt_u * ds_l + zt_l * ds_u
        zrthl = (ds_l + ds_u) / jnp.where(jnp.abs(denom_th) > 1.0e-30, denom_th, 1.0)

        jlev_1b = jnp.arange(1, nz, dtype=jnp.int32)[:, None]  # 1..nlem
        in_cloud = is_sh[None, :] & (jlev_1b >= ktop[None, :]) & (jlev_1b < klift[None, :])
        at_top = is_sh[None, :] & ((jlev_1b + 1) == ktop[None, :])

        zzqs = _qsat_tetens(zt_u, dp[None, :] * sig_u[:, None], rdbrv, ra1, ra2, ra4, tmelt)
        zzqsp = _qsat_tetens(zt_l, dp[None, :] * sig_l[:, None], rdbrv, ra1, ra2, ra4, tmelt)
        zrh = zq_u / jnp.where(jnp.abs(zzqs) > 1.0e-30, zzqs, 1.0)
        zrhp = zq_l / jnp.where(jnp.abs(zzqsp) > 1.0e-30, zzqsp, 1.0)
        zzf = jnp.abs((zrh - 0.8) / 0.2 * (zrhp - zrh))

        k_base = zfac * zrthl * zrthl
        zkdiff = jnp.where(in_cloud, k_base, 0.0)
        zkdiff = jnp.where(at_top, k_base * zzf, zkdiff)
        zkdiff_active = jnp.where(is_sh[None, :], zkdiff, 0.0)

        # 1a. Moisture diffusion
        zqn = _solve_tridiag_std(zq, zkdiff_active, dsig)
        pdqdt_calc = jnp.where(is_sh[None, :], (zqn - zq) / deltsec2, 0.0)

        # 2b. Potential temperature diffusion
        zkdiff_t = zkdiff_active * zskaph[:-1, None]
        ztn = _solve_tridiag_temp(zt, zkdiff_t, dsig, zskap)
        pdtdt_calc = jnp.where(is_sh[None, :], (ztn - zt) / deltsec2, 0.0)

        # 3. Momentum mixing (optional)
        if nmoment == 1:  # [PY-IF] static switch
            zu = du[:nz, :]
            zv = dv[:nz, :]
            zun = _solve_tridiag_std(zu, zkdiff_t, dsig)
            zvn = _solve_tridiag_std(zv, zkdiff_t, dsig)
            zdudt_m = jnp.where(is_sh[None, :], (zun - zu) / deltsec2, 0.0)
            zdvdt_m = jnp.where(is_sh[None, :], (zvn - zv) / deltsec2, 0.0)
            dudt = dudt + jnp.concatenate([zdudt_m, jnp.zeros_like(dudt[nz:, :])], axis=0)
            dvdt = dvdt + jnp.concatenate([zdvdt_m, jnp.zeros_like(dvdt[nz:, :])], axis=0)
            if ndheat > 0:  # [PY-IF] static switch
                zke = 0.5 * (zu * zu + zv * zv)
                zken = _solve_tridiag_std(zke, zkdiff_t, dsig)
                zdtdt_ke = jnp.where(
                    is_sh[None, :],
                    -(
                        (zun * zun - zu * zu + zvn * zvn - zv * zv) / deltsec2
                        - (zken - zke) / deltsec2
                    )
                    * 0.5
                    / acpd
                    / (1.0 + adv * dq[:nz, :]),
                    0.0,
                )
                pdtdt_calc = pdtdt_calc + zdtdt_ke
    else:
        pdqdt_calc = jnp.zeros((nz, ncol), dtype=jnp.float64)
        pdtdt_calc = jnp.zeros((nz, ncol), dtype=jnp.float64)

    pdtdt_out = jnp.concatenate([pdtdt_calc, jnp.zeros_like(pdtdt[nz:, :])], axis=0)
    pdqdt_out = jnp.concatenate([pdqdt_calc, jnp.zeros_like(pdqdt[nz:, :])], axis=0)

    return (
        rtop_out, pdtdt_out, pdqdt_out, dudt, dvdt,
        ga, gascon, acpd, adv, akap, rdbrv, tmelt, ra1, ra2, ra4, deltsec2, pdeepth, rkshallow,
    )


def rain_mkshallow(
    nhor, nlev, nlep, nmoment, ndheat,
    sigma, sigmah, dsigma, dp, dt, dq, du, dv,
    pt, pq, rshallow, rlift, rtop,
    pdtdt, pdqdt, dudt, dvdt,
    ga, gascon, acpd, adv, akap, rdbrv, tmelt, ra1, ra2, ra4, deltsec2, pdeepth, rkshallow,
):
    """LAFT wrapper for rain_mkshallow."""
    return rain_mkshallow_core(
        int(nhor), int(nlev), int(nlep), int(nmoment), int(ndheat),
        jnp.asarray(sigma, dtype=jnp.float64),
        jnp.asarray(sigmah, dtype=jnp.float64),
        jnp.asarray(dsigma, dtype=jnp.float64),
        jnp.asarray(dp, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(dq, dtype=jnp.float64),
        jnp.asarray(du, dtype=jnp.float64),
        jnp.asarray(dv, dtype=jnp.float64),
        jnp.asarray(pt, dtype=jnp.float64),
        jnp.asarray(pq, dtype=jnp.float64),
        jnp.asarray(rshallow, dtype=jnp.float64),
        jnp.asarray(rlift, dtype=jnp.float64),
        jnp.asarray(rtop, dtype=jnp.float64),
        jnp.asarray(pdtdt, dtype=jnp.float64),
        jnp.asarray(pdqdt, dtype=jnp.float64),
        jnp.asarray(dudt, dtype=jnp.float64),
        jnp.asarray(dvdt, dtype=jnp.float64),
        jnp.asarray(ga, dtype=jnp.float64),
        jnp.asarray(gascon, dtype=jnp.float64),
        jnp.asarray(acpd, dtype=jnp.float64),
        jnp.asarray(adv, dtype=jnp.float64),
        jnp.asarray(akap, dtype=jnp.float64),
        jnp.asarray(rdbrv, dtype=jnp.float64),
        jnp.asarray(tmelt, dtype=jnp.float64),
        jnp.asarray(ra1, dtype=jnp.float64),
        jnp.asarray(ra2, dtype=jnp.float64),
        jnp.asarray(ra4, dtype=jnp.float64),
        jnp.asarray(deltsec2, dtype=jnp.float64),
        jnp.asarray(pdeepth, dtype=jnp.float64),
        jnp.asarray(rkshallow, dtype=jnp.float64),
    )
