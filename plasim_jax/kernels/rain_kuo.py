"""LAFT JAX translation of plasim_rain::rain_kuo (Kuo cumulus convection)."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from jax import lax

from .rain_mkshallow import rain_mkshallow_core


def _qsat_pair(t, p_lev, rdbrv, ra1, ra2, ra4, tmelt):
    """Compute (qsat, zcor) with Tetens formula guarded for finite evaluation."""
    dt_ra4 = t - ra4
    dt_safe = jnp.where(jnp.abs(dt_ra4) > 1.0e-6, dt_ra4, 1.0)
    arg = jnp.clip(ra2 * (t - tmelt) / dt_safe, -500.0, 500.0)
    p_safe = jnp.where(jnp.abs(p_lev) > 1.0e-12, p_lev, 1.0)
    qs = jnp.minimum(rdbrv * ra1 * jnp.exp(arg) / p_safe, rdbrv)
    zcor = 1.0 / (1.0 - (1.0 / rdbrv - 1.0) * qs)
    return qs * zcor, zcor


def _condense_2iter(zt_in, zq_in, zqsnl_in, zcor_in, p_lev, acpd, adv, rdbrv, alv, als, tmelt, ra1, ra2, ra4):
    """Two-iteration moist adiabatic condensation preserving exact PlaSim order."""
    zlcp = jnp.where(zt_in < tmelt, als, alv) / (acpd * (1.0 + adv * zq_in))
    d1 = zt_in - ra4
    d1_s = jnp.where(jnp.abs(d1) > 1.0e-6, d1, 1.0)
    zdqsdt = ra2 * (tmelt - ra4) * zqsnl_in * zcor_in / (d1_s * d1_s)
    den1 = 1.0 + zlcp * zdqsdt
    zrain = (zq_in - zqsnl_in) / jnp.where(jnp.abs(den1) > 1.0e-12, den1, 1.0)
    zt1 = zt_in + zlcp * zrain
    zq1 = zq_in - zrain

    zqsnl2, zcor2 = _qsat_pair(zt1, p_lev, rdbrv, ra1, ra2, ra4, tmelt)
    d2 = zt1 - ra4
    d2_s = jnp.where(jnp.abs(d2) > 1.0e-6, d2, 1.0)
    zdqsdt2 = ra2 * (tmelt - ra4) * zqsnl2 * zcor2 / (d2_s * d2_s)
    den2 = 1.0 + zlcp * zdqsdt2
    zrain2 = (zq1 - zqsnl2) / jnp.where(jnp.abs(den2) > 1.0e-12, den2, 1.0)
    zt2 = zt1 + zlcp * zrain2
    zq2 = zq1 - zrain2
    return zt2, zq2, zqsnl2, zcor2


@functools.partial(
    jax.jit,
    static_argnames=("nhor", "nlev", "nlep", "ncsurf", "kbeta", "nbeta", "nshallow", "nmoment", "ndheat"),
)
def rain_kuo_core(
    nhor, nlev, nlep, ncsurf, kbeta, nbeta, nshallow, nmoment, ndheat,
    sigma, sigmah, dsigma, dp, dt, dq, du, dv, dqt,
    dtdt, dqdt, dudt, dvdt, dprcl, dprscl, ricclev, ricctot,
    ga, gascon, acpd, adv, akap, rdbrv, alv, als, tmelt, ra1, ra2, ra4,
    deltsec2, rhbeta, rbeta, pdeep, pdeepth, rkshallow,
):
    """GPU-vectorized Kuo deep + shallow cumulus convection scheme."""
    ncol = dp.shape[0]
    nz = min(sigma.shape[0], sigmah.shape[0], dsigma.shape[0], dqt.shape[0], dt.shape[0])
    sig = sigma[:nz]
    dsig = dsigma[:nz]

    zdqtot = (dqt[:nz, :] + dqdt[:nz, :]) * deltsec2
    zqe = dq[:nz, :] + dqdt[:nz, :] * deltsec2
    zte = dt[:nz, :] + dtdt[:nz, :] * deltsec2
    zalcpe = alv / (acpd * (1.0 + adv * dq[:nz, :]))
    zacpe = acpd * (1.0 + adv * dq[:nz, :])
    zale = jnp.full((nz, ncol), alv, dtype=jnp.float64)

    ilift = jnp.full((ncol,), -1, dtype=jnp.int32)
    itop = jnp.full((ncol,), -1, dtype=jnp.int32)
    ztp = jnp.zeros((ncol,), dtype=jnp.float64)
    zqp = jnp.zeros((ncol,), dtype=jnp.float64)
    zi = jnp.zeros((ncol,), dtype=jnp.float64)
    zpt = jnp.zeros((ncol,), dtype=jnp.float64)
    zpq = jnp.zeros((ncol,), dtype=jnp.float64)
    zbeta = jnp.zeros((ncol,), dtype=jnp.float64)
    zpbeta = jnp.zeros((ncol,), dtype=jnp.float64)
    zdqdt_bot = jnp.zeros((ncol,), dtype=jnp.float64)
    zdtdt_bot = jnp.zeros((ncol,), dtype=jnp.float64)

    # --- Step 2a: Surface lifting level ---
    if ncsurf == 1:  # [PY-IF] static switch
        zfac_s = jnp.maximum(sig[nz - 1], 1.0e-12) ** akap
        dt_sfc = dt[nz, :] if dt.shape[0] > nz else dt[nz - 1, :]
        dq_sfc = dq[nz, :] if dq.shape[0] > nz else dq[nz - 1, :]
        ztnew0 = dt_sfc * zfac_s
        cond_a = (zdqtot[nz - 1, :] > 0.0) & (ztnew0 > zte[nz - 1, :])

        p_bot = dp * sig[nz - 1]
        zqsnl_e, _ = _qsat_pair(zte[nz - 1, :], p_bot, rdbrv, ra1, ra2, ra4, tmelt)
        zqnew0 = dq_sfc * jnp.minimum(1.0, zqe[nz - 1, :] / jnp.where(jnp.abs(zqsnl_e) > 1.0e-30, zqsnl_e, 1.0))

        zqsnl_p, zcor_p = _qsat_pair(ztnew0, p_bot, rdbrv, ra1, ra2, ra4, tmelt)
        hit_s = cond_a & (zqsnl_p < zqnew0)

        zt_c, zq_c, _, _ = _condense_2iter(
            ztnew0, zqnew0, zqsnl_p, zcor_p, p_bot, acpd, adv, rdbrv, alv, als, tmelt, ra1, ra2, ra4
        )
        zqsa_b, _ = _qsat_pair(zte[nz - 1, :], p_bot, rdbrv, ra1, ra2, ra4, tmelt)
        dq_b = jnp.maximum(zqsa_b - zqe[nz - 1, :], 0.0)
        dt_b = zt_c - zte[nz - 1, :]

        ilift = jnp.where(hit_s, nz + 1, ilift)
        itop = jnp.where(hit_s, nz, itop)
        ztp = jnp.where(hit_s, zt_c, ztp)
        zqp = jnp.where(hit_s, zq_c, zqp)
        zdqdt_bot = jnp.where(hit_s, dq_b, zdqdt_bot)
        zdtdt_bot = jnp.where(hit_s, dt_b, zdtdt_bot)
        zpt = jnp.where(hit_s, dt_b * dsig[nz - 1] * zacpe[nz - 1, :], zpt)
        zpq = jnp.where(hit_s, dq_b * dsig[nz - 1] * zale[nz - 1, :], zpq)
        if kbeta > 0:  # [PY-IF] static switch
            zbeta = jnp.where(
                hit_s,
                jnp.minimum(1.0, zqe[nz - 1, :] / jnp.where(jnp.abs(zqsa_b) > 1.0e-30, zqsa_b, 1.0)) * dsig[nz - 1],
                zbeta,
            )
            zpbeta = jnp.where(hit_s, dsig[nz - 1], zpbeta)
        zi = jnp.where(hit_s, zdqtot[nz - 1, :] * dsig[nz - 1] * zale[nz - 1, :], zi)

    # --- Step 2b: Free atmosphere lifting level search (jlev = nlem..1 -> 0-based nz-2..0) ---
    if nz > 1:  # [PY-IF] static shape
        k_1b_rev = jnp.arange(nz - 1, 0, -1, dtype=jnp.int32)  # nlem..1
        sig_k_rev = sig[:-1][::-1]
        sig_kp_rev = sig[1:][::-1]
        dsig_k_rev = dsig[:-1][::-1]
        dsig_kp_rev = dsig[1:][::-1]
        zte_k_rev = zte[:-1, :][::-1]
        zte_kp_rev = zte[1:, :][::-1]
        zqe_k_rev = zqe[:-1, :][::-1]
        zqe_kp_rev = zqe[1:, :][::-1]
        zdqtot_k_rev = zdqtot[:-1, :][::-1]
        zdqtot_kp_rev = zdqtot[1:, :][::-1]
        zacpe_k_rev = zacpe[:-1, :][::-1]
        zacpe_kp_rev = zacpe[1:, :][::-1]
        zale_k_rev = zale[:-1, :][::-1]
        zale_kp_rev = zale[1:, :][::-1]

        def lift_step(carry, xs):
            ilift_c, itop_c, ztp_c, zqp_c, zpt_c, zpq_c, zbeta_c, zpbeta_c, zi_c = carry
            (
                jlev_1b, sk, skp, dsk, dskp,
                tek, tekp, qek, qekp, dqtotk, dqtotkp, acpek, acpekp, alek, alekp,
            ) = xs
            jlep_1b = jlev_1b + 1
            zfac = (jnp.maximum(sk, 1.0e-12) / jnp.maximum(skp, 1.0e-12)) ** akap
            elig = (ilift_c == -1) & (dqtotkp > 0.0)

            ztnew0 = tekp * zfac
            zqnew0 = qekp
            p_k = dp * sk
            p_kp = dp * skp
            zqsnl0, zcor0 = _qsat_pair(ztnew0, p_k, rdbrv, ra1, ra2, ra4, tmelt)
            sup = elig & (zqsnl0 < zqnew0)

            zt_c, zq_c, _, zcor_after = _condense_2iter(
                ztnew0, zqnew0, zqsnl0, zcor0, p_k, acpd, adv, rdbrv, alv, als, tmelt, ra1, ra2, ra4
            )
            hit = sup & (zt_c > tek)

            zqsa, _ = _qsat_pair(tek, p_k, rdbrv, ra1, ra2, ra4, tmelt)
            dq_k = jnp.maximum(zqsa - qek, 0.0)
            dt_k = zt_c - tek

            zpt_hit = dt_k * dsk * acpek
            zpq_hit = dq_k * dsk * alek
            zb_hit = jnp.minimum(1.0, qek / jnp.where(jnp.abs(zqsa) > 1.0e-30, zqsa, 1.0)) * dsk
            zpb_hit = jnp.full((ncol,), dsk, dtype=jnp.float64)

            # Check if lifting level jlep itself is supersaturated (preserving exact upstream zcor_after!)
            zqsnl_lp, _ = _qsat_pair(tekp, p_kp, rdbrv, ra1, ra2, ra4, tmelt)
            hit_lp = hit & (qekp > zqsnl_lp)
            zt_lp, zq_lp, zqsnl_lp2, _ = _condense_2iter(
                tekp, qekp, zqsnl_lp, zcor_after, p_kp, acpd, adv, rdbrv, alv, als, tmelt, ra1, ra2, ra4
            )
            dq_kp = jnp.where(hit_lp, jnp.maximum(zq_lp - qekp, 0.0), 0.0)
            dt_kp = jnp.where(hit_lp, zt_lp - tekp, 0.0)

            zpt_hit = jnp.where(hit_lp, dt_kp * dskp * acpekp + zpt_hit, zpt_hit)
            zpq_hit = jnp.where(hit_lp, dq_kp * dskp * alekp + zpq_hit, zpq_hit)
            if kbeta > 0:  # [PY-IF] static switch
                zb_hit = jnp.where(
                    hit_lp,
                    jnp.minimum(1.0, qekp / jnp.where(jnp.abs(zqsnl_lp2) > 1.0e-30, zqsnl_lp2, 1.0)) * dskp + zb_hit,
                    zb_hit,
                )
                zpb_hit = jnp.where(hit_lp, dskp + zpb_hit, zpb_hit)
            zi_hit = dqtotk * dsk * alek + dqtotkp * dskp * alekp

            ilift_n = jnp.where(hit, jlep_1b, ilift_c)
            itop_n = jnp.where(hit, jlev_1b, itop_c)
            ztp_n = jnp.where(hit, zt_c, ztp_c)
            zqp_n = jnp.where(hit, zq_c, zqp_c)
            zpt_n = jnp.where(hit, zpt_hit, zpt_c)
            zpq_n = jnp.where(hit, zpq_hit, zpq_c)
            zbeta_n = jnp.where(hit & (kbeta > 0), zb_hit, zbeta_c)
            zpbeta_n = jnp.where(hit & (kbeta > 0), zpb_hit, zpbeta_c)
            zi_n = jnp.where(hit, zi_hit, zi_c)

            out_k = (jnp.where(hit, dq_k, 0.0), jnp.where(hit, dt_k, 0.0), dq_kp, dt_kp)
            return (ilift_n, itop_n, ztp_n, zqp_n, zpt_n, zpq_n, zbeta_n, zpbeta_n, zi_n), out_k

        carry2, out2_rev = lax.scan(
            lift_step,
            (ilift, itop, ztp, zqp, zpt, zpq, zbeta, zpbeta, zi),
            (
                k_1b_rev, sig_k_rev, sig_kp_rev, dsig_k_rev, dsig_kp_rev,
                zte_k_rev, zte_kp_rev, zqe_k_rev, zqe_kp_rev,
                zdqtot_k_rev, zdqtot_kp_rev, zacpe_k_rev, zacpe_kp_rev, zale_k_rev, zale_kp_rev,
            ),
        )
        ilift, itop, ztp, zqp, zpt, zpq, zbeta, zpbeta, zi = carry2
        dq_k2 = out2_rev[0][::-1]   # (nz-1, ncol) for 0..nz-2
        dt_k2 = out2_rev[1][::-1]
        dq_kp2 = out2_rev[2][::-1]  # (nz-1, ncol) for 1..nz-1
        dt_kp2 = out2_rev[3][::-1]

        zdqdt_2 = jnp.concatenate([dq_k2, zdqdt_bot[None, :]], axis=0) + jnp.concatenate(
            [jnp.zeros((1, ncol), dtype=jnp.float64), dq_kp2], axis=0
        )
        zdtdt_2 = jnp.concatenate([dt_k2, zdtdt_bot[None, :]], axis=0) + jnp.concatenate(
            [jnp.zeros((1, ncol), dtype=jnp.float64), dt_kp2], axis=0
        )

        # --- Step 3: Search for top level (jlev = nlem..1 -> 0-based nz-2..0) ---
        def top_step(carry, xs):
            itop_c, ztp_c, zqp_c, zpt_c, zpq_c, zbeta_c, zpbeta_c, zi_c = carry
            jlev_1b, sk, skp, dsk, tek, qek, dqtotk, acpek, alek, dq_cur, dt_cur = xs
            jlep_1b = jlev_1b + 1
            zfac = (jnp.maximum(sk, 1.0e-12) / jnp.maximum(skp, 1.0e-12)) ** akap
            elig = jlep_1b == itop_c

            ztnew0 = ztp_c * zfac
            zqnew0 = zqp_c
            p_k = dp * sk
            zqsnl0, zcor0 = _qsat_pair(ztnew0, p_k, rdbrv, ra1, ra2, ra4, tmelt)
            sup = elig & (zqsnl0 < zqnew0)

            zt_c, zq_c, _, _ = _condense_2iter(
                ztnew0, zqnew0, zqsnl0, zcor0, p_k, acpd, adv, rdbrv, alv, als, tmelt, ra1, ra2, ra4
            )
            hit = sup & (zt_c > tek)

            zqsa, _ = _qsat_pair(tek, p_k, rdbrv, ra1, ra2, ra4, tmelt)
            dq_k = jnp.maximum(zqsa - qek, 0.0)
            dt_k = zt_c - tek

            itop_n = jnp.where(hit, jlev_1b, itop_c)
            ztp_n = jnp.where(hit, zt_c, ztp_c)
            zqp_n = jnp.where(hit, zq_c, zqp_c)
            zpt_n = jnp.where(hit, dt_k * dsk * acpek + zpt_c, zpt_c)
            zpq_n = jnp.where(hit, dq_k * dsk * alek + zpq_c, zpq_c)
            zbeta_n = jnp.where(
                hit & (kbeta > 0),
                jnp.minimum(1.0, qek / jnp.where(jnp.abs(zqsa) > 1.0e-30, zqsa, 1.0)) * dsk + zbeta_c,
                zbeta_c,
            )
            zpbeta_n = jnp.where(hit & (kbeta > 0), zpbeta_c + dsk, zpbeta_c)
            zi_n = jnp.where(hit, dqtotk * dsk * alek + zi_c, zi_c)

            return (itop_n, ztp_n, zqp_n, zpt_n, zpq_n, zbeta_n, zpbeta_n, zi_n), (
                jnp.where(hit, dq_k, dq_cur),
                jnp.where(hit, dt_k, dt_cur),
            )

        carry3, out3_rev = lax.scan(
            top_step,
            (itop, ztp, zqp, zpt, zpq, zbeta, zpbeta, zi),
            (
                k_1b_rev, sig_k_rev, sig_kp_rev, dsig_k_rev,
                zte_k_rev, zqe_k_rev, zdqtot_k_rev, zacpe_k_rev, zale_k_rev,
                zdqdt_2[:-1, :][::-1], zdtdt_2[:-1, :][::-1],
            ),
        )
        itop, ztp, zqp, zpt, zpq, zbeta, zpbeta, zi = carry3
        zdqdt = jnp.concatenate([out3_rev[0][::-1], zdqdt_2[-1:, :]], axis=0)
        zdtdt = jnp.concatenate([out3_rev[1][::-1], zdtdt_2[-1:, :]], axis=0)
    else:
        zdqdt = zdqdt_bot[None, :]
        zdtdt = zdtdt_bot[None, :]

    # --- Step 4: Moisture distribution factors ---
    zi = jnp.maximum(0.0, zi)
    if kbeta == 0:  # [PY-IF] static switch
        sum_p = zpt + zpq
        zat = jnp.where(sum_p > 0.0, zi / jnp.where(sum_p > 0.0, sum_p, 1.0), 0.0)
        zaq = zat
    else:
        zrhm = jnp.where(zpbeta > 0.0, zbeta / jnp.where(zpbeta > 0.0, zpbeta, 1.0), 0.0)
        denom_rh = 1.0 - rhbeta
        denom_rh_s = jnp.where(jnp.abs(denom_rh) > 1.0e-12, denom_rh, 1.0)
        zbeta_val = jnp.where(zrhm >= rhbeta, ((1.0 - zrhm) / denom_rh_s) ** nbeta, 1.0)
        if kbeta == 2:  # [PY-IF] static switch
            zbeta_val = jnp.full((ncol,), rbeta, dtype=jnp.float64)
        zat = jnp.where(zpt > 0.0, zi * (1.0 - zbeta_val) / jnp.where(zpt > 0.0, zpt, 1.0), 0.0)
        zaq = jnp.where(zpq > 0.0, zi * zbeta_val / jnp.where(zpq > 0.0, zpq, 1.0), 0.0)

    # --- Step 5: Deep vs shallow selection, tendencies, precip, convective cloud flags ---
    ishallow = jnp.zeros((ncol,), dtype=jnp.int32)
    if nshallow == 1:  # [PY-IF] static switch
        itop_idx = jnp.clip(itop - 1, 0, nz - 1)
        zptop = jnp.where(itop > 0, dp * sig[itop_idx], dp)
        ishallow = jnp.where((itop > 0) & ((zptop > pdeep) | (zi <= 0.0)), 1, 0)

    jlev_all = jnp.arange(1, nz + 1, dtype=jnp.int32)[:, None]
    is_deep = (
        (ilift[None, :] >= jlev_all)
        & (itop[None, :] <= jlev_all)
        & (zi[None, :] > 0.0)
        & (ishallow[None, :] == 0)
    )

    dqdt_new_atm = jnp.where(is_deep, zaq[None, :] * zdqdt / deltsec2 - dqt[:nz, :], dqdt[:nz, :])
    dtdt_add_deep = jnp.where(is_deep, zat[None, :] * zdtdt / deltsec2, 0.0)
    dprcl_calc = jnp.where(is_deep, zat[None, :] * zdtdt * dsig[:, None] / zalcpe / deltsec2, 0.0)

    dqdt = jnp.concatenate([dqdt_new_atm, dqdt[nz:, :]], axis=0)
    dtdt = dtdt + jnp.concatenate([dtdt_add_deep, jnp.zeros_like(dtdt[nz:, :])], axis=0)

    icc_1 = jnp.where(dprcl_calc > 0.0, 1.0, 0.0)
    ricctot_out = jnp.sum(icc_1, axis=0)
    is_ci = (sig[:, None] < 0.4) & (icc_1 == 1.0) & (itop[None, :] == jlev_all)
    ricclev_calc = jnp.where(is_ci, 2.0, icc_1)

    # Shallow convection
    if nshallow == 1:  # [PY-IF] static switch
        rtop_out, zdtdts, zdqdts, dudt, dvdt, *_ = rain_mkshallow_core(
            nhor, nz, nlep, nmoment, ndheat,
            sig, sigmah[:nz], dsig, dp, dt, dq, du, dv,
            zte, zqe, ishallow.astype(jnp.float64), ilift.astype(jnp.float64), itop.astype(jnp.float64),
            jnp.zeros((nz, ncol), dtype=jnp.float64), jnp.zeros((nz, ncol), dtype=jnp.float64),
            dudt, dvdt,
            ga, gascon, acpd, adv, akap, rdbrv, tmelt, ra1, ra2, ra4, deltsec2, pdeepth, rkshallow,
        )
        itop = jnp.rint(rtop_out).astype(jnp.int32)
        dtdt = dtdt + jnp.concatenate([zdtdts[:nz, :], jnp.zeros_like(dtdt[nz:, :])], axis=0)
        dqdt = dqdt + jnp.concatenate([zdqdts[:nz, :], jnp.zeros_like(dqdt[nz:, :])], axis=0)

    # Step 6: Momentum mixing (optional)
    if nmoment == 1:  # [PY-IF] static switch
        zue = du[:nz, :] + dudt[:nz, :] * deltsec2
        zve = dv[:nz, :] + dvdt[:nz, :] * deltsec2
        sum_p = zpt + zpq
        zau = jnp.where(sum_p > 0.0, jnp.minimum(1.0, zi / jnp.where(sum_p > 0.0, sum_p, 1.0)), 0.0)
        is_deep_m = (
            (ilift[None, :] >= jlev_all)
            & (itop[None, :] <= jlev_all)
            & (zi[None, :] > 0.0)
            & (ishallow[None, :] == 0)
        )
        zsums = jnp.sum(jnp.where(is_deep_m, dsig[:, None], 0.0), axis=0)
        safe_s = jnp.where(zsums > 0.0, zsums, 1.0)
        zup = jnp.where(zsums > 0.0, jnp.sum(jnp.where(is_deep_m, zue * dsig[:, None], 0.0), axis=0) / safe_s, 0.0)
        zvp = jnp.where(zsums > 0.0, jnp.sum(jnp.where(is_deep_m, zve * dsig[:, None], 0.0), axis=0) / safe_s, 0.0)
        du_add = jnp.where(is_deep_m, zau[None, :] * (zup[None, :] - zue) / deltsec2, 0.0)
        dv_add = jnp.where(is_deep_m, zau[None, :] * (zvp[None, :] - zve) / deltsec2, 0.0)
        dudt = dudt + jnp.concatenate([du_add, jnp.zeros_like(dudt[nz:, :])], axis=0)
        dvdt = dvdt + jnp.concatenate([dv_add, jnp.zeros_like(dvdt[nz:, :])], axis=0)

    dprcl_out = jnp.concatenate([dprcl_calc, jnp.zeros_like(dprcl[nz:, :])], axis=0)
    dprscl_out = jnp.zeros_like(dprscl)
    ricclev_out = jnp.concatenate([ricclev_calc, jnp.zeros_like(ricclev[nz:, :])], axis=0)

    return (
        dtdt, dqdt, dudt, dvdt, dprcl_out, dprscl_out, ricclev_out, ricctot_out,
        ga, gascon, acpd, adv, akap, rdbrv, alv, als, tmelt, ra1, ra2, ra4,
        deltsec2, rhbeta, rbeta, pdeep, pdeepth, rkshallow,
    )


def rain_kuo(
    nhor, nlev, nlep, ncsurf, kbeta, nbeta, nshallow, nmoment, ndheat,
    sigma, sigmah, dsigma, dp, dt, dq, du, dv, dqt,
    dtdt, dqdt, dudt, dvdt, dprcl, dprscl, ricclev, ricctot,
    ga, gascon, acpd, adv, akap, rdbrv, alv, als, tmelt, ra1, ra2, ra4,
    deltsec2, rhbeta, rbeta, pdeep, pdeepth, rkshallow,
):
    """LAFT wrapper for rain_kuo."""
    return rain_kuo_core(
        int(nhor), int(nlev), int(nlep), int(ncsurf), int(kbeta), int(nbeta),
        int(nshallow), int(nmoment), int(ndheat),
        jnp.asarray(sigma, dtype=jnp.float64),
        jnp.asarray(sigmah, dtype=jnp.float64),
        jnp.asarray(dsigma, dtype=jnp.float64),
        jnp.asarray(dp, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(dq, dtype=jnp.float64),
        jnp.asarray(du, dtype=jnp.float64),
        jnp.asarray(dv, dtype=jnp.float64),
        jnp.asarray(dqt, dtype=jnp.float64),
        jnp.asarray(dtdt, dtype=jnp.float64),
        jnp.asarray(dqdt, dtype=jnp.float64),
        jnp.asarray(dudt, dtype=jnp.float64),
        jnp.asarray(dvdt, dtype=jnp.float64),
        jnp.asarray(dprcl, dtype=jnp.float64),
        jnp.asarray(dprscl, dtype=jnp.float64),
        jnp.asarray(ricclev, dtype=jnp.float64),
        jnp.asarray(ricctot, dtype=jnp.float64),
        jnp.asarray(ga, dtype=jnp.float64),
        jnp.asarray(gascon, dtype=jnp.float64),
        jnp.asarray(acpd, dtype=jnp.float64),
        jnp.asarray(adv, dtype=jnp.float64),
        jnp.asarray(akap, dtype=jnp.float64),
        jnp.asarray(rdbrv, dtype=jnp.float64),
        jnp.asarray(alv, dtype=jnp.float64),
        jnp.asarray(als, dtype=jnp.float64),
        jnp.asarray(tmelt, dtype=jnp.float64),
        jnp.asarray(ra1, dtype=jnp.float64),
        jnp.asarray(ra2, dtype=jnp.float64),
        jnp.asarray(ra4, dtype=jnp.float64),
        jnp.asarray(deltsec2, dtype=jnp.float64),
        jnp.asarray(rhbeta, dtype=jnp.float64),
        jnp.asarray(rbeta, dtype=jnp.float64),
        jnp.asarray(pdeep, dtype=jnp.float64),
        jnp.asarray(pdeepth, dtype=jnp.float64),
        jnp.asarray(rkshallow, dtype=jnp.float64),
    )
