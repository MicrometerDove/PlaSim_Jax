"""LAFT JAX translation of plasim_rad::rad_swr (Lacis-Hansen / Stephens adding method)."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from jax import lax

ZERO_SWR = 1.0e-6
ZSOLAR1 = 0.517
ZSOLAR2 = 0.483
ZBETTA = 1.66
ZMBAR = 1.9
ZRO3 = 2.14
ZFO3 = 100.0 / ZRO3


def _o3_trans(zo3):
    """Lacis-Hansen ozone transmission in spectral band 1."""
    z = jnp.maximum(zo3, 0.0)
    a1 = 0.02118 * z / (1.0 + 0.042 * z + 0.000323 * z * z)
    a2 = 1.082 * z / ((1.0 + 138.6 * z) ** 0.805)
    a3 = 0.0658 * z / (1.0 + (103.6 * z) ** 3)
    return 1.0 - (a1 + a2 + a3) / ZSOLAR1


def _wv_trans(zwv):
    """Lacis-Hansen water vapor transmission in spectral band 2."""
    w = jnp.maximum(zwv, 0.0)
    return 1.0 - 2.9 * w / ((1.0 + 141.5 * w) ** 0.635 + 5.925 * w) / ZSOLAR2


@functools.partial(
    jax.jit,
    static_argnames=("nhor", "nlev", "nlep", "nlon", "nlat", "ndcycle", "nswrcl", "nrscat"),
)
def rad_swr_core(
    nhor, nlev, nlep, nlon, nlat, ndcycle, nswrcl, nrscat,
    gdist2, rcl1, rcl2, acl2, sigma, dsigma, dp, dls, dicec, gmu0,
    dt, dq, dql, dcc, dqo3, dalb, dfu, dfd, dswfl,
    ga, gsol0, tswr1, tswr2, tswr3,
):
    """GPU-vectorized shortwave two-stream adding solver across all nhor columns."""
    ncol = dp.shape[0]
    nz = min(sigma.shape[0], dsigma.shape[0], dqo3.shape[0], dt.shape[0])
    nzp = dfu.shape[0]

    sig = sigma[:nz]
    dsig = dsigma[:nz]
    dt_l = dt[:nz, :]
    dq_l = dq[:nz, :]
    dql_l = dql[:nz, :]
    dcc_l = dcc[:nz, :]
    dqo3_l = dqo3[:nz, :]

    # --- 1. Cosine of zenith angle (daily mean vs diurnal cycle) ---
    if ndcycle == 0 and nlon > 0 and nlat > 0 and ncol == nlat * nlon:  # [PY-IF] static switch/shape
        gmu0_2d = gmu0.reshape((nlat, nlon))
        icnt = jnp.sum(gmu0_2d > 0.0, axis=1, keepdims=True)
        zsum = jnp.sum(gmu0_2d, axis=1, keepdims=True)
        has_sun = icnt > 0
        safe_icnt = jnp.where(has_sun, icnt, 1)
        zmu0 = jnp.where(has_sun, zsum / safe_icnt, 0.0)
        zmu1 = jnp.where(has_sun, zsum / float(nlon), 0.0)
        zmu0 = jnp.broadcast_to(zmu0, (nlat, nlon)).reshape((ncol,))
        zmu1 = jnp.broadcast_to(zmu1, (nlat, nlon)).reshape((ncol,))
    else:
        zmu0 = gmu0
        zmu1 = gmu0

    zftop1 = ZSOLAR1 * gsol0 * gdist2 * zmu1
    zftop2 = ZSOLAR2 * gsol0 * gdist2 * zmu1
    losun = (zftop1 + zftop2) > ZERO_SWR
    zmu0_safe = jnp.where(zmu0 > 1.0e-12, zmu0, 0.5)

    # Clear-sky fraction BEFORE layer k: prod_{m < k} (1 - dcc[m])
    one_m_dcc = 1.0 - dcc_l
    if nz > 1:  # [PY-IF] static shape
        zcs_cum = jnp.cumprod(one_m_dcc[:-1, :], axis=0)
        zcs_before = jnp.concatenate([jnp.ones((1, ncol), dtype=jnp.float64), zcs_cum], axis=0)
        zcs_total = zcs_cum[-1, :] * one_m_dcc[-1, :]
    else:
        zcs_before = jnp.ones((1, ncol), dtype=jnp.float64)
        zcs_total = one_m_dcc[0, :]

    # --- 2. Cloud optical properties (fully parallel across (nz, ncol)) ---
    zmu00 = 0.5
    zb3 = tswr1 * jnp.sqrt(zmu00) / zmu00
    zb4 = tswr2 * jnp.sqrt(zmu00)
    zb5 = tswr3 * zmu00 * zmu00

    if nswrcl == 0:  # [PY-IF] static switch
        r1_c = jnp.where(sig <= 1.0 / 3.0, rcl1[0], jnp.where(sig <= 2.0 / 3.0, rcl1[1], rcl1[2]))[:, None]
        r2_c = jnp.where(sig <= 1.0 / 3.0, rcl2[0], jnp.where(sig <= 2.0 / 3.0, rcl2[1], rcl2[2]))[:, None]
        a2_c = jnp.where(sig <= 1.0 / 3.0, acl2[0], jnp.where(sig <= 2.0 / 3.0, acl2[1], acl2[2]))[:, None]
        zrcl1s = r1_c / (r1_c + zmu00)
        zrcl1 = zcs_before * r1_c / (r1_c + zmu0_safe[None, :]) + (1.0 - zcs_before) * zrcl1s
        zrcl2s = jnp.minimum(1.0 - a2_c, r2_c / (r2_c + zmu00))
        zrcl2 = jnp.minimum(1.0 - a2_c, zcs_before * r2_c / (r2_c + zmu0_safe[None, :]) + (1.0 - zcs_before) * zrcl2s)
        ztcl2s = 1.0 - zrcl2s - a2_c
        ztcl2 = 1.0 - zrcl2 - a2_c
    else:
        cld_mask = losun[None, :] & (dcc_l > 0.0)
        zlwp_raw = jnp.minimum(1000.0, 1000.0 * dql_l * dp[None, :] / ga * dsig[:, None])
        zlwp = jnp.where(cld_mask, jnp.maximum(zlwp_raw, 0.0), 0.0)
        ztau = 2.0 * (jnp.log10(zlwp + 1.5) ** 3.9)
        ztau_safe = jnp.maximum(ztau, 1.0e-12)
        zlog = jnp.log(1000.0 / ztau_safe)

        # Diffuse beam
        zb2_s = zb4 / jnp.log(3.0 + 0.1 * ztau_safe)
        zom0_s = jnp.minimum(0.9999, 1.0 - zb5 * zlog)
        zun_s = jnp.maximum(1.0 - zom0_s, 1.0e-12)
        zuz_s = jnp.maximum(zun_s + 2.0 * zb2_s * zom0_s, 1.0e-12)
        zu_s = jnp.sqrt(zuz_s / zun_s)
        zexp_s = jnp.exp(jnp.minimum(25.0, ztau_safe * jnp.sqrt(zuz_s * zun_s) / zmu00))
        zr_s = (zu_s + 1.0) ** 2 * zexp_s - (zu_s - 1.0) ** 2 / zexp_s
        zr_s_safe = jnp.where(jnp.abs(zr_s) > 1.0e-30, zr_s, 1.0)
        r1s_v = 1.0 - 1.0 / (1.0 + zb3 * ztau_safe)
        t2s_v = 4.0 * zu_s / zr_s_safe
        r2s_v = (zu_s * zu_s - 1.0) / zr_s_safe * (zexp_s - 1.0 / zexp_s)

        # Direct beam
        zb1_d = tswr1 * jnp.sqrt(zmu0_safe)[None, :]
        zb2_d = tswr2 * jnp.sqrt(zmu0_safe)[None, :] / jnp.log(3.0 + 0.1 * ztau_safe)
        zom0_d = jnp.minimum(0.9999, 1.0 - tswr3 * (zmu0_safe[None, :] ** 2) * zlog)
        zun_d = jnp.maximum(1.0 - zom0_d, 1.0e-12)
        zuz_d = jnp.maximum(zun_d + 2.0 * zb2_d * zom0_d, 1.0e-12)
        zu_d = jnp.sqrt(zuz_d / zun_d)
        zexp_d = jnp.exp(jnp.minimum(25.0, ztau_safe * jnp.sqrt(zuz_d * zun_d) / zmu0_safe[None, :]))
        zr_d = (zu_d + 1.0) ** 2 * zexp_d - (zu_d - 1.0) ** 2 / zexp_d
        zr_d_safe = jnp.where(jnp.abs(zr_d) > 1.0e-30, zr_d, 1.0)
        r1_v = 1.0 - 1.0 / (1.0 + zb1_d * ztau_safe / zmu0_safe[None, :])
        t2_v = 4.0 * zu_d / zr_d_safe
        r2_v = (zu_d * zu_d - 1.0) / zr_d_safe * (zexp_d - 1.0 / zexp_d)

        r1_comb = zcs_before * r1_v + (1.0 - zcs_before) * r1s_v
        t2_comb = zcs_before * t2_v + (1.0 - zcs_before) * t2s_v
        r2_comb = zcs_before * r2_v + (1.0 - zcs_before) * r2s_v

        zrcl1s = jnp.where(cld_mask, r1s_v, 0.0)
        zrcl2s = jnp.where(cld_mask, r2s_v, 0.0)
        ztcl2s = jnp.where(cld_mask, t2s_v, 1.0)
        zrcl1 = jnp.where(cld_mask, r1_comb, 0.0)
        zrcl2 = jnp.where(cld_mask, r2_comb, 0.0)
        ztcl2 = jnp.where(cld_mask, t2_comb, 1.0)

    # --- 3. Absorber amounts (vectorized prefix sums over levels) ---
    zm = 35.0 / jnp.sqrt(1.0 + 1224.0 * zmu0 * zmu0)
    zo3_lay = ZFO3 * dsig[:, None] * dp[None, :] * dqo3_l / ga
    dt_safe = jnp.maximum(dt_l, 1.0)
    zwv_lay = (
        0.1 * dsig[:, None] * dq_l * dp[None, :] / ga
        * jnp.sqrt(273.0 / dt_safe) * sig[:, None] * dp[None, :] / 100000.0
    )

    zo3l = jnp.cumsum(zo3_lay, axis=0)
    zwvl = jnp.cumsum(zwv_lay, axis=0)
    zo3t = zo3l[-1, :]
    zwvt = zwvl[-1, :]

    # Effective slant paths matching Fortran step-by-step accumulation
    def abs_step(carry, xs):
        zxo3t, zywvt, zcs = carry
        zo3_k, zwv_k, dcc_k = xs
        zxo3t_n = zcs * (zxo3t + zm * zo3_k) + (1.0 - zcs) * (zxo3t + ZMBAR * zo3_k)
        zywvt_n = zcs * (zywvt + zm * zwv_k) + (1.0 - zcs) * (zywvt + ZBETTA * zwv_k)
        zcs_n = zcs * (1.0 - dcc_k)
        return (zxo3t_n, zywvt_n, zcs_n), (zxo3t_n, zywvt_n)

    zeros_col = jnp.zeros((ncol,), dtype=jnp.float64)
    ones_col = jnp.ones((ncol,), dtype=jnp.float64)
    (zxo3t, zywvt, zcs_end), (zxo3l, zywvl) = lax.scan(
        abs_step, (zeros_col, zeros_col, ones_col), (zo3_lay, zwv_lay, dcc_l)
    )

    # Rayleigh scattering in lowermost level only
    is_bot = (jnp.arange(nz)[:, None] == (nz - 1))
    zrcs_bot = (0.219 / (1.0 + 0.816 * zmu0) * zcs_end + 0.144 * (1.0 - zcs_end - dcc_l[-1, :])) * float(nrscat)
    zrcsu_bot = 0.144 * (1.0 - dcc_l[-1, :]) * float(nrscat)
    zrcs = jnp.where(is_bot, zrcs_bot[None, :], 0.0)
    zrcsu = jnp.where(is_bot, zrcsu_bot[None, :], 0.0)

    # --- 4. Downward two-stream adding loop (lax.scan over nz) ---
    zto3tu0 = _o3_trans(zxo3t + ZMBAR * zo3t)
    ztwvtu0 = _wv_trans(zywvt + ZBETTA * zwvt)

    def down_step(carry, xs):
        zta1, zta1s, zra1, zra1s, zta2, zta2s, zra2, zra2s, zto3t, zto3tu, ztwvt, ztwvtu = carry
        dcc_k, rcs_k, rcsu_k, rcl1_k, rcl1s_k, rcl2_k, rcl2s_k, tcl2_k, tcl2s_k, o3l_k, xo3l_k, wvl_k, ywvl_k = xs

        # Save top-of-layer values
        t1_out, t2_out, r1s_out, r2s_out = zta1, zta2, zra1s, zra2s

        # Band 1 (ozone + Rayleigh + cloud)
        rb1 = rcs_k + rcl1_k * dcc_k
        rb1s = rcsu_k + rcl1s_k * dcc_k

        zto3 = _o3_trans(xo3l_k) / jnp.where(zto3t != 0.0, zto3t, 1.0)
        zto3t_n = zto3t * zto3

        tr_u1 = _o3_trans(zxo3t + ZMBAR * (zo3t - o3l_k))
        zto3u = zto3tu / jnp.where(tr_u1 != 0.0, tr_u1, 1.0)
        zto3tu_n = zto3tu / jnp.where(zto3u != 0.0, zto3u, 1.0)

        tb1 = 1.0 - (1.0 - zto3) * (1.0 - dcc_k) - rb1
        tb1u = 1.0 - (1.0 - zto3u) * (1.0 - dcc_k) - rb1s

        d1 = 1.0 - zra1s * rb1s
        inv1 = 1.0 / jnp.where(jnp.abs(d1) > 1.0e-30, d1, 1.0)
        zra1_n = zra1 + zta1 * rb1 * zta1s * inv1
        zta1_n = zta1 * tb1 * inv1
        zra1s_n = rb1s + tb1u * zra1s * tb1 * inv1
        zta1s_n = tb1u * zta1s * inv1

        # Band 2 (water vapor + cloud)
        rb2 = rcl2_k * dcc_k
        rb2s = rcl2s_k * dcc_k

        ztwv = _wv_trans(ywvl_k) / jnp.where(ztwvt != 0.0, ztwvt, 1.0)
        ztwvt_n = ztwvt * ztwv

        tr_u2 = _wv_trans(zywvt + ZBETTA * (zwvt - wvl_k))
        ztwvu = ztwvtu / jnp.where(tr_u2 != 0.0, tr_u2, 1.0)
        ztwvtu_n = ztwvtu / jnp.where(ztwvu != 0.0, ztwvu, 1.0)

        tb2 = 1.0 - (1.0 - ztwv) * (1.0 - dcc_k) - (1.0 - tcl2_k) * dcc_k
        tb2u = 1.0 - (1.0 - ztwvu) * (1.0 - dcc_k) - (1.0 - tcl2s_k) * dcc_k

        d2 = 1.0 - zra2s * rb2s
        inv2 = 1.0 / jnp.where(jnp.abs(d2) > 1.0e-30, d2, 1.0)
        zra2_n = zra2 + zta2 * rb2 * zta2s * inv2
        zta2_n = zta2 * tb2 * inv2
        zra2s_n = rb2s + tb2u * zra2s * tb2 * inv2
        zta2s_n = tb2u * zta2s * inv2

        new_carry = (zta1_n, zta1s_n, zra1_n, zra1s_n, zta2_n, zta2s_n, zra2_n, zra2s_n, zto3t_n, zto3tu_n, ztwvt_n, ztwvtu_n)
        layer_out = (t1_out, t2_out, r1s_out, r2s_out, rb1, rb1s, tb1, tb1u, rb2, rb2s, tb2, tb2u)
        return new_carry, layer_out

    init_down = (ones_col, ones_col, zeros_col, zeros_col, ones_col, ones_col, zeros_col, zeros_col, ones_col, zto3tu0, ones_col, ztwvtu0)
    xs_down = (dcc_l, zrcs, zrcsu, zrcl1, zrcl1s, zrcl2, zrcl2s, ztcl2, ztcl2s, zo3l, zxo3l, zwvl, zywvl)
    end_down, down_out = lax.scan(down_step, init_down, xs_down)
    zta1_end, _, _, zra1s_end, zta2_end, _, _, zra2s_end, _, _, _, _ = end_down
    zt1_u, zt2_u, zr1s_u, zr2s_u, zrb1, zrb1s, ztb1, ztb1u, zrb2, zrb2s, ztb2, ztb2u = down_out

    zt1 = jnp.concatenate([zt1_u, zta1_end[None, :]], axis=0)
    zt2 = jnp.concatenate([zt2_u, zta2_end[None, :]], axis=0)
    zr1s = jnp.concatenate([zr1s_u, zra1s_end[None, :]], axis=0)
    zr2s = jnp.concatenate([zr2s_u, zra2s_end[None, :]], axis=0)

    # --- 5. Surface direct-beam albedo update & upward adding loop ---
    zra1s_u0 = dalb
    zra2s_u0 = dalb
    dalb_direct = (
        dls * dalb
        + (1.0 - dls) * dicec * dalb
        + (1.0 - dls) * (1.0 - dicec) * jnp.minimum(0.05 / (zmu0 + 0.15), 0.15)
    )
    dalb_out = jnp.where(losun, dalb_direct, dalb)
    zra1_u0 = dalb_out
    zra2_u0 = dalb_out

    def up_step(carry, xs):
        zra1, zra1s, zra2, zra2s = carry
        rb1, rb1s, tb1, tb1u, rb2, rb2s, tb2, tb2u = xs
        out_slice = (zra1, zra2, zra1s, zra2s)
        d1 = 1.0 - zra1s * rb1s
        d2 = 1.0 - zra2s * rb2s
        inv1 = 1.0 / jnp.where(jnp.abs(d1) > 1.0e-30, d1, 1.0)
        inv2 = 1.0 / jnp.where(jnp.abs(d2) > 1.0e-30, d2, 1.0)
        zra1_n = rb1 + tb1 * zra1 * tb1u * inv1
        zra1s_n = rb1s + tb1u * zra1s * tb1u * inv1
        zra2_n = rb2 + tb2 * zra2 * tb2u * inv2
        zra2s_n = rb2s + tb2u * zra2s * tb2u * inv2
        return (zra1_n, zra1s_n, zra2_n, zra2s_n), out_slice

    xs_up = (zrb1[::-1], zrb1s[::-1], ztb1[::-1], ztb1u[::-1], zrb2[::-1], zrb2s[::-1], ztb2[::-1], ztb2u[::-1])
    (zra1_top, zra1s_top, zra2_top, zra2s_top), up_out_rev = lax.scan(
        up_step, (zra1_u0, zra1s_u0, zra2_u0, zra2s_u0), xs_up
    )
    zrl1_l = up_out_rev[0][::-1]
    zrl2_l = up_out_rev[1][::-1]
    zrl1s_l = up_out_rev[2][::-1]
    zrl2s_l = up_out_rev[3][::-1]

    zrl1 = jnp.concatenate([zra1_top[None, :], zrl1_l], axis=0)
    zrl2 = jnp.concatenate([zra2_top[None, :], zrl2_l], axis=0)
    zrl1s = jnp.concatenate([zra1s_top[None, :], zrl1s_l], axis=0)
    zrl2s = jnp.concatenate([zra2s_top[None, :], zrl2s_l], axis=0)

    # --- 6. Fluxes at layer interfaces ---
    d1_f = 1.0 - zr1s * zrl1s
    d2_f = 1.0 - zr2s * zrl2s
    inv1_f = 1.0 / jnp.where(jnp.abs(d1_f) > 1.0e-30, d1_f, 1.0)
    inv2_f = 1.0 / jnp.where(jnp.abs(d2_f) > 1.0e-30, d2_f, 1.0)
    zfd1 = zt1 * inv1_f
    zfu1 = -zt1 * zrl1 * inv1_f
    zfd2 = zt2 * inv2_f
    zfu2 = -zt2 * zrl2 * inv2_f

    dfu_calc = jnp.where(losun[None, :], zfu1 * zftop1[None, :] + zfu2 * zftop2[None, :], 0.0)
    dfd_calc = jnp.where(losun[None, :], zfd1 * zftop1[None, :] + zfd2 * zftop2[None, :], 0.0)
    dswfl_calc = dfu_calc + dfd_calc

    if nzp == nz + 1:  # [PY-IF] standard PlaSim nlep == nlev + 1
        dfu_out, dfd_out, dswfl_out = dfu_calc, dfd_calc, dswfl_calc
    elif nzp < nz + 1:
        dfu_out, dfd_out, dswfl_out = dfu_calc[:nzp, :], dfd_calc[:nzp, :], dswfl_calc[:nzp, :]
    else:
        pad = jnp.zeros((nzp - (nz + 1), ncol), dtype=jnp.float64)
        dfu_out = jnp.concatenate([dfu_calc, pad], axis=0)
        dfd_out = jnp.concatenate([dfd_calc, pad], axis=0)
        dswfl_out = jnp.concatenate([dswfl_calc, pad], axis=0)

    return dalb_out, dfu_out, dfd_out, dswfl_out, ga, gsol0, tswr1, tswr2, tswr3


def rad_swr(
    nhor, nlev, nlep, nlon, nlat, ndcycle, nswrcl, nrscat,
    gdist2, rcl1, rcl2, acl2, sigma, dsigma, dp, dls, dicec, gmu0,
    dt, dq, dql, dcc, dqo3, dalb, dfu, dfd, dswfl,
    ga, gsol0, tswr1, tswr2, tswr3,
):
    """LAFT wrapper for rad_swr."""
    return rad_swr_core(
        int(nhor), int(nlev), int(nlep), int(nlon), int(nlat),
        int(ndcycle), int(nswrcl), int(nrscat),
        jnp.asarray(gdist2, dtype=jnp.float64),
        jnp.asarray(rcl1, dtype=jnp.float64),
        jnp.asarray(rcl2, dtype=jnp.float64),
        jnp.asarray(acl2, dtype=jnp.float64),
        jnp.asarray(sigma, dtype=jnp.float64),
        jnp.asarray(dsigma, dtype=jnp.float64),
        jnp.asarray(dp, dtype=jnp.float64),
        jnp.asarray(dls, dtype=jnp.float64),
        jnp.asarray(dicec, dtype=jnp.float64),
        jnp.asarray(gmu0, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(dq, dtype=jnp.float64),
        jnp.asarray(dql, dtype=jnp.float64),
        jnp.asarray(dcc, dtype=jnp.float64),
        jnp.asarray(dqo3, dtype=jnp.float64),
        jnp.asarray(dalb, dtype=jnp.float64),
        jnp.asarray(dfu, dtype=jnp.float64),
        jnp.asarray(dfd, dtype=jnp.float64),
        jnp.asarray(dswfl, dtype=jnp.float64),
        jnp.asarray(ga, dtype=jnp.float64),
        jnp.asarray(gsol0, dtype=jnp.float64),
        jnp.asarray(tswr1, dtype=jnp.float64),
        jnp.asarray(tswr2, dtype=jnp.float64),
        jnp.asarray(tswr3, dtype=jnp.float64),
    )
