"""Full upstream PlaSim ocean (oceanmod.f90) and sea-ice (icemod.f90) physics kernels.

Implements all upstream ocean/sea-ice forcing modes beyond the default 1-layer
uncoupled slab baseline:
  - Prescribed / AMIP climatological SST (``nocean=0``) and sea ice (``nice=0``).
  - Prescribed Q-flux correction (``nfluko=1``) and Newtonian restoring
    (``nfluko=2``, ``taunc``) for both sea ice (``addfci``/``mkflukoi``) and
    ocean (``addfc``/``mkfc``/``mkiflx``).
  - Sea-ice ``nsnow=0`` and ``ntskin=0`` toggles.
  - 100-substep explicit horizontal ocean heat diffusion (``hdiffo``, ``nhdiff_ocean=1``).
  - Multi-layer deep ocean semi-implicit vertical diffusion (``vdiffo``, ``nlev_oce > 1``).
  - LSG deep-ocean heat flux injection (``yfldo``, ``nlsg=1``).
"""
from __future__ import annotations

from functools import partial
import jax
import jax.numpy as jnp
from jax import lax

jax.config.update("jax_enable_x64", True)

# Upstream oceanmod.f90:25 uses PLARAD = 6.371E6 (slightly different from atm 6371220.0)
OCEAN_PLARAD = 6.371e6


def _addfci(
    xls, xsst, xclssto, xcliced2, xflxice2,
    xiced, xcflux, ximelt,
    tfreeze, crhoi, clfi, xdt,
):
    """Exact upstream ``icemod.f90::addfci`` (lines 1511-1633)."""
    xdt_safe = jnp.where(jnp.abs(xdt) > 1.0e-30, xdt, 1.0)
    zrhoilfdt = crhoi * clfi / xdt_safe
    zrhoilfdt_safe = jnp.where(jnp.abs(zrhoilfdt) > 1.0e-30, zrhoilfdt, 1.0)

    sea = xls < 1.0
    m_apply = sea & (
        (xsst <= tfreeze)
        | (xiced > 0.0)
        | ((xcliced2 > 0.0) & (xsst <= xclssto))
    )
    zmelt = jnp.where(m_apply, xcflux + xflxice2, 0.0)
    xiced_new = jnp.where(m_apply, xiced - zmelt / zrhoilfdt_safe, xiced)
    ximelt_new = jnp.where(m_apply, ximelt + zmelt, ximelt)
    xcflux_new = jnp.where(m_apply, 0.0, xcflux)
    zflr = jnp.where(sea & (~m_apply), xflxice2, 0.0)
    xcflux_new = jnp.where(sea, xcflux_new + zflr, xcflux_new)

    m_neg = xiced_new <= 0.0
    xcflux_new = jnp.where(m_neg, xcflux_new - xiced_new * zrhoilfdt, xcflux_new)
    ximelt_new = jnp.where(m_neg, ximelt_new + xiced_new * zrhoilfdt, ximelt_new)
    xiced_new = jnp.where(m_neg, 0.0, xiced_new)
    xiced_new = jnp.where(jnp.abs(xiced_new) < 1.0e-9, 0.0, xiced_new)
    return xiced_new, xcflux_new, ximelt_new


@partial(jax.jit, static_argnums=(0, 1, 2))
def sea_ice_mkice_and_cap_full_core(
    nhor: int,
    nice: int,
    nfluko_ice: int,
    xls, xgw, xsst, xoflux, xscflx, xcfluxf, zicedold,
    xiced, xicecc, xicec, xsnow, xcflux, ximelt, xsmelt, xsmflx, xsndch,
    xclssto, xcliced2, xclicec2, xflxice_clim,
    tfreeze, crhoi, clfi, clfsn, xdt, xmaxd, thicec, taunc_ice_sec,
):
    """Exact upstream ``icemod.f90`` ice update supporting ``nice=0/1`` and ``nfluko=0/1/2``."""
    zh0 = 0.5
    xdt_safe = jnp.where(jnp.abs(xdt) > 1.0e-30, xdt, 1.0)
    crhoi_safe = jnp.where(jnp.abs(crhoi) > 1.0e-30, crhoi, 920.0)
    zrhoilf = crhoi * clfi
    zrhoilfdt = zrhoilf / xdt_safe
    zrhoilfdt_safe = jnp.where(jnp.abs(zrhoilfdt) > 1.0e-30, zrhoilfdt, 1.0)

    # 1. mkice (icemod.f90:572)
    xcflux_cur = jnp.where(xls < 0.5, xcflux + xoflux, xcflux)
    m_ice = (xsst <= tfreeze) | (xiced > 0.0)
    ximelt_cur = jnp.where(m_ice, xcflux_cur + xscflx - xcfluxf, ximelt)
    xiced_cur = jnp.where(m_ice, xiced - ximelt_cur / zrhoilfdt_safe, xiced)
    xcflux_cur = jnp.where(m_ice, xcfluxf, xcflux_cur)

    m_neg = xiced_cur <= 0.0
    xcflux_cur = jnp.where(m_neg, xcflux_cur - xiced_cur * zrhoilfdt, xcflux_cur)
    ximelt_cur = jnp.where(m_neg, ximelt_cur + xiced_cur * zrhoilfdt, ximelt_cur)
    xiced_cur = jnp.where(m_neg, 0.0, xiced_cur)
    xiced_cur = jnp.where(jnp.abs(xiced_cur) < 1.0e-9, 0.0, xiced_cur)

    # 2. Hibler 1979 compactness mkicec (icemod.f90:576)
    m_grow = xiced_cur > zicedold
    xicecc_cur = jnp.where(
        m_grow,
        jnp.minimum(xicecc + (1.0 - xicecc) * (xiced_cur - zicedold) / zh0, 1.0),
        xicecc,
    )
    m_shrink = xiced_cur < zicedold
    zold_safe = jnp.where(jnp.abs(zicedold) > 1.0e-30, zicedold, 1.0)
    xicecc_cur = jnp.where(
        m_shrink,
        jnp.maximum(xicecc_cur + xicecc_cur * (xiced_cur - zicedold) / (2.0 * zold_safe), 0.0),
        xicecc_cur,
    )
    xicecc_out = jnp.where(xiced_cur <= 0.0, 0.0, xicecc_cur)

    # 3. Prescribed sea-ice (nice==0) vs prognostic + flux correction (nice==1) (icemod.f90:578-634)
    if nice == 0:
        m_any = (xiced_cur > 0.0) | (xcliced2 > 0.0)
        xflxice2 = jnp.where(m_any, (xiced_cur - xcliced2) * zrhoilfdt - xcflux_cur, 0.0)
        xcflux_cur = jnp.where(m_any, 0.0, xcflux_cur)
        xiced_cur = jnp.where(m_any, xcliced2, xiced_cur)
        xicec_cur = jnp.where(m_any, xclicec2, 0.0)
    else:
        xicec_cur = xicecc_out
        if nfluko_ice == 0:
            xflxice2 = jnp.zeros_like(xiced_cur)
        elif nfluko_ice == 1:
            xflxice2 = xflxice_clim
            xiced_cur, xcflux_cur, ximelt_cur = _addfci(
                xls, xsst, xclssto, xcliced2, xflxice2,
                xiced_cur, xcflux_cur, ximelt_cur,
                tfreeze, crhoi, clfi, xdt,
            )
            xicec_cur = jnp.where((xiced_cur > 0.0) & (xcliced2 > 0.0), xclicec2, xicec_cur)
            m_full = ((xcliced2 > 0.0) & (xicecc_out > 0.999)) | (
                (xcliced2 > 0.0) & (xmaxd > 0.0) & (xiced_cur > 0.9 * xmaxd)
            )
            xicec_cur = jnp.where(m_full, 1.0, xicec_cur)
        else:  # nfluko_ice == 2 (Newtonian restoring, mkflukoi + addfci)
            tau_div = jnp.where(taunc_ice_sec > 0.0, taunc_ice_sec, xdt_safe)
            xflxice2 = jnp.where(xls < 0.5, (xiced_cur - xcliced2) * zrhoilf / tau_div, 0.0)
            xiced_cur, xcflux_cur, ximelt_cur = _addfci(
                xls, xsst, xclssto, xcliced2, xflxice2,
                xiced_cur, xcflux_cur, ximelt_cur,
                tfreeze, crhoi, clfi, xdt,
            )

    # 4. Cap thickness at xmaxd + global energy-conserving redistribution (getiflx)
    cap_on = xmaxd >= 0.0
    m_cap = cap_on & (xiced_cur > xmaxd)
    zcflux_cap = jnp.where(m_cap, (xiced_cur - xmaxd) * zrhoilfdt, 0.0)
    xiced_out = jnp.where(m_cap, xmaxd, xiced_cur)
    xcfluxr = zcflux_cap
    ximelt_out = jnp.where(m_cap, ximelt_cur + zcflux_cap, ximelt_cur)
    xsndch_out = jnp.where(
        m_cap,
        xsndch + zcflux_cap * 1000.0 / crhoi_safe / zrhoilfdt_safe / xdt_safe,
        xsndch,
    )

    sea_lt1 = xls < 1.0
    zflx = jnp.where(sea_lt1, jnp.maximum(0.0, xmaxd - xiced_out) * zrhoilfdt, 0.0)
    zsum1 = jnp.sum(jnp.where(sea_lt1, xcfluxr * xgw, 0.0))
    zsum2 = jnp.sum(jnp.where(sea_lt1, zflx * xgw, 0.0))
    do_redist = cap_on & (zsum1 > 0.0) & (zsum2 > 0.0)
    zsum2_safe = jnp.where(jnp.abs(zsum2) > 1.0e-30, zsum2, 1.0)
    zfac = zsum1 / zsum2_safe
    zflx_adj = jnp.where(zfac <= 1.0, zflx * zfac, zflx)
    xcflux_cur = jnp.where(do_redist & sea_lt1, xcflux_cur - zflx_adj, xcflux_cur)

    # 5. Binary ice mask from compactness
    xicec_out = jnp.where(xicec_cur >= thicec, 1.0, 0.0)

    # 6. Melt snow if ice melted below snow
    m_sn = (xiced_out <= 0.0) & (xsnow > 0.0)
    zcflux_sn = jnp.where(m_sn, xsnow * 1000.0 * clfsn / xdt_safe, 0.0)
    xsmelt_out = jnp.where(m_sn, xsmelt + xsnow / xdt_safe, xsmelt)
    xsmflx_out = jnp.where(m_sn, xsmflx + zcflux_sn, xsmflx)
    xcflux_out = jnp.where(m_sn, xcflux_cur - zcflux_sn, xcflux_cur)
    xsnow_out = jnp.where(m_sn, 0.0, xsnow)

    return (
        xiced_out, xicecc_out, xicec_out, xsnow_out, xcflux_out,
        ximelt_out, xsmelt_out, xsmflx_out, xsndch_out, xflxice2,
    )


def ocean_hdiffo_core(
    nlat: int,
    nlon: int,
    yls,
    psst_layers,
    hdiffk,
    dlam,
    cphi,
    dphi,
    cphih,
    dmue,
    dtmix,
):
    """Exact upstream ``oceanmod.f90::hdiffo`` (lines 1288-1390, 100 explicit substeps).

    Args:
      yls: ``(nhor,)`` land-sea mask (`< 1.0` is ocean).
      psst_layers: ``(nlev_oce, nhor)`` ocean temperatures [K].
      hdiffk: ``(nlev_oce,)`` horizontal diffusivity per layer [m^2/s].
      dlam: scalar longitudinal spacing ``2*pi/nlon`` [rad].
      cphi: ``(nlat,)`` ``cos(lat)`` N->S.
      dphi: ``(nlat-1,)`` ``lat[j+1] - lat[j]`` (negative, N->S).
      cphih: ``(nlat-1,)`` half-latitude ``cos(lat_{j+1/2})`` for ``j=1..nlat-1``.
      dmue: ``(nlat,)`` ``-gw[j]`` (negative Gaussian weight, N->S).
      dtmix: ocean timestep [s].
    """
    nsub = 100
    zdelt = dtmix / float(nsub)
    nlev_oce = psst_layers.shape[0]
    zls = yls.reshape((nlat, nlon))
    sea2d = zls < 1.0
    # Neighbor sea masks:
    # east face i connects (j, i) and (j, (i+1)%nlon)
    sea_e = sea2d & jnp.roll(sea2d, -1, axis=1)
    # south face j (0..nlat-2) connects (j, i) and (j+1, i)
    sea_s = sea2d[:-1, :] & sea2d[1:, :]

    inv_dlam = 1.0 / dlam
    inv_dlam_cphi2 = 1.0 / (dlam * cphi[:, None] * cphi[:, None])
    cphih_over_dphi = (cphih / dphi)[:, None]
    inv_dmue = 1.0 / dmue[:, None]

    # Global dmue-weighted mean denominator
    dmue_2d = jnp.broadcast_to(dmue[:, None], (nlat, nlon))
    zzgw = jnp.sum(dmue_2d)

    def _diffuse_layer(zt_flat, k_diff):
        zfac = k_diff / (OCEAN_PLARAD * OCEAN_PLARAD)
        zt0 = zt_flat.reshape((nlat, nlon))
        zztm = jnp.sum(zt0 * dmue_2d) / zzgw
        zt_init = zt0 - zztm

        def _substep(_, zt):
            # Zonal face flux zdtx_e[j, i] = (zt[j, i+1] - zt[j, i]) / dlam (periodic)
            zdtx_e = jnp.where(sea_e, (jnp.roll(zt, -1, axis=1) - zt) * inv_dlam, 0.0)
            zdtx_w = jnp.roll(zdtx_e, 1, axis=1)
            # Meridional face flux zdty_s[j, i] for j=0..nlat-2, 0 at poles
            zdty_int = jnp.where(sea_s, (zt[1:, :] - zt[:-1, :]) * cphih_over_dphi, 0.0)
            zeros_row = jnp.zeros((1, nlon), dtype=zt.dtype)
            zdty_s = jnp.concatenate([zdty_int, zeros_row], axis=0)
            zdty_n = jnp.concatenate([zeros_row, zdty_int], axis=0)
            zdtdt = ((zdtx_e - zdtx_w) * inv_dlam_cphi2 + (zdty_s - zdty_n) * inv_dmue) * zfac
            return jnp.where(sea2d, zt + zdtdt * zdelt, zt)

        zt_end = lax.fori_loop(0, nsub, _substep, zt_init)
        dz = (zt_end - zt_init).reshape((-1,))
        return jnp.where(yls < 1.0, zt_flat + dz, zt_flat)

    out_layers = [_diffuse_layer(psst_layers[k], hdiffk[k]) for k in range(nlev_oce)]
    return jnp.stack(out_layers, axis=0)


def ocean_vdiffo_core(yls, psst_layers, ymld_layers, vdiffk, dtmix):
    """Exact upstream ``oceanmod.f90::vdiffo`` (lines 1216-1282, Thomas tridiagonal).

    Args:
      yls: ``(nhor,)`` land-sea mask.
      psst_layers: ``(nlev_oce, nhor)`` ocean layer temperatures [K] (``nlev_oce >= 2``).
      ymld_layers: ``(nlev_oce, nhor)`` layer thicknesses [m].
      vdiffk: ``(nlev_oce - 1,)`` interface vertical diffusivities [m^2/s].
      dtmix: ocean timestep [s].
    """
    nlev = psst_layers.shape[0]
    if nlev <= 1:
        return psst_layers
    sea = yls < 1.0
    # Interface coefficients zk[k] for k=0..nlev-2
    zk = [
        jnp.where(sea, dtmix * vdiffk[k] * 2.0 / (ymld_layers[k + 1] + ymld_layers[k]), 0.0)
        for k in range(nlev - 1)
    ]

    zebs = [None] * (nlev - 1)
    ztn = [None] * (nlev - 1)

    # Top layer (k=0)
    d0 = ymld_layers[0] + zk[0]
    d0_safe = jnp.where(sea, d0, 1.0)
    zebs[0] = jnp.where(sea, zk[0] / d0_safe, 0.0)
    ztn[0] = jnp.where(sea, ymld_layers[0] * psst_layers[0] / d0_safe, 0.0)

    # Middle layers (k=1..nlev-2)
    for k in range(1, nlev - 1):
        dk = ymld_layers[k] + zk[k] + zk[k - 1] * (1.0 - zebs[k - 1])
        dk_safe = jnp.where(sea, dk, 1.0)
        zebs[k] = jnp.where(sea, zk[k] / dk_safe, 0.0)
        ztn[k] = jnp.where(sea, (psst_layers[k] * ymld_layers[k] + zk[k - 1] * ztn[k - 1]) / dk_safe, 0.0)

    # Bottom layer (k=nlev-1)
    out = [None] * nlev
    db = ymld_layers[nlev - 1] + zk[nlev - 2] * (1.0 - zebs[nlev - 2])
    db_safe = jnp.where(sea, db, 1.0)
    out[nlev - 1] = jnp.where(
        sea,
        (psst_layers[nlev - 1] * ymld_layers[nlev - 1] + zk[nlev - 2] * ztn[nlev - 2]) / db_safe,
        psst_layers[nlev - 1],
    )

    # Back-substitution
    for k in range(nlev - 2, -1, -1):
        out[k] = jnp.where(sea, ztn[k] + zebs[k] * out[k + 1], psst_layers[k])

    return jnp.stack(out, axis=0)


def _ocean_addfc(
    yls, yiced, ycliced, yclsst2, yfsst2, ymld_top, zsst_top, yiflux,
    tfreeze, crhoi, clfi, crhos, cps, dtmix,
):
    """Exact upstream ``oceanmod.f90::addfc`` + ``mkiflx`` (lines 1018-1188)."""
    denom_cp = crhos * cps
    zcpsdt = dtmix / jnp.where(jnp.abs(denom_cp) > 1.0e-30, denom_cp, 1.0)
    zcpsdt_safe = jnp.where(jnp.abs(zcpsdt) > 1.0e-30, zcpsdt, 1.0)
    ymld_safe = jnp.where(jnp.abs(ymld_top) > 1.0e-30, ymld_top, 50.0)
    dtmix_safe = jnp.where(jnp.abs(dtmix) > 1.0e-30, dtmix, 1.0)

    sea = yls < 1.0
    no_ice = sea & (yiced <= 0.0)
    ice_clim = sea & (yiced > 0.0) & (ycliced > 0.0)
    ice_noclim = sea & (yiced > 0.0) & (ycliced <= 0.0)

    ztfreeze = jnp.where(ice_clim, yclsst2, tfreeze)

    # Case (a): no ice
    zsst_a = zsst_top + yfsst2 * zcpsdt / ymld_safe
    yifluxr_a = jnp.zeros_like(zsst_top)

    # Case (b): ice and climatological ice
    b_cool = (zsst_top > yclsst2) & (yfsst2 < 0.0)
    b_warm = (zsst_top < yclsst2) & (yfsst2 > 0.0)
    zflx_b_raw = (yclsst2 - zsst_top) * ymld_top / zcpsdt_safe
    zflx_b = jnp.where(
        b_cool,
        jnp.maximum(zflx_b_raw, yfsst2),
        jnp.where(b_warm, jnp.minimum(zflx_b_raw, yfsst2), 0.0),
    )
    b_adj = b_cool | b_warm
    zsst_b = jnp.where(b_adj, zsst_top + zflx_b * zcpsdt / ymld_safe, zsst_top)
    yifluxr_b = jnp.where(b_adj, -(yfsst2 - zflx_b), -yfsst2)

    # Case (c): ice but no climatological ice
    zsst_c0 = zsst_top + yfsst2 * zcpsdt / ymld_safe
    c_melt = zsst_c0 > tfreeze
    zflxm = jnp.where(c_melt, yiced * crhoi * clfi / dtmix_safe, 0.0)
    zsst_c = jnp.where(c_melt, zsst_c0 - zflxm * zcpsdt / ymld_safe, zsst_c0)
    yifluxr_c = jnp.where(c_melt, -zflxm, 0.0)

    zsst = jnp.where(no_ice, zsst_a, jnp.where(ice_clim, zsst_b, jnp.where(ice_noclim, zsst_c, zsst_top)))
    yifluxr = jnp.where(no_ice, yifluxr_a, jnp.where(ice_clim, yifluxr_b, jnp.where(ice_noclim, yifluxr_c, 0.0)))

    # Residual cooling payback (oceanmod.f90:1093-1098)
    m_pay = sea & (zsst > ztfreeze) & (yiflux > 0.0)
    zflx_p = jnp.maximum((ztfreeze - zsst) * ymld_top / zcpsdt_safe, -yiflux)
    zsst = jnp.where(m_pay, zsst + zflx_p * zcpsdt / ymld_safe, zsst)
    yiflux_out = jnp.where(m_pay, yiflux + zflx_p, yiflux)

    # Floor at tfreeze (oceanmod.f90:1102-1105)
    m_flr = sea & (zsst < tfreeze)
    yifluxr = jnp.where(m_flr, yifluxr + (tfreeze - zsst) * ymld_top / zcpsdt_safe, yifluxr)
    zsst = jnp.where(m_flr, tfreeze, zsst)

    # mkiflx (oceanmod.f90:1167-1170)
    yiflux_out = jnp.where(sea, yiflux_out + yifluxr, yiflux_out)
    return zsst, yiflux_out


def ocean_step_full_core(
    nlat: int,
    nlon: int,
    nocean: int,
    nfluko_ocean: int,
    nhdiff_ocean: int,
    yls,
    yiced,
    yheat,
    yfldo,
    ymld_layers,
    ysst_layers,
    yclsst2,
    ycliced,
    yfsst_clim,
    hdiffk,
    vdiffk,
    dlam,
    cphi,
    dphi,
    cphih,
    dmue,
    tfreeze,
    crhos,
    crhoi,
    cps,
    clfi,
    dtmix,
    taunc_ocean_sec,
):
    """Exact upstream ``oceanmod.f90::oceanstep`` (lines 448-545) for all slab/AMIP/Q-flux modes.

    Args:
      ymld_layers: ``(nlev_oce, nhor)`` layer thicknesses [m].
      ysst_layers: ``(nlev_oce, nhor)`` layer temperatures [K].
      yfldo: ``(nhor,)`` deep-ocean heat flux from LSG [W/m^2] (zeros when ``nlsg != 1``).

    Returns:
      ``(ysst_layers_out, yiflux_out, yfsst2_diag)``.
    """
    nlev_oce = ysst_layers.shape[0]
    denom_cp = crhos * cps
    zcpsdt = dtmix / jnp.where(jnp.abs(denom_cp) > 1.0e-30, denom_cp, 1.0)
    zcpsdt_safe = jnp.where(jnp.abs(zcpsdt) > 1.0e-30, zcpsdt, 1.0)
    ymld_top = ymld_layers[0]
    ymld_top_safe = jnp.where(jnp.abs(ymld_top) > 1.0e-30, ymld_top, 50.0)
    dtmix_safe = jnp.where(jnp.abs(dtmix) > 1.0e-30, dtmix, 1.0)

    sea = yls < 1.0
    m_open = sea & (yiced <= 0.0)
    m_ice = sea & (yiced > 0.0)

    # 1. mksst: surface + deep-ocean heat flux (oceanmod.f90:802-808)
    ysst_old_top = ysst_layers[0]
    zsst_top = jnp.where(m_open, ysst_old_top + (yheat + yfldo) * zcpsdt / ymld_top_safe, ysst_old_top)
    yiflux = jnp.where(m_ice, -yfldo - yheat, 0.0)

    # 2. mkiflux: exact upstream checks pre-update ysst_old_top < tfreeze (oceanmod.f90:990-993)
    m_frz = sea & (ysst_old_top < tfreeze)
    yiflux = jnp.where(m_frz, yiflux + (tfreeze - zsst_top) * ymld_top / zcpsdt_safe, yiflux)
    zsst_top = jnp.where(m_frz, tfreeze, zsst_top)
    zsst = ysst_layers.at[0].set(zsst_top)

    # 3. Horizontal diffusion hdiffo (oceanmod.f90:837-857)
    if nhdiff_ocean > 0:
        zsst = ocean_hdiffo_core(
            nlat, nlon, yls, zsst, hdiffk, dlam, cphi, dphi, cphih, dmue, dtmix,
        )
        m_pay_h = sea & (zsst[0] > tfreeze) & (yiflux > 0.0)
        zflx_h = jnp.maximum((tfreeze - zsst[0]) * ymld_top / zcpsdt_safe, -yiflux)
        zsst = zsst.at[0].set(jnp.where(m_pay_h, zsst[0] + zflx_h * zcpsdt / ymld_top_safe, zsst[0]))
        yiflux = jnp.where(m_pay_h, yiflux + zflx_h, yiflux)

    # 4. Vertical diffusion vdiffo when nlev_oce > 1 (oceanmod.f90:897-914)
    if nlev_oce > 1:
        zsst = ocean_vdiffo_core(yls, zsst, ymld_layers, vdiffk, dtmix)
        m_pay_v = sea & (zsst[0] > tfreeze) & (yiflux > 0.0)
        zflx_v = jnp.maximum((tfreeze - zsst[0]) * ymld_top / zcpsdt_safe, -yiflux)
        zsst = zsst.at[0].set(jnp.where(m_pay_v, zsst[0] + zflx_v * zcpsdt / ymld_top_safe, zsst[0]))
        yiflux = jnp.where(m_pay_v, yiflux + zflx_v, yiflux)

    # 5. Under-ice tfreeze clamp when nocean > 0 and nfluko == 0 (oceanmod.f90:936-942)
    if nocean > 0 and nfluko_ocean == 0:
        zflx_c = (tfreeze - zsst[0]) * ymld_top / zcpsdt_safe
        zsst = zsst.at[0].set(jnp.where(m_ice, zsst[0] + zflx_c * zcpsdt / ymld_top_safe, zsst[0]))
        yiflux = jnp.where(m_ice, yiflux + zflx_c, yiflux)

    # 6. Prescribed AMIP SST (nocean == 0) vs flux correction (nfluko == 1/2) (oceanmod.f90:460-514)
    if nocean == 0:
        zcmdt = denom_cp / dtmix_safe
        yfsst2 = jnp.where(sea, zcmdt * (yclsst2 - zsst[0]) * ymld_top, 0.0)
        zsst = zsst.at[0].set(jnp.where(sea, yclsst2, zsst[0]))
    elif nfluko_ocean == 1:
        yfsst2 = yfsst_clim
        ztop_new, yiflux = _ocean_addfc(
            yls, yiced, ycliced, yclsst2, yfsst2, ymld_top, zsst[0], yiflux,
            tfreeze, crhoi, clfi, crhos, cps, dtmix,
        )
        zsst = zsst.at[0].set(ztop_new)
    elif nfluko_ocean == 2:
        yfsst2 = jnp.where(
            sea,
            jnp.where(
                taunc_ocean_sec > 0.0,
                denom_cp * (yclsst2 - zsst[0]) * ymld_top / jnp.where(taunc_ocean_sec > 0.0, taunc_ocean_sec, 1.0),
                (denom_cp / dtmix_safe) * (yclsst2 - zsst[0]) * ymld_top - yheat,
            ),
            0.0,
        )
        ztop_new, yiflux = _ocean_addfc(
            yls, yiced, ycliced, yclsst2, yfsst2, ymld_top, zsst[0], yiflux,
            tfreeze, crhoi, clfi, crhos, cps, dtmix,
        )
        zsst = zsst.at[0].set(ztop_new)
    else:
        yfsst2 = jnp.zeros_like(zsst[0])

    return zsst, yiflux, yfsst2
