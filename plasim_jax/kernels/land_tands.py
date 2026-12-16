from functools import partial
import jax
import jax.numpy as jnp

from .land_mktsoil import land_mktsoil_core

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2))
def land_tands_core(
    nhor, nlep, nlsoil, dls, dglac, dsoilz, dshfl, dlhfl, dflux, devap, dprl, dprc, dprs, dtsm,
    dts, dsnowz, dsnowt, dsoilt, dwater, dsmelt, dsndch,
    deltsec, tmelt, als, alv, dztop, dsmax, rhosnow, soildiff, sicediff, snowdiff, soilcap, sicecap, snowcap,
):
    """JAX-native land surface temperature, snowpack, snowmelt, and soil heat diffusion."""
    zsnowmax = 1.0
    nz = dsoilt.shape[0]
    dtype = dts.dtype

    dt_safe = jnp.where(jnp.abs(deltsec) > 1.0e-30, deltsec, 1.0)
    rho_safe = jnp.where(jnp.abs(rhosnow) > 1.0e-30, rhosnow, 330.0)
    lf_safe = jnp.where(jnp.abs(als - alv) > 1.0e-30, (als - alv) * 1000.0, 3.337e8)

    land = dls > 0.0
    dwater_out = jnp.zeros_like(dts)
    dsmelt_out = jnp.zeros_like(dts)
    dsndch_init = dsnowz
    zztop = jnp.full_like(dts, dztop)

    # Soil thermal properties per layer (nz, ncol)
    cap_col = sicecap * dglac + soilcap * (1.0 - dglac)
    diff_col = sicediff * dglac + soildiff * (1.0 - dglac)
    soilz_idx = jnp.clip(jnp.arange(nz), 0, max(dsoilz.shape[0] - 1, 0))
    soilz_1d = dsoilz[soilz_idx]

    zcap = jnp.broadcast_to(cap_col[None, :], dsoilt.shape)
    zdiff = jnp.broadcast_to(diff_col[None, :], dsoilt.shape)
    zsoilz = jnp.broadcast_to(soilz_1d[:, None], dsoilt.shape)

    dsnowt_cur = jnp.where(dsnowz == 0.0, tmelt, dsnowt)

    surf_idx = min(nlep, dflux.shape[0]) - 1
    zhfla = dshfl + dlhfl + dflux[surf_idx, :]

    # Precipitation distribution
    zdsnowz = jnp.where(dprs > 0.0, dprs, 0.0)
    zdsnowz = jnp.where(dsnowz > 0.0, zdsnowz + devap, zdsnowz)
    zsnowz_new = jnp.maximum(0.0, dsnowz + zdsnowz * deltsec)
    zdsnowz_eff = (zsnowz_new - dsnowz) / dt_safe
    dwater_out = jnp.where(land, devap + dprl + dprc - zdsnowz_eff, dwater_out)
    dsnowz_cur = jnp.where(land, zsnowz_new, dsnowz)

    def _blended_props(snz):
        zsntop = jnp.minimum(snz * 1000.0 / rho_safe, zztop)
        den_ct = zcap[0, :] * zsntop + snowcap * (zztop - zsntop)
        den_ct = jnp.where(jnp.abs(den_ct) > 1.0e-30, den_ct, 1.0)
        zctop = zcap[0, :] * snowcap * zztop / den_ct

        zsnow_rem = jnp.minimum(snz * 1000.0 / rho_safe, zsnowmax) - zsntop
        zsoilz1 = zsoilz[0, :] + zsnow_rem
        zsoilz1_safe = jnp.where(jnp.abs(zsoilz1) > 1.0e-30, zsoilz1, 1.0)

        den_df = snowdiff * zsoilz[0, :] + zdiff[0, :] * zsnow_rem
        den_df = jnp.where(jnp.abs(den_df) > 1.0e-30, den_df, 1.0)
        zdiff1 = zdiff[0, :] * snowdiff * zsoilz1 / den_df

        den_c1 = zcap[0, :] * zsnow_rem + snowcap * zsoilz[0, :]
        den_c1 = jnp.where(jnp.abs(den_c1) > 1.0e-30, den_c1, 1.0)
        zcap1 = zcap[0, :] * snowcap * zsoilz1 / den_c1
        return zctop, zsoilz1, zsoilz1_safe, zdiff1, zcap1

    zctop, zsoilz1, zsoilz1_safe, zdiff1, zcap1 = _blended_props(dsnowz_cur)

    # Implicit surface temperature w.r.t. conductive heat flux
    den_ts = zctop * zztop / dt_safe + 2.0 * zdiff1 / zsoilz1_safe
    den_ts_safe = jnp.where(jnp.abs(den_ts) > 1.0e-30, den_ts, 1.0)
    dts_calc = (zctop * zztop * dtsm / dt_safe + zhfla + 2.0 * zdiff1 * dsoilt[0, :] / zsoilz1_safe) / den_ts_safe
    dts_cur = jnp.where(land, dts_calc, dts)
    zhfls = jnp.where(land, 2.0 * zdiff1 / zsoilz1_safe * (dts_cur - dsoilt[0, :]), 0.0)

    # Snow melt
    melt_mask = land & (dsnowz_cur > 0.0) & (dts_cur > tmelt)
    dts_melt = jnp.where(melt_mask, tmelt, dts_cur)
    zhflm_raw = jnp.maximum(
        0.0,
        zhfla
        - zctop * zztop * (dts_melt - dtsm) / dt_safe
        + 2.0 * zdiff1 * (dsoilt[0, :] - dts_melt) / zsoilz1_safe,
    )
    zsnowz_m = jnp.maximum(0.0, dsnowz_cur - zhflm_raw * deltsec / lf_safe)
    zdsnowz_m = (zsnowz_m - dsnowz_cur) / dt_safe
    zhflm = jnp.where(melt_mask, -zdsnowz_m * lf_safe, 0.0)

    dsnowz_cur = jnp.where(melt_mask, zsnowz_m, dsnowz_cur)
    dsmelt_out = jnp.where(melt_mask, -zdsnowz_m, dsmelt_out)
    zhfls = jnp.where(melt_mask, 2.0 * zdiff1 / zsoilz1_safe * (dts_melt - dsoilt[0, :]), zhfls)
    dwater_out = jnp.where(melt_mask, dwater_out - zdsnowz_m, dwater_out)
    dts_cur = dts_melt

    zctop_m, zsoilz1_m, zsoilz1_ms, zdiff1_m, zcap1_m = _blended_props(dsnowz_cur)
    zctop = jnp.where(melt_mask, zctop_m, zctop)
    zsoilz1 = jnp.where(melt_mask, zsoilz1_m, zsoilz1)
    zsoilz1_safe = jnp.where(melt_mask, zsoilz1_ms, zsoilz1_safe)
    zdiff1 = jnp.where(melt_mask, zdiff1_m, zdiff1)
    zcap1 = jnp.where(melt_mask, zcap1_m, zcap1)

    # Correct surface temp and flux where snow totally melted
    all_melt = land & (dsnowz_cur == 0.0) & (zhflm > 0.0)
    den_ts2 = zctop * zztop / dt_safe + 2.0 * zdiff1 / zsoilz1_safe
    den_ts2_safe = jnp.where(jnp.abs(den_ts2) > 1.0e-30, den_ts2, 1.0)
    dts_am = (zctop * zztop * dtsm / dt_safe + zhfla - zhflm + 2.0 * zdiff1 * dsoilt[0, :] / zsoilz1_safe) / den_ts2_safe
    dts_cur = jnp.where(all_melt, dts_am, dts_cur)
    zhfls = jnp.where(all_melt, 2.0 * zdiff1 / zsoilz1_safe * (dts_cur - dsoilt[0, :]), zhfls)

    # Update top blended soil layer properties
    zsoilz = zsoilz.at[0, :].set(jnp.where(land, zsoilz1, zsoilz[0, :]))
    zcap = zcap.at[0, :].set(jnp.where(land, zcap1, zcap[0, :]))
    zdiff = zdiff.at[0, :].set(jnp.where(land, zdiff1, zdiff[0, :]))

    # Deep soil temperatures via mktsoil
    dsoilt_out, _, _ = land_mktsoil_core(
        nhor, nlsoil, dls, dglac, zhfls, zsoilz, zcap, zdiff, dsoilt, deltsec, tmelt
    )

    dsnowt_cur = jnp.where(land & (dsnowz_cur > 0.0), dts_cur, dsnowt_cur)

    # Limit snow depth to maximum dsmax
    cap_mask = (dsmax > 0.0) & land & (dsnowz_cur > dsmax)
    zdsnowz_cap = (dsmax - dsnowz_cur) / dt_safe
    zctop_safe = jnp.where(jnp.abs(zctop) > 1.0e-30, zctop, 1.0)
    zztop_safe = jnp.where(jnp.abs(zztop) > 1.0e-30, zztop, 1.0)
    dsnowz_cur = jnp.where(cap_mask, dsmax, dsnowz_cur)
    dwater_out = jnp.where(cap_mask, dwater_out - zdsnowz_cap, dwater_out)
    dts_cur = jnp.where(
        cap_mask,
        dts_cur + zdsnowz_cap * lf_safe * deltsec / zctop_safe / zztop_safe,
        dts_cur,
    )
    dsmelt_out = jnp.where(cap_mask, dsmelt_out - zdsnowz_cap, dsmelt_out)

    dsndch_out = jnp.where(land, (dsnowz_cur - dsndch_init) / dt_safe, dsndch_init)

    return (
        dts_cur.astype(dtype),
        dsnowz_cur.astype(dtype),
        dsnowt_cur.astype(dtype),
        dsoilt_out.astype(dtype),
        dwater_out.astype(dtype),
        dsmelt_out.astype(dtype),
        dsndch_out.astype(dtype),
        deltsec, tmelt, als, alv, dztop, dsmax, rhosnow,
        soildiff, sicediff, snowdiff, soilcap, sicecap, snowcap,
    )


def land_tands(
    nhor, nlep, nlsoil, dls, dglac, dsoilz, dshfl, dlhfl, dflux, devap, dprl, dprc, dprs, dtsm,
    dts, dsnowz, dsnowt, dsoilt, dwater, dsmelt, dsndch,
    deltsec, tmelt, als, alv, dztop, dsmax, rhosnow, soildiff, sicediff, snowdiff, soilcap, sicecap, snowcap,
):
    return land_tands_core(
        nhor, nlep, nlsoil, dls, dglac, dsoilz, dshfl, dlhfl, dflux, devap, dprl, dprc, dprs, dtsm,
        dts, dsnowz, dsnowt, dsoilt, dwater, dsmelt, dsndch,
        deltsec, tmelt, als, alv, dztop, dsmax, rhosnow, soildiff, sicediff, snowdiff, soilcap, sicecap, snowcap,
    )
