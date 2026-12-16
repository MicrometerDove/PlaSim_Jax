from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1))
def sea_finalize_core(
    nhor, nlep, dls, dp, dtaux, dtauy,
    xts, xsst, xmld, xicec, xiced, xsnow, xsmelt, xsndch, zsnowold,
    dsst, dts, dqs, dmld, dicec, diced, dsnow, dsmelt, dsndch, drhs, dalb, dz0, dt, dq,
    ga, gascon, rdbrv, ra1, ra2, ra4, tmelt, albsea, albice, dz0sea, dz0ice, drhssea, drhsice, charnock, xdt,
):
    """JAX-native sea surface coupling finalization and Charnock roughness length."""
    sea = dls < 0.5
    xdt_safe = jnp.where(jnp.abs(xdt) > 1.0e-30, xdt, 1.0)
    zsndch = jnp.where(sea, xsndch + (xsnow - zsnowold) / xdt_safe, xsndch)

    dsst_out = jnp.where(sea, xsst, dsst)
    dts_out = jnp.where(sea, xts, dts)
    dmld_out = jnp.where(sea, xmld, dmld)
    dicec_out = jnp.where(sea, xicec, dicec)
    diced_out = jnp.where(sea, xiced, diced)
    dsnow_out = jnp.where(sea, xsnow, dsnow)
    dsmelt_out = jnp.where(sea, xsmelt, dsmelt)
    dsndch_out = jnp.where(sea, zsndch, dsndch)

    surf_idx = min(nlep, dt.shape[0]) - 1
    dt_surf = jnp.where(sea, dts_out, dt[surf_idx, :])
    dt_out = dt.at[surf_idx, :].set(dt_surf)

    t_den = dt_surf - ra4
    t_den_safe = jnp.where(jnp.abs(t_den) > 1.0e-12, t_den, 1.0)
    dp_safe = jnp.where(jnp.abs(dp) > 1.0e-12, dp, 1.0e5)
    rdbrv_safe = jnp.where(jnp.abs(rdbrv) > 1.0e-12, rdbrv, 0.622)
    ga_dp_safe = jnp.where(jnp.abs(ga * dp) > 1.0e-12, ga * dp, 9.8e5)

    arg = jnp.clip(ra2 * (dt_surf - tmelt) / t_den_safe, -700.0, 700.0)
    q_raw = rdbrv * ra1 * jnp.exp(arg) / dp_safe
    q_den = 1.0 - (1.0 / rdbrv_safe - 1.0) * q_raw
    q_den_safe = jnp.where(jnp.abs(q_den) > 1.0e-12, q_den, 1.0)
    q_sat = q_raw / q_den_safe
    dqs_out = jnp.where(sea, q_sat, dqs)
    dq_out = dq.at[surf_idx, :].set(jnp.where(sea, dqs_out, dq[surf_idx, :]))

    tau_mag = jnp.sqrt(jnp.maximum(0.0, dtaux * dtaux + dtauy * dtauy))
    zz0 = jnp.maximum(charnock * tau_mag * gascon * dt_surf / ga_dp_safe, dz0sea)
    drhs_out = jnp.where(sea, drhssea * (1.0 - dicec_out) + drhsice * dicec_out, drhs)
    dalb_out = jnp.where(
        sea,
        albsea * (1.0 - dicec_out) + dicec_out * jnp.minimum(albice, 0.5 + 0.025 * (273.0 - dts_out)),
        dalb,
    )
    dz0_out = jnp.where(sea, zz0 * (1.0 - dicec_out) + dz0ice * dicec_out, dz0)

    return (
        dsst_out, dts_out, dqs_out, dmld_out, dicec_out, diced_out, dsnow_out, dsmelt_out, dsndch_out,
        drhs_out, dalb_out, dz0_out, dt_out, dq_out,
        ga, gascon, rdbrv, ra1, ra2, ra4, tmelt, albsea, albice, dz0sea, dz0ice, drhssea, drhsice, charnock, xdt,
    )


def sea_finalize(
    nhor, nlep, dls, dp, dtaux, dtauy,
    xts, xsst, xmld, xicec, xiced, xsnow, xsmelt, xsndch, zsnowold,
    dsst, dts, dqs, dmld, dicec, diced, dsnow, dsmelt, dsndch, drhs, dalb, dz0, dt, dq,
    ga, gascon, rdbrv, ra1, ra2, ra4, tmelt, albsea, albice, dz0sea, dz0ice, drhssea, drhsice, charnock, xdt,
):
    return sea_finalize_core(
        nhor, nlep, dls, dp, dtaux, dtauy,
        xts, xsst, xmld, xicec, xiced, xsnow, xsmelt, xsndch, zsnowold,
        dsst, dts, dqs, dmld, dicec, diced, dsnow, dsmelt, dsndch, drhs, dalb, dz0, dt, dq,
        ga, gascon, rdbrv, ra1, ra2, ra4, tmelt, albsea, albice, dz0sea, dz0ice, drhssea, drhsice, charnock, xdt,
    )
