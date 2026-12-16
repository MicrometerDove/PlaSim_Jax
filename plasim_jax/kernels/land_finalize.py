from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2))
def land_finalize_core(
    nhor, nlep, nlsoil, jm1_idx, jm2_idx, zgw2,
    dls, dglac, dforest, dwmax, dp, dalbcl, dts, dsnowz, dwatc, dsoilt,
    dalbclim, dtsm, dqs, dsnow, dalb, drhs, dtsoil, dtd2, dtd3, dtd4, dtd5, dt, dq,
    tmelt, rdbrv, ra1, ra2, ra4, albsmin, albsmax, albsminf, albsmaxf, albgmin, albgmax, drhsfull,
):
    """JAX-native land climatological albedo interpolation and surface diagnostics update."""
    nmon = dalbcl.shape[0]
    i1 = jnp.clip(jm1_idx - 1, 0, max(nmon - 1, 0))
    i2 = jnp.clip(jm2_idx - 1, 0, max(nmon - 1, 0))
    zgw1 = 1.0 - zgw2
    dalbclim_out = zgw1 * dalbcl[i1, :] + zgw2 * dalbcl[i2, :]

    land = dls > 0.0
    dtsm_out = jnp.where(land, dts, dtsm)

    t_den = dts - ra4
    t_den_safe = jnp.where(jnp.abs(t_den) > 1.0e-12, t_den, 1.0)
    dp_safe = jnp.where(jnp.abs(dp) > 1.0e-12, dp, 1.0e5)
    rdbrv_safe = jnp.where(jnp.abs(rdbrv) > 1.0e-12, rdbrv, 0.622)
    arg = jnp.clip(ra2 * (dts - tmelt) / t_den_safe, -700.0, 700.0)
    q_raw = rdbrv * ra1 * jnp.exp(arg) / dp_safe
    q_den = 1.0 - (1.0 / rdbrv_safe - 1.0) * q_raw
    q_den_safe = jnp.where(jnp.abs(q_den) > 1.0e-12, q_den, 1.0)
    q_sat = q_raw / q_den_safe
    dqs_out = jnp.where(land, q_sat, dqs)

    dsnow_out = jnp.where(land, dsnowz, dsnow)
    has_snow = dsnow_out > 0.0

    zalbmax = dforest * albsmaxf + (1.0 - dforest) * albsmax
    zalbmin = dforest * albsminf + (1.0 - dforest) * albsmin
    dt_rng = tmelt - 263.16
    dt_rng_safe = jnp.where(jnp.abs(dt_rng) > 1.0e-12, dt_rng, 10.0)
    zdalb = (zalbmax - zalbmin) * (dts - 263.16) / dt_rng_safe
    zalbsnow = jnp.maximum(zalbmin, jnp.minimum(zalbmax, zalbmax - zdalb))
    sn_den = jnp.where(jnp.abs(dsnow_out + 0.01) > 1.0e-30, dsnow_out + 0.01, 1.0)
    alb_snow = dalbclim_out + (zalbsnow - dalbclim_out) * dsnow_out / sn_den

    w_den = drhsfull * dwmax
    w_den_safe = jnp.where(jnp.abs(w_den) > 1.0e-30, w_den, 1.0)
    rhs_nosnow = jnp.where(dwmax > 0.0, jnp.minimum(1.0, dwatc / w_den_safe), drhs)

    dalb_land = jnp.where(has_snow, alb_snow, dalbclim_out)
    drhs_land = jnp.where(has_snow, 1.0, rhs_nosnow)
    dalb_out = jnp.where(land, dalb_land, dalb)
    drhs_out = jnp.where(land, drhs_land, drhs)

    # Glacier mask override
    glac = (dglac > 0.5) & land
    alb_glac = jnp.maximum(
        albgmin,
        jnp.minimum(albgmax, albgmax - (albgmax - albgmin) * (dts - 263.16) / dt_rng_safe),
    )
    dalb_out = jnp.where(glac, alb_glac, dalb_out)
    drhs_out = jnp.where(glac, 1.0, drhs_out)

    # Soil temperature diagnostics
    ns = dsoilt.shape[0]
    dtsoil_out = jnp.where(land, dsoilt[0, :], dtsoil)
    dtd2_out = jnp.where(land, dsoilt[min(1, ns - 1), :], dtd2) if nlsoil > 2 else dtd2
    dtd3_out = jnp.where(land, dsoilt[min(2, ns - 1), :], dtd3) if nlsoil > 3 else dtd3
    dtd4_out = jnp.where(land, dsoilt[min(3, ns - 1), :], dtd4) if nlsoil > 4 else dtd4
    dtd5_out = jnp.where(land, dsoilt[min(nlsoil, ns) - 1, :], dtd5)

    surf_idx = min(nlep, dt.shape[0]) - 1
    dt_out = dt.at[surf_idx, :].set(jnp.where(land, dts, dt[surf_idx, :]))
    dq_out = dq.at[surf_idx, :].set(jnp.where(land, dqs_out, dq[surf_idx, :]))

    return (
        dalbclim_out, dtsm_out, dqs_out, dsnow_out, dalb_out, drhs_out,
        dtsoil_out, dtd2_out, dtd3_out, dtd4_out, dtd5_out, dt_out, dq_out,
        tmelt, rdbrv, ra1, ra2, ra4, albsmin, albsmax, albsminf, albsmaxf, albgmin, albgmax, drhsfull,
    )


def land_finalize(
    nhor, nlep, nlsoil, jm1_idx, jm2_idx, zgw2,
    dls, dglac, dforest, dwmax, dp, dalbcl, dts, dsnowz, dwatc, dsoilt,
    dalbclim, dtsm, dqs, dsnow, dalb, drhs, dtsoil, dtd2, dtd3, dtd4, dtd5, dt, dq,
    tmelt, rdbrv, ra1, ra2, ra4, albsmin, albsmax, albsminf, albsmaxf, albgmin, albgmax, drhsfull,
):
    return land_finalize_core(
        nhor, nlep, nlsoil, jm1_idx, jm2_idx, zgw2,
        dls, dglac, dforest, dwmax, dp, dalbcl, dts, dsnowz, dwatc, dsoilt,
        dalbclim, dtsm, dqs, dsnow, dalb, drhs, dtsoil, dtd2, dtd3, dtd4, dtd5, dt, dq,
        tmelt, rdbrv, ra1, ra2, ra4, albsmin, albsmax, albsminf, albsmaxf, albgmin, albgmax, drhsfull,
    )
