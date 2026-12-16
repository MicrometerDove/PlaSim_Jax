from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def dyn_calcgp_core(
    nhor, nlev, nlem, nqspec,
    sigma, sigmah, dsigma, rdsig, t0, t01s2, tkp, c_mat, g_mat, rcsq,
    gu, gv, gt, gd, gz, gq, gp, gpj, gpmt,
    gtn, gqn, guz, gvz, gvpp, gphi, dw, gut, gvt, gke, guq, gvq,
    akap, adv, rdbrv, psurf, ww,
):
    """JAX-native (nlev, nhor) nonlinear adiabatic gridpoint tendencies."""
    nz = min(
        sigma.shape[0], sigmah.shape[0], dsigma.shape[0], rdsig.shape[0],
        t0.shape[0], t01s2.shape[0], tkp.shape[0],
        c_mat.shape[0], c_mat.shape[1], g_mat.shape[0], g_mat.shape[1],
        gu.shape[0], gv.shape[0], gt.shape[0], gd.shape[0], gz.shape[0], gq.shape[0],
    )
    dtype = gt.dtype
    if nz < 2:
        z2 = jnp.zeros_like(gt)
        z1 = jnp.zeros_like(gp)
        return z2, z2, z2, z2, z1, z2, z2, z2, z2, z2, z2, z2, akap, adv, rdbrv, psurf, ww

    gu_a, gv_a, gt_a = gu[:nz, :], gv[:nz, :], gt[:nz, :]
    gd_a, gz_a, gq_a = gd[:nz, :], gz[:nz, :], gq[:nz, :]
    dsig = dsigma[:nz]
    rd = rdsig[:nz]
    sh = sigmah[:nz]
    t0_a = t0[:nz]
    t01 = t01s2[:nz]
    tkp_a = tkp[:nz]

    gp_safe = jnp.where(jnp.abs(gp) > 1.0e-30, gp, 1.0)
    rdbrv_safe = jnp.where(jnp.abs(rdbrv) > 1.0e-30, rdbrv, 0.622)
    rcsq_safe = jnp.where(jnp.abs(rcsq) > 1.0e-30, rcsq, 1.0)

    zvgpg = rcsq[None, :] * (gu_a * gpmt[None, :] + gv_a * gpj[None, :])
    if nqspec == 1:
        zq = jnp.maximum(gq_a / gp_safe[None, :], 0.0)
    else:
        zq = jnp.maximum(gq_a, 0.0)

    tfac = (gt_a + t0_a[:, None]) * (1.0 + (1.0 / rdbrv_safe - 1.0) * zq)
    ztv1 = tfac - t0_a[:, None]
    adv_den = 1.0 + adv * zq
    adv_den_safe = jnp.where(jnp.abs(adv_den) > 1.0e-30, adv_den, 1.0)
    ztv2 = tfac / adv_den_safe - t0_a[:, None]

    # Vertical integrals for sigma-dot and surface pressure tendency
    sumd_cum = jnp.cumsum(dsig[:, None] * gd_a, axis=0)
    gvp_cum = jnp.cumsum(dsig[:, None] * zvgpg, axis=0)
    zsumd_tot = sumd_cum[nz - 1, :]
    gvpp_out = gvp_cum[nz - 1, :]

    zsdotp = sh[:nz - 1, None] * (zsumd_tot + gvpp_out)[None, :] - (sumd_cum[:nz - 1, :] + gvp_cum[:nz - 1, :])
    gtd = zsdotp * (gt_a[1:nz, :] - gt_a[:nz - 1, :])
    gqm = zsdotp * (gq_a[1:nz, :] + gq_a[:nz - 1, :])
    gud = zsdotp * (gu_a[1:nz, :] - gu_a[:nz - 1, :])
    gvd = zsdotp * (gv_a[1:nz, :] - gv_a[:nz - 1, :])

    # Hydrostatic / omega triangular matrix products: c_jax[jlev, jlej] = c_fort[jlej, jlev]
    c_tril = jnp.tril(c_mat[:nz, :nz])
    ztpta = c_tril @ zvgpg
    ztptb = c_tril @ (zvgpg + gd_a)

    # Top level (0)
    zsum0 = gvp_cum[0, :]
    gtn_0 = (
        gt_a[0, :] * gd_a[0, :]
        - akap * ztv2[0, :] * gd_a[0, :]
        - rd[0] * (gtd[0, :] + t01[0] * (sh[0] * gvpp_out - zsum0))
    )
    gqn_0 = -rd[0] * gqm[0, :]
    guz_0 = -gu_a[0, :] * gz_a[0, :] - gpj * ztv1[0, :] - rd[0] * gvd[0, :]
    gvz_0 = gv_a[0, :] * gz_a[0, :] - gpmt * ztv1[0, :] - rd[0] * gud[0, :]
    dw_0 = gd_a[0, :] * gp * psurf * ww

    # Inner levels (1 .. nz-2)
    if nz > 2:
        sl = slice(1, nz - 1)
        gtn_mid = (
            gt_a[sl, :] * gd_a[sl, :]
            + akap * ztv2[sl, :] * (zvgpg[sl, :] - ztptb[sl, :])
            + tkp_a[sl, None] * (zvgpg[sl, :] - ztpta[sl, :])
            - rd[sl, None] * (
                gtd[1:nz - 1, :] + gtd[0:nz - 2, :]
                + gvpp_out[None, :] * (t01[sl] * sh[sl] + t01[0:nz - 2] * sh[0:nz - 2])[:, None]
                - gvp_cum[sl, :] * (t01[0:nz - 2] + t01[sl])[:, None]
                + zvgpg[sl, :] * (dsig[sl] * t01[0:nz - 2])[:, None]
            )
        )
        gqn_mid = -rd[sl, None] * (gqm[1:nz - 1, :] - gqm[0:nz - 2, :])
        guz_mid = -gu_a[sl, :] * gz_a[sl, :] - gpj[None, :] * ztv1[sl, :] - rd[sl, None] * (gvd[1:nz - 1, :] + gvd[0:nz - 2, :])
        gvz_mid = gv_a[sl, :] * gz_a[sl, :] - gpmt[None, :] * ztv1[sl, :] - rd[sl, None] * (gud[1:nz - 1, :] + gud[0:nz - 2, :])
        dw_mid = (zvgpg[sl, :] - ztptb[sl, :]) * (gp * psurf * ww)[None, :]

    # Bottom level (nz - 1)
    b = nz - 1
    gtn_bot = (
        gt_a[b, :] * gd_a[b, :]
        + akap * ztv2[b, :] * (zvgpg[b, :] - ztptb[b, :])
        + tkp_a[b] * (zvgpg[b, :] - ztpta[b, :])
        - rd[b] * (gtd[b - 1, :] + t01[b - 1] * (sh[b - 1] * gvpp_out - gvp_cum[b - 1, :]))
    )
    gqn_bot = rd[b] * gqm[b - 1, :]
    guz_bot = -gu_a[b, :] * gz_a[b, :] - gpj * ztv1[b, :] - rd[b] * gvd[b - 1, :]
    gvz_bot = gv_a[b, :] * gz_a[b, :] - gpmt * ztv1[b, :] - rd[b] * gud[b - 1, :]
    dw_bot = (zvgpg[b, :] - ztptb[b, :]) * gp * psurf * ww

    if nz > 2:
        gtn_a = jnp.concatenate([gtn_0[None, :], gtn_mid, gtn_bot[None, :]], axis=0)
        gqn_a = jnp.concatenate([gqn_0[None, :], gqn_mid, gqn_bot[None, :]], axis=0)
        guz_a = jnp.concatenate([guz_0[None, :], guz_mid, guz_bot[None, :]], axis=0)
        gvz_a = jnp.concatenate([gvz_0[None, :], gvz_mid, gvz_bot[None, :]], axis=0)
        dw_a = jnp.concatenate([dw_0[None, :], dw_mid, dw_bot[None, :]], axis=0)
    else:
        gtn_a = jnp.concatenate([gtn_0[None, :], gtn_bot[None, :]], axis=0)
        gqn_a = jnp.concatenate([gqn_0[None, :], gqn_bot[None, :]], axis=0)
        guz_a = jnp.concatenate([guz_0[None, :], guz_bot[None, :]], axis=0)
        gvz_a = jnp.concatenate([gvz_0[None, :], gvz_bot[None, :]], axis=0)
        dw_a = jnp.concatenate([dw_0[None, :], dw_bot[None, :]], axis=0)

    # Nonlinear geopotential terms: g_jax[jlev, k] = g_fort[k, jlev]
    gphi_a = (g_mat[:nz, :nz] @ (ztv1 - gt_a)) * (2.0 / rcsq_safe[None, :])

    gut_a = gu_a * gt_a
    gvt_a = gv_a * gt_a
    gke_a = gu_a * gu_a + gv_a * gv_a + gphi_a
    if nqspec == 1:
        guq_a = gu_a * gq_a
        gvq_a = gv_a * gq_a
    else:
        guq_a = jnp.zeros_like(gq_a)
        gvq_a = jnp.zeros_like(gq_a)

    def _pad(arr, template):
        if template.shape[0] > nz:
            return jnp.concatenate([arr, jnp.zeros_like(template[nz:, :])], axis=0).astype(dtype)
        return arr.astype(dtype)

    return (
        _pad(gtn_a, gtn), _pad(gqn_a, gqn), _pad(guz_a, guz), _pad(gvz_a, gvz),
        gvpp_out.astype(dtype), _pad(gphi_a, gphi), _pad(dw_a, dw),
        _pad(gut_a, gut), _pad(gvt_a, gvt), _pad(gke_a, gke), _pad(guq_a, guq), _pad(gvq_a, gvq),
        akap, adv, rdbrv, psurf, ww,
    )


def dyn_calcgp(
    nhor, nlev, nlem, nqspec,
    sigma, sigmah, dsigma, rdsig, t0, t01s2, tkp, c_mat, g_mat, rcsq,
    gu, gv, gt, gd, gz, gq, gp, gpj, gpmt,
    gtn, gqn, guz, gvz, gvpp, gphi, dw, gut, gvt, gke, guq, gvq,
    akap, adv, rdbrv, psurf, ww,
):
    return dyn_calcgp_core(
        nhor, nlev, nlem, nqspec,
        sigma, sigmah, dsigma, rdsig, t0, t01s2, tkp, c_mat, g_mat, rcsq,
        gu, gv, gt, gd, gz, gq, gp, gpj, gpmt,
        gtn, gqn, guz, gvz, gvpp, gphi, dw, gut, gvt, gke, guq, gvq,
        akap, adv, rdbrv, psurf, ww,
    )
