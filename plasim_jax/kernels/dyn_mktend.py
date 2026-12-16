from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5, 6))
def dyn_mktend_core(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qc, qe, qm, qq, tn, fu, fv, ke, ut, vt, d, t, z):
    """JAX-native symmetry-conserving direct Legendre adiabatic tendencies (div, T, vort)."""
    valid = (
        nlat >= 2 and nlat % 2 == 0 and nlon >= 2 * ntp1 and nlon % 2 == 0
        and ncsp == ntp1 * (ntp1 + 1) // 2 and nesp == 2 * ncsp
        and qc.shape[0] == nlat and qc.shape[1] == ncsp
        and qe.shape[0] == nlat and qe.shape[1] == ncsp
        and qm.shape[0] == nlat and qm.shape[1] == ncsp
        and qq.shape[0] == nlat and qq.shape[1] == ncsp
        and tn.shape[1] == nlat * nlon and d.shape[1] == nesp
        and tn.shape[0] == d.shape[0]
    )
    if not valid:
        return jnp.zeros_like(d), jnp.zeros_like(t), jnp.zeros_like(z)

    nv = tn.shape[0]
    nh = nlat // 2
    m_idx, n_idx = jnp.triu_indices(ntp1)
    sym_mn = ((jnp.arange(ntp1)[:, None] + jnp.arange(ntp1)[None, :]) % 2) == 0

    qc_mn = jnp.zeros((nh, ntp1, ntp1), dtype=qc.dtype).at[:, m_idx, n_idx].set(qc[:nh, :])
    qe_mn = jnp.zeros((nh, ntp1, ntp1), dtype=qe.dtype).at[:, m_idx, n_idx].set(qe[:nh, :])
    qm_mn = jnp.zeros((nh, ntp1, ntp1), dtype=qm.dtype).at[:, m_idx, n_idx].set(qm[:nh, :])
    qq_mn = jnp.zeros((nh, ntp1, ntp1), dtype=qq.dtype).at[:, m_idx, n_idx].set(qq[:nh, :])

    def _ns(arr):
        a4 = arr.reshape((nv, nlat, nlon // 2, 2))[:, :, :ntp1, :]
        an = a4[:, :nh, :, :]
        as_ = a4[:, nlat - 1 : nlat - 1 - nh : -1, :, :]
        return an + as_, an - as_

    tn_p, tn_m = _ns(tn)
    fu_p, fu_m = _ns(fu)
    fv_p, fv_m = _ns(fv)
    ke_p, ke_m = _ns(ke)
    ut_p, ut_m = _ns(ut)
    vt_p, vt_m = _ns(vt)

    # Symmetric
    ds0 = jnp.einsum("lmn,vlm->vmn", qq_mn, ke_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", qe_mn, fv_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", qm_mn, fu_p[..., 1])
    ds1 = jnp.einsum("lmn,vlm->vmn", qq_mn, ke_p[..., 1]) - jnp.einsum("lmn,vlm->vmn", qe_mn, fv_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", qm_mn, fu_p[..., 0])
    ts0 = jnp.einsum("lmn,vlm->vmn", qe_mn, vt_m[..., 0]) + jnp.einsum("lmn,vlm->vmn", qc_mn, tn_p[..., 0]) + jnp.einsum("lmn,vlm->vmn", qm_mn, ut_p[..., 1])
    ts1 = jnp.einsum("lmn,vlm->vmn", qe_mn, vt_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", qc_mn, tn_p[..., 1]) - jnp.einsum("lmn,vlm->vmn", qm_mn, ut_p[..., 0])
    zs0 = jnp.einsum("lmn,vlm->vmn", qe_mn, fu_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", qm_mn, fv_p[..., 1])
    zs1 = jnp.einsum("lmn,vlm->vmn", qe_mn, fu_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", qm_mn, fv_p[..., 0])

    # Antisymmetric
    da0 = jnp.einsum("lmn,vlm->vmn", qq_mn, ke_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", qe_mn, fv_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", qm_mn, fu_m[..., 1])
    da1 = jnp.einsum("lmn,vlm->vmn", qq_mn, ke_m[..., 1]) - jnp.einsum("lmn,vlm->vmn", qe_mn, fv_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", qm_mn, fu_m[..., 0])
    ta0 = jnp.einsum("lmn,vlm->vmn", qe_mn, vt_p[..., 0]) + jnp.einsum("lmn,vlm->vmn", qc_mn, tn_m[..., 0]) + jnp.einsum("lmn,vlm->vmn", qm_mn, ut_m[..., 1])
    ta1 = jnp.einsum("lmn,vlm->vmn", qe_mn, vt_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", qc_mn, tn_m[..., 1]) - jnp.einsum("lmn,vlm->vmn", qm_mn, ut_m[..., 0])
    za0 = jnp.einsum("lmn,vlm->vmn", qe_mn, fu_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", qm_mn, fv_m[..., 1])
    za1 = jnp.einsum("lmn,vlm->vmn", qe_mn, fu_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", qm_mn, fv_m[..., 0])

    d_mn = jnp.where(sym_mn[None, :, :, None], jnp.stack([ds0, ds1], axis=-1), jnp.stack([da0, da1], axis=-1))
    t_mn = jnp.where(sym_mn[None, :, :, None], jnp.stack([ts0, ts1], axis=-1), jnp.stack([ta0, ta1], axis=-1))
    z_mn = jnp.where(sym_mn[None, :, :, None], jnp.stack([zs0, zs1], axis=-1), jnp.stack([za0, za1], axis=-1))

    return (
        d_mn[:, m_idx, n_idx, :].reshape((nv, nesp)).astype(d.dtype),
        t_mn[:, m_idx, n_idx, :].reshape((nv, nesp)).astype(t.dtype),
        z_mn[:, m_idx, n_idx, :].reshape((nv, nesp)).astype(z.dtype),
    )


def dyn_mktend(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qc, qe, qm, qq, tn, fu, fv, ke, ut, vt, d, t, z):
    return dyn_mktend_core(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qc, qe, qm, qq, tn, fu, fv, ke, ut, vt, d, t, z)
