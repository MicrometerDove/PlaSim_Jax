from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5, 6))
def dyn_uv2dv_core(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qe, qm, pu, pv, pd, pz):
    """JAX-native symmetry-conserving direct Legendre curl/divergence (u, v -> div, vort)."""
    valid = (
        nlat >= 2 and nlat % 2 == 0 and nlon >= 2 * ntp1 and nlon % 2 == 0
        and ncsp == ntp1 * (ntp1 + 1) // 2 and nesp == 2 * ncsp
        and qe.shape[0] == nlat and qe.shape[1] == ncsp
        and qm.shape[0] == nlat and qm.shape[1] == ncsp
        and pu.shape[1] == nlat * nlon and pv.shape[1] == nlat * nlon
        and pd.shape[1] == nesp and pz.shape[1] == nesp
        and pu.shape[0] == pd.shape[0]
    )
    if not valid:
        return jnp.zeros_like(pd), jnp.zeros_like(pz)

    nv = pu.shape[0]
    nh = nlat // 2
    m_idx, n_idx = jnp.triu_indices(ntp1)
    sym_mn = ((jnp.arange(ntp1)[:, None] + jnp.arange(ntp1)[None, :]) % 2) == 0

    qe_mn = jnp.zeros((nh, ntp1, ntp1), dtype=qe.dtype).at[:, m_idx, n_idx].set(qe[:nh, :])
    qm_mn = jnp.zeros((nh, ntp1, ntp1), dtype=qm.dtype).at[:, m_idx, n_idx].set(qm[:nh, :])

    u4 = pu.reshape((nv, nlat, nlon // 2, 2))[:, :, :ntp1, :]
    v4 = pv.reshape((nv, nlat, nlon // 2, 2))[:, :, :ntp1, :]
    u_p = u4[:, :nh, :, :] + u4[:, nlat - 1 : nlat - 1 - nh : -1, :, :]
    u_m = u4[:, :nh, :, :] - u4[:, nlat - 1 : nlat - 1 - nh : -1, :, :]
    v_p = v4[:, :nh, :, :] + v4[:, nlat - 1 : nlat - 1 - nh : -1, :, :]
    v_m = v4[:, :nh, :, :] - v4[:, nlat - 1 : nlat - 1 - nh : -1, :, :]

    # Symmetric modes: qe * diff, qm * sum
    pz_s0 = jnp.einsum("lmn,vlm->vmn", qe_mn, u_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", qm_mn, v_p[..., 1])
    pz_s1 = jnp.einsum("lmn,vlm->vmn", qe_mn, u_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", qm_mn, v_p[..., 0])
    pd_s0 = -jnp.einsum("lmn,vlm->vmn", qe_mn, v_m[..., 0]) - jnp.einsum("lmn,vlm->vmn", qm_mn, u_p[..., 1])
    pd_s1 = -jnp.einsum("lmn,vlm->vmn", qe_mn, v_m[..., 1]) + jnp.einsum("lmn,vlm->vmn", qm_mn, u_p[..., 0])

    # Antisymmetric modes: qe * sum, qm * diff
    pz_a0 = jnp.einsum("lmn,vlm->vmn", qe_mn, u_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", qm_mn, v_m[..., 1])
    pz_a1 = jnp.einsum("lmn,vlm->vmn", qe_mn, u_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", qm_mn, v_m[..., 0])
    pd_a0 = -jnp.einsum("lmn,vlm->vmn", qe_mn, v_p[..., 0]) - jnp.einsum("lmn,vlm->vmn", qm_mn, u_m[..., 1])
    pd_a1 = -jnp.einsum("lmn,vlm->vmn", qe_mn, v_p[..., 1]) + jnp.einsum("lmn,vlm->vmn", qm_mn, u_m[..., 0])

    pz_mn = jnp.where(
        sym_mn[None, :, :, None],
        jnp.stack([pz_s0, pz_s1], axis=-1),
        jnp.stack([pz_a0, pz_a1], axis=-1),
    )
    pd_mn = jnp.where(
        sym_mn[None, :, :, None],
        jnp.stack([pd_s0, pd_s1], axis=-1),
        jnp.stack([pd_a0, pd_a1], axis=-1),
    )
    return (
        pd_mn[:, m_idx, n_idx, :].reshape((nv, nesp)).astype(pd.dtype),
        pz_mn[:, m_idx, n_idx, :].reshape((nv, nesp)).astype(pz.dtype),
    )


def dyn_uv2dv(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qe, qm, pu, pv, pd, pz):
    return dyn_uv2dv_core(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qe, qm, pu, pv, pd, pz)
