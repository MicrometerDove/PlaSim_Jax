from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5, 6))
def dyn_qtend_core(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qc, qe, qm, qn, uq, vq, q):
    """JAX-native symmetry-conserving direct Legendre moisture tendency transform."""
    valid = (
        nlat >= 2 and nlat % 2 == 0 and nlon >= 2 * ntp1 and nlon % 2 == 0
        and ncsp == ntp1 * (ntp1 + 1) // 2 and nesp == 2 * ncsp
        and qc.shape[0] == nlat and qc.shape[1] == ncsp
        and qe.shape[0] == nlat and qe.shape[1] == ncsp
        and qm.shape[0] == nlat and qm.shape[1] == ncsp
        and qn.shape[1] == nlat * nlon and uq.shape[1] == nlat * nlon and vq.shape[1] == nlat * nlon
        and q.shape[1] == nesp and qn.shape[0] == q.shape[0]
    )
    if not valid:
        return jnp.zeros_like(q)

    nv = qn.shape[0]
    nh = nlat // 2
    m_idx, n_idx = jnp.triu_indices(ntp1)
    sym_mn = ((jnp.arange(ntp1)[:, None] + jnp.arange(ntp1)[None, :]) % 2) == 0

    qc_mn = jnp.zeros((nh, ntp1, ntp1), dtype=qc.dtype).at[:, m_idx, n_idx].set(qc[:nh, :])
    qe_mn = jnp.zeros((nh, ntp1, ntp1), dtype=qe.dtype).at[:, m_idx, n_idx].set(qe[:nh, :])
    qm_mn = jnp.zeros((nh, ntp1, ntp1), dtype=qm.dtype).at[:, m_idx, n_idx].set(qm[:nh, :])

    def _ns(arr):
        a4 = arr.reshape((nv, nlat, nlon // 2, 2))[:, :, :ntp1, :]
        an = a4[:, :nh, :, :]
        as_ = a4[:, nlat - 1 : nlat - 1 - nh : -1, :, :]
        return an + as_, an - as_

    qn_p, qn_m = _ns(qn)
    uq_p, uq_m = _ns(uq)
    vq_p, vq_m = _ns(vq)

    qs0 = (
        jnp.einsum("lmn,vlm->vmn", qe_mn, vq_m[..., 0])
        + jnp.einsum("lmn,vlm->vmn", qc_mn, qn_p[..., 0])
        + jnp.einsum("lmn,vlm->vmn", qm_mn, uq_p[..., 1])
    )
    qs1 = (
        jnp.einsum("lmn,vlm->vmn", qe_mn, vq_m[..., 1])
        + jnp.einsum("lmn,vlm->vmn", qc_mn, qn_p[..., 1])
        - jnp.einsum("lmn,vlm->vmn", qm_mn, uq_p[..., 0])
    )
    qa0 = (
        jnp.einsum("lmn,vlm->vmn", qe_mn, vq_p[..., 0])
        + jnp.einsum("lmn,vlm->vmn", qc_mn, qn_m[..., 0])
        + jnp.einsum("lmn,vlm->vmn", qm_mn, uq_m[..., 1])
    )
    qa1 = (
        jnp.einsum("lmn,vlm->vmn", qe_mn, vq_p[..., 1])
        + jnp.einsum("lmn,vlm->vmn", qc_mn, qn_m[..., 1])
        - jnp.einsum("lmn,vlm->vmn", qm_mn, uq_m[..., 0])
    )

    q_mn = jnp.where(
        sym_mn[None, :, :, None],
        jnp.stack([qs0, qs1], axis=-1),
        jnp.stack([qa0, qa1], axis=-1),
    )
    return q_mn[:, m_idx, n_idx, :].reshape((nv, nesp)).astype(q.dtype)


def dyn_qtend(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qc, qe, qm, qn, uq, vq, q):
    return dyn_qtend_core(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qc, qe, qm, qn, uq, vq, q)
