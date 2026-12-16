from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5, 6))
def dyn_dv2uv_core(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qu, qv, pd, pz, pu, pv, plavor):
    """JAX-native batched inverse Legendre transform (div, vort -> u*cos, v*cos)."""
    valid = (
        nlat >= 1 and nlon >= 2 * ntp1 and nlon % 2 == 0
        and ncsp == ntp1 * (ntp1 + 1) // 2 and nesp == 2 * ncsp and nesp >= 3
        and qu.shape[0] == nlat and qu.shape[1] == ncsp
        and qv.shape[0] == nlat and qv.shape[1] == ncsp
        and pd.shape[1] == nesp and pz.shape[1] == nesp
        and pu.shape[1] == nlat * nlon and pv.shape[1] == nlat * nlon
        and pd.shape[0] == pu.shape[0]
    )
    if not valid:
        return jnp.zeros_like(pu), jnp.zeros_like(pv), plavor

    nv = pd.shape[0]
    pz_adj = pz.at[:, 2].add(-plavor)
    m_idx, n_idx = jnp.triu_indices(ntp1)

    qu_mn = jnp.zeros((nlat, ntp1, ntp1), dtype=qu.dtype).at[:, m_idx, n_idx].set(qu)
    qv_mn = jnp.zeros((nlat, ntp1, ntp1), dtype=qv.dtype).at[:, m_idx, n_idx].set(qv)
    pd_mn = jnp.zeros((nv, ntp1, ntp1, 2), dtype=pd.dtype).at[:, m_idx, n_idx, :].set(pd.reshape((nv, ncsp, 2)))
    pz_mn = jnp.zeros((nv, ntp1, ntp1, 2), dtype=pz.dtype).at[:, m_idx, n_idx, :].set(pz_adj.reshape((nv, ncsp, 2)))

    pu_re = jnp.einsum("lmn,vmn->vlm", qv_mn, pz_mn[..., 0]) + jnp.einsum("lmn,vmn->vlm", qu_mn, pd_mn[..., 1])
    pu_im = jnp.einsum("lmn,vmn->vlm", qv_mn, pz_mn[..., 1]) - jnp.einsum("lmn,vmn->vlm", qu_mn, pd_mn[..., 0])
    pv_re = jnp.einsum("lmn,vmn->vlm", qu_mn, pz_mn[..., 1]) - jnp.einsum("lmn,vmn->vlm", qv_mn, pd_mn[..., 0])
    pv_im = -jnp.einsum("lmn,vmn->vlm", qu_mn, pz_mn[..., 0]) - jnp.einsum("lmn,vmn->vlm", qv_mn, pd_mn[..., 1])

    pu_tp = jnp.stack([pu_re, pu_im], axis=-1)
    pv_tp = jnp.stack([pv_re, pv_im], axis=-1)
    n_modes = nlon // 2
    if n_modes > ntp1:
        pad = jnp.zeros((nv, nlat, n_modes - ntp1, 2), dtype=pu.dtype)
        pu_full = jnp.concatenate([pu_tp, pad], axis=2)
        pv_full = jnp.concatenate([pv_tp, pad], axis=2)
    else:
        pu_full, pv_full = pu_tp, pv_tp

    return (
        pu_full.reshape((nv, nlat * nlon)).astype(pu.dtype),
        pv_full.reshape((nv, nlat * nlon)).astype(pv.dtype),
        plavor,
    )


def dyn_dv2uv(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qu, qv, pd, pz, pu, pv, plavor):
    return dyn_dv2uv_core(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qu, qv, pd, pz, pu, pv, plavor)
