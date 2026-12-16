from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5, 6))
def dyn_sp2fc_core(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qmat, sp, fc):
    """JAX-native batched inverse Legendre transform (spectral -> Fourier) via triangular einsum."""
    valid = (
        nlat >= 1 and nlon >= 2 * ntp1 and nlon % 2 == 0
        and ncsp == ntp1 * (ntp1 + 1) // 2 and nesp == 2 * ncsp
        and qmat.shape[0] == nlat and qmat.shape[1] == ncsp
        and sp.shape[1] == nesp and fc.shape[1] == nlat * nlon
        and sp.shape[0] == fc.shape[0]
    )
    if not valid:
        return jnp.zeros_like(fc)

    nv = sp.shape[0]
    m_idx, n_idx = jnp.triu_indices(ntp1)
    q_mn = jnp.zeros((nlat, ntp1, ntp1), dtype=qmat.dtype).at[:, m_idx, n_idx].set(qmat)
    sp_c = sp.reshape((nv, ncsp, 2))
    sp_mn = jnp.zeros((nv, ntp1, ntp1, 2), dtype=sp.dtype).at[:, m_idx, n_idx, :].set(sp_c)

    fc_tp = jnp.einsum("lmn,vmnc->vlmc", q_mn, sp_mn)
    n_modes = nlon // 2
    if n_modes > ntp1:
        pad = jnp.zeros((nv, nlat, n_modes - ntp1, 2), dtype=fc.dtype)
        fc_full = jnp.concatenate([fc_tp, pad], axis=2)
    else:
        fc_full = fc_tp
    return fc_full.reshape((nv, nlat * nlon)).astype(fc.dtype)


def dyn_sp2fc(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qmat, sp, fc):
    return dyn_sp2fc_core(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qmat, sp, fc)
