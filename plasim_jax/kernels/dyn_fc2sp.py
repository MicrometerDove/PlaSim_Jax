from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5, 6))
def dyn_fc2sp_core(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qc, fc, sp):
    """JAX-native symmetry-conserving direct Legendre transform (Fourier -> spectral)."""
    valid = (
        nlat >= 2 and nlat % 2 == 0 and nlon >= 2 * ntp1 and nlon % 2 == 0
        and ncsp == ntp1 * (ntp1 + 1) // 2 and nesp == 2 * ncsp
        and qc.shape[0] == nlat and qc.shape[1] == ncsp
        and fc.shape[1] == nlat * nlon and sp.shape[1] == nesp
        and fc.shape[0] == sp.shape[0]
    )
    if not valid:
        return jnp.zeros_like(sp)

    nv = fc.shape[0]
    nh = nlat // 2
    m_idx, n_idx = jnp.triu_indices(ntp1)
    sym_mn = ((jnp.arange(ntp1)[:, None] + jnp.arange(ntp1)[None, :]) % 2) == 0

    qc_mn = jnp.zeros((nh, ntp1, ntp1), dtype=qc.dtype).at[:, m_idx, n_idx].set(qc[:nh, :])
    f4 = fc.reshape((nv, nlat, nlon // 2, 2))[:, :, :ntp1, :]
    f_n = f4[:, :nh, :, :]
    f_s = f4[:, nlat - 1 : nlat - 1 - nh : -1, :, :]

    sp_plus = jnp.einsum("lmn,vlmc->vmnc", qc_mn, f_n + f_s)
    sp_minus = jnp.einsum("lmn,vlmc->vmnc", qc_mn, f_n - f_s)
    sp_mn = jnp.where(sym_mn[None, :, :, None], sp_plus, sp_minus)
    return sp_mn[:, m_idx, n_idx, :].reshape((nv, nesp)).astype(sp.dtype)


def dyn_fc2sp(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qc, fc, sp):
    return dyn_fc2sp_core(nhor, nlon, nlat, nesp, ncsp, ntp1, nlev, qc, fc, sp)
