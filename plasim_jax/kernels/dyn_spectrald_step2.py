from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def dyn_spectrald_step2_core(
    nspp, nlev, nqspec, nkits,
    sdt, stt, szt, sqt,
    sdm, stm, szm, sqm, spm, sdp, stp, szp, sqp, spp,
    delt2, pnu,
):
    """JAX-native spectral diffusion addition and Robert-Asselin time filter part 2."""
    szp_out = szp + delt2 * szt
    stp_out = stp + delt2 * stt
    sdp_out = sdp + delt2 * sdt
    sqp_out = sqp + delt2 * sqt if nqspec == 1 else sqp

    if nkits == 0:
        szm_out = szm + pnu * szp_out
        stm_out = stm + pnu * stp_out
        sdm_out = sdm + pnu * sdp_out
        spm_out = spm + pnu * spp
        sqm_out = sqm + pnu * sqp_out if nqspec == 1 else sqm
    else:
        szm_out, stm_out, sdm_out, spm_out, sqm_out = szm, stm, sdm, spm, sqm

    return sdm_out, stm_out, szm_out, sqm_out, spm_out, sdp_out, stp_out, szp_out, sqp_out, delt2, pnu


def dyn_spectrald_step2(
    nspp, nlev, nqspec, nkits,
    sdt, stt, szt, sqt,
    sdm, stm, szm, sqm, spm, sdp, stp, szp, sqp, spp,
    delt2, pnu,
):
    return dyn_spectrald_step2_core(
        nspp, nlev, nqspec, nkits,
        sdt, stt, szt, sqt,
        sdm, stm, szm, sqm, spm, sdp, stp, szp, sqp, spp,
        delt2, pnu,
    )
