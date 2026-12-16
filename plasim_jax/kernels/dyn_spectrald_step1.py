from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2, 3))
def dyn_spectrald_step1_core(
    nspp, nlev, nqspec, nsponge,
    damp, tfrc, tdissd, tdissz, tdisst, tdissq, srp, sakpp,
    sdp, stp, szp, sqp, spp, sdt, stt, szt, sqt,
    zsdt1, zsdt2, zszt1, zszt2,
    plavor, delt2, dampsp,
):
    """JAX-native diabatic tendency addition + implicit biharmonic diffusion and drag."""
    nz = min(
        damp.shape[0], tfrc.shape[0], tdissd.shape[0], tdissz.shape[0],
        tdisst.shape[0], tdissq.shape[0], srp.shape[0], sakpp.shape[0],
        sdp.shape[0], stp.shape[0], szp.shape[0], sqp.shape[0],
    )
    ns = min(srp.shape[1], sakpp.shape[1], sdp.shape[1], spp.shape[0])

    szp_a = szp[:nz, :ns] + delt2 * szt[:nz, :ns]
    stp_a = stp[:nz, :ns] + delt2 * stt[:nz, :ns]
    sdp_a = sdp[:nz, :ns] + delt2 * sdt[:nz, :ns]
    sqp_a = sqp[:nz, :ns] + delt2 * sqt[:nz, :ns] if nqspec == 1 else sqp[:nz, :ns]

    d_v = damp[:nz, None]
    f_v = tfrc[:nz, None]
    td_v = tdissd[:nz, None]
    tz_v = tdissz[:nz, None]
    tt_v = tdisst[:nz, None]
    tq_v = tdissq[:nz, None]
    sak = sakpp[:nz, :ns]

    def _sdiv(num, den):
        return num / jnp.where(jnp.abs(den) > 1.0e-30, den, 1.0)

    stt_a = _sdiv((-d_v - tt_v * sak) * stp_a + d_v * srp[:nz, :ns], 1.0 + delt2 * (d_v + tt_v * sak))
    sqt_a = _sdiv(-tq_v * sak * sqp_a, 1.0 + delt2 * tq_v * sak) if nqspec == 1 else sqt[:nz, :ns]

    zsdt1_a = _sdiv(-f_v * sdp_a, 1.0 + delt2 * f_v)
    zsdt2_a = _sdiv(-td_v * sak * sdp_a, 1.0 + delt2 * td_v * sak)
    sdt_a = zsdt1_a + zsdt2_a

    zszt1_a = _sdiv(-f_v * szp_a, 1.0 + delt2 * f_v)
    zszt2_a = _sdiv(-tz_v * sak * szp_a, 1.0 + delt2 * tz_v * sak)
    szt_a = zszt1_a + zszt2_a

    spp_a = spp[:ns]
    if ns >= 2:
        spp_a = spp_a.at[:2].set(0.0)
    if ns >= 3:
        p_t1 = _sdiv(plavor * tfrc[:nz], 1.0 + delt2 * tfrc[:nz])
        p_t2 = _sdiv(plavor * tdissz[:nz] * sak[:, 2], 1.0 + delt2 * tdissz[:nz] * sak[:, 2])
        zszt1_a = zszt1_a.at[:, 2].add(p_t1)
        zszt2_a = zszt2_a.at[:, 2].add(p_t2)
        szt_a = szt_a.at[:, 2].add(p_t1 + p_t2)

    if nsponge > 0 and nz >= 2:
        stt_a = stt_a.at[0, :].add(dampsp * (stp_a[1, :] - stp_a[0, :]))

    def _put2(val, orig):
        return orig.at[:nz, :ns].set(val) if (orig.shape[0] != nz or orig.shape[1] != ns) else val

    def _put1(val, orig):
        return orig.at[:ns].set(val) if orig.shape[0] != ns else val

    return (
        _put2(sdp_a, sdp), _put2(stp_a, stp), _put2(szp_a, szp), _put2(sqp_a, sqp), _put1(spp_a, spp),
        _put2(sdt_a, sdt), _put2(stt_a, stt), _put2(szt_a, szt), _put2(sqt_a, sqt),
        _put2(zsdt1_a, zsdt1), _put2(zsdt2_a, zsdt2), _put2(zszt1_a, zszt1), _put2(zszt2_a, zszt2),
        plavor, delt2, dampsp,
    )


def dyn_spectrald_step1(
    nspp, nlev, nqspec, nsponge,
    damp, tfrc, tdissd, tdissz, tdisst, tdissq, srp, sakpp,
    sdp, stp, szp, sqp, spp, sdt, stt, szt, sqt,
    zsdt1, zsdt2, zszt1, zszt2,
    plavor, delt2, dampsp,
):
    return dyn_spectrald_step1_core(
        nspp, nlev, nqspec, nsponge,
        damp, tfrc, tdissd, tdissz, tdisst, tdissq, srp, sakpp,
        sdp, stp, szp, sqp, spp, sdt, stt, szt, sqt,
        zsdt1, zsdt2, zszt1, zszt2,
        plavor, delt2, dampsp,
    )
