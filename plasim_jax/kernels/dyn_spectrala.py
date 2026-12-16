from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2, 3, 4, 5))
def dyn_spectrala_core(
    nspp, nlev, ntru, nadv, nqspec, nkits,
    dsigma, t0, g_mat, tau_mat, bm1, rnindex, sop,
    sdm, stm, szm, sqm, spm, sdp, stp, szp, sqp, spp,
    sdt, stt, szt, sqt, spt,
    delt, delt2, pnu, pnu21,
):
    """JAX-native Hoskins-Simmons semi-implicit Helmholtz solve, leapfrog, and RA filter part 1."""
    nz = min(
        dsigma.shape[0], t0.shape[0], g_mat.shape[0], g_mat.shape[1],
        tau_mat.shape[0], tau_mat.shape[1], bm1.shape[1], bm1.shape[2],
        sdm.shape[0], stm.shape[0], szm.shape[0], sqm.shape[0],
        sdp.shape[0], stp.shape[0], szp.shape[0], sqp.shape[0],
        sdt.shape[0], stt.shape[0], szt.shape[0], sqt.shape[0],
    )
    ns = min(rnindex.shape[0], sop.shape[0], spm.shape[0], spp.shape[0], spt.shape[0], sdp.shape[1])

    apm = spm[:ns]
    adm = sdm[:nz, :ns]
    azm = szm[:nz, :ns]
    atm = stm[:nz, :ns]
    adt = sdt[:nz, :ns]
    aqm = sqm[:nz, :ns]
    sdt_cur = sdt[:nz, :ns]
    stt_cur = stt[:nz, :ns]
    spt_cur = spt[:ns]

    if nadv > 0:
        # g_jax[jlev, k] = g_fort[k, jlev]
        zgt = g_mat[:nz, :nz] @ stt_cur
        zgm = g_mat[:nz, :nz] @ atm

        jn = jnp.rint(rnindex[:ns]).astype(jnp.int32)
        valid_jn = (jn > 0) & (jn <= bm1.shape[0])
        jn_idx = jnp.clip(jn - 1, 0, max(bm1.shape[0] - 1, 0))
        zq = jnp.where(valid_jn, 1.0 / jnp.maximum(jn * (jn + 1), 1), 0.0)

        t0_v = t0[:nz, None]
        zt = zgt - t0_v * spt_cur[None, :]
        zm = zgm + t0_v * spm[:ns][None, :]
        za = adt * zq[None, :] + sop[:ns][None, :]
        zb = adm * zq[None, :]
        zz = zb + delt * (zm + za + delt * zt)  # (nz, ns)

        # bm1_jax[jn_idx, jlev, jlev2] = bm1_fort[jlev2, jlev, jn]
        bm1_sel = bm1[jn_idx, :nz, :nz]  # (ns, nz, nz)
        sdt_sol = jnp.einsum("slk,ks->ls", bm1_sel, zz)
        sdt_cur = jnp.where(valid_jn[None, :], sdt_sol, 0.0)
        if ns >= 2:
            sdt_cur = sdt_cur.at[:, :2].set(0.0)

        spt_cur = spt_cur + jnp.einsum("k,ks->s", dsigma[:nz], sdt_cur)
        stt_cur = stt_cur - tau_mat[:nz, :nz] @ sdt_cur

    if nkits == 0:
        spm_new = pnu21 * spp[:ns] + pnu * apm
        sdm_new = pnu21 * sdp[:nz, :ns] + pnu * adm
        szm_new = pnu21 * szp[:nz, :ns] + pnu * azm
        stm_new = pnu21 * stp[:nz, :ns] + pnu * atm
        sqm_new = pnu21 * sqp[:nz, :ns] + pnu * aqm if nqspec == 1 else sqm[:nz, :ns]
    else:
        spm_new, sdm_new, szm_new, stm_new, sqm_new = spm[:ns], sdm[:nz, :ns], szm[:nz, :ns], stm[:nz, :ns], sqm[:nz, :ns]

    if nadv > 0:
        spp_new = apm - delt2 * spt_cur
        sdp_new = 2.0 * sdt_cur - adm
        stp_new = delt2 * stt_cur + atm
        szp_new = delt2 * szt[:nz, :ns] + azm
        sqp_new = delt2 * sqt[:nz, :ns] + aqm if nqspec == 1 else sqp[:nz, :ns]
    else:
        spp_new, sdp_new, stp_new, szp_new = apm, adm, atm, azm
        sqp_new = aqm if nqspec == 1 else sqp[:nz, :ns]

    if ns >= 2:
        spp_new = spp_new.at[:2].set(0.0)

    def _put2(val, orig):
        return orig.at[:nz, :ns].set(val) if (orig.shape[0] != nz or orig.shape[1] != ns) else val

    def _put1(val, orig):
        return orig.at[:ns].set(val) if orig.shape[0] != ns else val

    return (
        _put2(sdm_new, sdm), _put2(stm_new, stm), _put2(szm_new, szm), _put2(sqm_new, sqm), _put1(spm_new, spm),
        _put2(sdp_new, sdp), _put2(stp_new, stp), _put2(szp_new, szp), _put2(sqp_new, sqp), _put1(spp_new, spp),
        _put2(sdt_cur, sdt), _put2(stt_cur, stt), _put1(spt_cur, spt),
        delt, delt2, pnu, pnu21,
    )


def dyn_spectrala(
    nspp, nlev, ntru, nadv, nqspec, nkits,
    dsigma, t0, g_mat, tau_mat, bm1, rnindex, sop,
    sdm, stm, szm, sqm, spm, sdp, stp, szp, sqp, spp,
    sdt, stt, szt, sqt, spt,
    delt, delt2, pnu, pnu21,
):
    return dyn_spectrala_core(
        nspp, nlev, ntru, nadv, nqspec, nkits,
        dsigma, t0, g_mat, tau_mat, bm1, rnindex, sop,
        sdm, stm, szm, sqm, spm, sdp, stp, szp, sqp, spp,
        sdt, stt, szt, sqt, spt,
        delt, delt2, pnu, pnu21,
    )
