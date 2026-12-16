"""LAFT JAX translation of plasim_rain::rain_mkdca (dry convective adjustment)."""

from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
from jax import lax


@functools.partial(jax.jit, static_argnames=("nhor", "nlev", "nlep"))
def rain_mkdca_core(nhor, nlev, nlep, sigma, dsigma, dt, dq, dtdt, dqdt, akap, deltsec2):
    """GPU-vectorized iterative dry convective adjustment using lax.while_loop."""
    nz = min(sigma.shape[0], dsigma.shape[0], dt.shape[0], dtdt.shape[0])
    ncol = dt.shape[1]
    sig = sigma[:nz]
    dsig = dsigma[:nz]

    zskap = jnp.maximum(sig, 1.0e-12) ** akap
    zt = dt[:nz, :] + dtdt[:nz, :] * deltsec2
    zth0 = zt / zskap[:, None]
    zq = dq[:nz, :] + dqdt[:nz, :] * deltsec2
    zqn0 = zq

    if nz > 1:  # [PY-IF] static shape
        k_1b_all = jnp.arange(1, nz + 1, dtype=jnp.int32)[:, None]
        k_1b_m = jnp.arange(1, nz, dtype=jnp.int32)
        max_iter = 2 * nz

        def cond_fn(state):
            _, _, jiter, active_any = state
            return active_any & (jiter <= max_iter)

        def body_fn(state):
            zth, zqn, jiter, _ = state
            icon = jnp.zeros((ncol,), dtype=jnp.int32)
            ibase = jnp.zeros((ncol,), dtype=jnp.int32)
            itop = jnp.full((ncol,), nz, dtype=jnp.int32)
            ztht = jnp.zeros((ncol,), dtype=jnp.float64)
            zqt = jnp.zeros((ncol,), dtype=jnp.float64)
            zsum1 = jnp.ones((ncol,), dtype=jnp.float64)
            zsum2 = jnp.zeros((ncol,), dtype=jnp.float64)
            zsumq1 = jnp.ones((ncol,), dtype=jnp.float64)
            zsumq2 = jnp.zeros((ncol,), dtype=jnp.float64)

            def find_step(carry, xs):
                ic, ib, it, s1, s2, sq1, sq2, tht, qt = carry
                jlev_1b, sk_k, sk_kp, ds_k, ds_kp, th_k, th_kp, q_k, q_kp = xs
                jlep_1b = jlev_1b + 1
                unst = th_k < th_kp
                ns1 = sk_kp * ds_kp + sk_k * ds_k
                ns2 = sk_kp * ds_kp * th_kp + sk_k * ds_k * th_k
                nsq1 = ds_kp + ds_k
                nsq2 = ds_kp * q_kp + ds_k * q_k
                s1_s = jnp.where(jnp.abs(ns1) > 1.0e-30, ns1, 1.0)
                sq1_s = jnp.where(jnp.abs(nsq1) > 1.0e-30, nsq1, 1.0)
                return (
                    jnp.where(unst, 1, ic),
                    jnp.where(unst, jlep_1b, ib),
                    jnp.where(unst, jlev_1b - 1, it),
                    jnp.where(unst, ns1, s1),
                    jnp.where(unst, ns2, s2),
                    jnp.where(unst, nsq1, sq1),
                    jnp.where(unst, nsq2, sq2),
                    jnp.where(unst, ns2 / s1_s, tht),
                    jnp.where(unst, nsq2 / sq1_s, qt),
                ), None

            (icon, ibase, itop, zsum1, zsum2, zsumq1, zsumq2, ztht, zqt), _ = lax.scan(
                find_step,
                (icon, ibase, itop, zsum1, zsum2, zsumq1, zsumq2, ztht, zqt),
                (k_1b_m, zskap[:-1], zskap[1:], dsig[:-1], dsig[1:], zth[:-1, :], zth[1:, :], zqn[:-1, :], zqn[1:, :]),
            )

            any_icon = jnp.sum(icon) > 0

            if nz > 2:  # [PY-IF] static shape
                def ext_step(carry, xs):
                    it, s1, s2, sq1, sq2, tht, qt = carry
                    jlev_1b, sk_k, ds_k, th_k, q_k = xs
                    ext = (it == jlev_1b) & (th_k < tht)
                    ns1 = s1 + sk_k * ds_k
                    ns2 = s2 + sk_k * ds_k * th_k
                    nsq1 = sq1 + ds_k
                    nsq2 = sq2 + ds_k * q_k
                    s1_s = jnp.where(jnp.abs(ns1) > 1.0e-30, ns1, 1.0)
                    sq1_s = jnp.where(jnp.abs(nsq1) > 1.0e-30, nsq1, 1.0)
                    return (
                        jnp.where(ext, jlev_1b - 1, it),
                        jnp.where(ext, ns1, s1),
                        jnp.where(ext, ns2, s2),
                        jnp.where(ext, nsq1, sq1),
                        jnp.where(ext, nsq2, sq2),
                        jnp.where(ext, ns2 / s1_s, tht),
                        jnp.where(ext, nsq2 / sq1_s, qt),
                    ), None

                (itop, zsum1, zsum2, zsumq1, zsumq2, ztht, zqt), _ = lax.scan(
                    ext_step,
                    (itop, zsum1, zsum2, zsumq1, zsumq2, ztht, zqt),
                    (
                        jnp.arange(nz - 2, 0, -1, dtype=jnp.int32),
                        zskap[:-2][::-1],
                        dsig[:-2][::-1],
                        zth[:-2, :][::-1],
                        zqn[:-2, :][::-1],
                    ),
                )

            in_mix = any_icon & (k_1b_all > itop[None, :]) & (k_1b_all <= ibase[None, :])
            zth_n = jnp.where(in_mix, ztht[None, :], zth)
            zqn_n = jnp.where(in_mix, zqt[None, :], zqn)
            jiter_n = jnp.where(any_icon, jiter + 1, jiter)
            return (zth_n, zqn_n, jiter_n, any_icon)

        zth_f, zqn_f, jiter_f, _ = lax.while_loop(
            cond_fn, body_fn, (zth0, zqn0, jnp.int32(0), jnp.bool_(True))
        )
        converged = jiter_f <= max_iter
    else:
        zth_f, zqn_f, converged = zth0, zqn0, jnp.bool_(True)

    zdtdt = jnp.where(converged, (zth_f * zskap[:, None] - zt) / deltsec2, 0.0)
    zdqdt = jnp.where(converged, (zqn_f - zq) / deltsec2, 0.0)

    dtdt = dtdt + jnp.concatenate([zdtdt, jnp.zeros_like(dtdt[nz:, :])], axis=0)
    dqdt = dqdt + jnp.concatenate([zdqdt, jnp.zeros_like(dqdt[nz:, :])], axis=0)
    return dtdt, dqdt, akap, deltsec2


def rain_mkdca(nhor, nlev, nlep, sigma, dsigma, dt, dq, dtdt, dqdt, akap, deltsec2):
    """LAFT wrapper for rain_mkdca."""
    return rain_mkdca_core(
        int(nhor), int(nlev), int(nlep),
        jnp.asarray(sigma, dtype=jnp.float64),
        jnp.asarray(dsigma, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(dq, dtype=jnp.float64),
        jnp.asarray(dtdt, dtype=jnp.float64),
        jnp.asarray(dqdt, dtype=jnp.float64),
        jnp.asarray(akap, dtype=jnp.float64),
        jnp.asarray(deltsec2, dtype=jnp.float64),
    )
