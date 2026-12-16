"""Portable standalone smoke & multi-resolution tests for PlaSim-JAX.

Runs with zero Fortran runtime dependencies using only bundled ``.sra``
boundary data and analytical aquaplanet initialization.
"""
from __future__ import annotations

import os
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from plasim_jax import (
    PlasimConfig,
    init_plasim,
    plasim_step,
    plasim_step_with_diag,
    plasim_run,
    plasim_cold_start_run,
)


def test_t21_l10_standalone_and_vmap():
    consts, state0 = init_plasim("T21", nlev=10, kick=0, warmup=True)
    assert consts.cfg.nlat == 32 and consts.cfg.nlon == 64 and consts.cfg.nlev == 10
    s1, diag = plasim_step_with_diag(state0, consts)
    assert int(s1.nstep) == int(state0.nstep) + 1
    assert bool(jnp.all(jnp.isfinite(s1.st)))
    assert bool(jnp.all(jnp.isfinite(diag["dt"])))
    t_surf = float(jnp.mean(diag["dt"][-1]))
    assert 240.0 < t_surf < 320.0, f"Unexpected global mean surface T: {t_surf}"

    # Multi-step device-resident scan
    s_multi = plasim_run(s1, consts, 4)
    assert int(s_multi.nstep) == int(s1.nstep) + 4
    assert bool(jnp.all(jnp.isfinite(s_multi.st)))

    # Ensemble vmap over 4 parallel Earths
    ens0 = jax.tree.map(lambda x: jnp.broadcast_to(x, (4,) + x.shape).copy(), state0)
    ens1 = jax.jit(jax.vmap(lambda s: plasim_run(s, consts, 2)))(ens0)
    assert ens1.st.shape == (4, 10, 506)
    assert bool(jnp.all(jnp.isfinite(ens1.st)))


def test_multiresolution_and_aquaplanet():
    # T31/L10, T42/L10, T21/L5, T21/L20, and T63/L10 Aquaplanet (zero .sra files)
    cases = [
        dict(resolution="T21", nlev=5, kick=0),
        dict(resolution="T31", nlev=10, kick=0),
        dict(resolution="T42", nlev=10, kick=0),
        dict(resolution="T21", nlev=20, kick=0),
        dict(resolution="T63", nlev=10, naqua=1, kick=0),
    ]
    for kw in cases:
        consts, state_raw = init_plasim(warmup=False, **kw)
        s1 = plasim_cold_start_run(state_raw, consts, n_steps=2)
        assert int(s1.nstep) == int(state_raw.nstep) + 2
        assert bool(jnp.all(jnp.isfinite(s1.st)))
        assert bool(jnp.all(jnp.isfinite(s1.oce_ysst)))
        s2, diag = plasim_step_with_diag(s1, consts)
        assert bool(jnp.all(jnp.isfinite(diag["dt"])))
        assert bool(jnp.all(jnp.isfinite(s2.sp)))


def test_config_resolution_defaults():
    c21_5 = PlasimConfig.from_resolution("T21", nlev=5)
    assert c21_5.ntspd == 32 and c21_5.nshallow == 0 and c21_5.tswr1 == 0.02

    c31 = PlasimConfig.from_resolution("T31", nlev=10)
    assert c31.ntspd == 40 and c31.nshallow == 1 and c31.tswr2 == 0.067

    c42 = PlasimConfig.from_resolution("T42", nlev=10)
    assert c42.ntspd == 48 and c42.nhdiff == 16 and c42.ndel == 4 and c42.gamma_ev == 0.007


if __name__ == "__main__":
    test_config_resolution_defaults()
    test_t21_l10_standalone_and_vmap()
    test_multiresolution_and_aquaplanet()
    print("ALL PORTABLE STANDALONE TESTS PASSED!")
