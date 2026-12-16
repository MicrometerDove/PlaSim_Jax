from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


@partial(jax.jit, static_argnums=(0, 1, 2))
def land_mkradv_core(nhor, nlon, nlat, duroff, dvroff, darea, dls, driver, drunoff, deltsec):
    """JAX-native vectorized 2D periodic-zonal + meridional river runoff advection."""
    ncol = driver.shape[0]
    if nlon > 0 and nlat > 0 and ncol == nlon * nlat:
        # Fortran (nlon, nlat) stored lon-fastest -> C-order (nlat, nlon)
        zarea = darea.reshape((nlat, nlon))
        zuroff = duroff.reshape((nlat, nlon))
        zvroff = dvroff.reshape((nlat, nlon))
        zriver = driver.reshape((nlat, nlon))
        zroff = drunoff.reshape((nlat, nlon))
        zls = dls.reshape((nlat, nlon))

        area_safe = jnp.where(jnp.abs(zarea) > 1.0e-30, zarea, 1.0)
        zrivin = zriver * zarea * zls

        # Zonal advection across all (jlon, jlon+1 mod nlon) interfaces
        rivin_e = jnp.roll(zrivin, -1, axis=1)
        flux_e = jnp.where(zuroff > 0.0, zuroff * zrivin, zuroff * rivin_e)
        flux_w = jnp.roll(flux_e, 1, axis=1)
        zroff = zroff - flux_e / area_safe + flux_w / area_safe

        # Meridional advection (north-south stencil)
        zrip = jnp.concatenate([zrivin[1:, :], jnp.zeros((1, nlon), dtype=zrivin.dtype)], axis=0)
        v_flux = jnp.where(zvroff < 0.0, zvroff * zrivin, zvroff * zrip)
        zroff = zroff + v_flux / area_safe
        zrop = -v_flux
        zrop2 = jnp.concatenate([jnp.zeros((1, nlon), dtype=zrivin.dtype), zrop[:-1, :]], axis=0)
        zroff = zroff + zrop2 / area_safe

        drunoff_out = zroff.reshape((ncol,))
    else:
        drunoff_out = drunoff

    driver_out = jnp.where(dls > 0.0, driver + drunoff_out * deltsec, driver)
    return driver_out, drunoff_out, deltsec


def land_mkradv(nhor, nlon, nlat, duroff, dvroff, darea, dls, driver, drunoff, deltsec):
    return land_mkradv_core(nhor, nlon, nlat, duroff, dvroff, darea, dls, driver, drunoff, deltsec)
