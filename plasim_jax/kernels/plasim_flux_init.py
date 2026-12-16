# ---------------------------------------------------------------------------
# Translated by: Gemini 4 Neon (gemini-4-neon)
# Pass: final
# ---------------------------------------------------------------------------
"""LAFT translation of PlaSim plasim_flux_init (scalar-only plain Python)."""


def plasim_flux_init(
    zumin_in,
    vdiff_lamm_in,
    vdiff_b_in,
    vdiff_c_in,
    vdiff_d_in,
    zumin,
    vdiff_lamm,
    vdiff_b,
    vdiff_c,
    vdiff_d,
):
    """Initialize plasim_flux module parameters (MODULE_VARIABLE_POLICY INOUT)."""
    zumin = float(zumin_in)
    vdiff_lamm = float(vdiff_lamm_in)
    vdiff_b = float(vdiff_b_in)
    vdiff_c = float(vdiff_c_in)
    vdiff_d = float(vdiff_d_in)
    return zumin, vdiff_lamm, vdiff_b, vdiff_c, vdiff_d
