"""Pure-Python reader for PlaSim ASCII/SERVICE (.sra) surface boundary files."""
from pathlib import Path
from typing import Optional
import numpy as np


def default_data_root() -> Path:
    """Return the bundled plasim_jax/data directory."""
    return Path(__file__).resolve().parent / "data"


def resolve_data_dir(
    nlat: int,
    resolution: Optional[str] = None,
    data_dir: Optional[Path] = None,
    planet: str = "earth",
) -> Path:
    """Locate the directory containing ``N{nlat:03d}_surf_*.sra`` files."""
    if data_dir is not None:
        return Path(data_dir)
    root = default_data_root()
    ntru = (2 * nlat - 1) // 3
    res_tag = resolution.upper() if resolution else f"T{ntru}"
    candidates = []
    if planet.lower() == "mars":
        candidates.append(root / f"{res_tag}_mars")
        candidates.append(root / f"T{ntru}_mars")
    candidates.append(root / res_tag)
    candidates.append(root / f"T{ntru}")
    for c in candidates:
        if c.is_dir():
            return c
    return candidates[0]


def read_sra(path: Path, nhor: int, klot: int = 1) -> np.ndarray:
    """Parse a PlaSim formatted ``.sra`` file matching ``surfmod::get_surf_array``.

    Each record consists of an 8-integer SERVICE header line followed by
    ``nhor`` whitespace-separated floating-point values.

    Returns:
      - ``klot == 1``: ``(nhor,)`` float64 array
      - ``klot > 1``:  ``(klot, nhor)`` float64 array (JAX-native layout,
        with 12-month -> 14-month cyclic expansion matching Fortran indices 0..13).
    """
    tokens = Path(path).read_text().split()
    rec_len = 8 + nhor
    if len(tokens) < rec_len:
        raise ValueError(f"SRA file {path} truncated: expected >= {rec_len} tokens, got {len(tokens)}")

    n_avail = len(tokens) // rec_len
    n_read = min(n_avail, klot)
    out = np.zeros((klot, nhor), dtype=np.float64)
    for j in range(n_read):
        start = j * rec_len + 8
        out[j, :] = np.asarray(tokens[start : start + nhor], dtype=np.float64)

    if klot == 1:
        return out[0]

    if n_read < klot:
        if n_read == 12 and klot == 14:
            # Shift months 1..12 into indices 1..12, wrap Dec->0 and Jan->13
            out[1:13, :] = out[0:12, :]
            out[0, :] = out[12, :]
            out[13, :] = out[1, :]
        elif n_read == 1 and klot == 14:
            out[1:14, :] = out[0:1, :]
        else:
            raise ValueError(
                f"SRA file {path}: expected {klot} records (or 1/12 for cyclic expansion), found {n_read}"
            )
    return out


def read_surface_field(
    data_dir: Path,
    nlat: int,
    code: int,
    nhor: int,
    klot: int = 1,
    default: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, bool]:
    """Read ``N{nlat:03d}_surf_{code:04d}.sra`` if present; otherwise return default."""
    fname = f"N{nlat:03d}_surf_{code:04d}.sra"
    fpath = Path(data_dir) / fname
    if fpath.is_file():
        return read_sra(fpath, nhor, klot=klot), True
    if default is not None:
        return np.array(default, dtype=np.float64, copy=True), False
    shape = (nhor,) if klot == 1 else (klot, nhor)
    return np.zeros(shape, dtype=np.float64), False
