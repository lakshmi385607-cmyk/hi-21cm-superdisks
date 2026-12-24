import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label

from .mock import Cube


def subtract_continuum(cube: Cube, line_free: np.ndarray, order: int = 1) -> Cube:
    """Fit a polynomial to the line-free channels of every pixel and subtract it."""
    if line_free.sum() <= order + 1:
        raise ValueError("not enough line-free channels")
    x = cube.velocity / np.abs(cube.velocity).max()
    basis = np.vander(x, order + 1)
    flat = cube.data.reshape(len(x), -1)
    coef, *_ = np.linalg.lstsq(basis[line_free], flat[line_free], rcond=None)
    residual = (flat - basis @ coef).reshape(cube.data.shape)
    return Cube(residual, cube.velocity, cube.pixel, cube.beam)


def robust_rms(data: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(data - np.median(data))))


def source_mask(
    cube: Cube, line_free: np.ndarray, snr=4.0, smooth=(1.5, 1.5, 1.5), min_voxels=200, grow=2
):
    """Smooth-and-clip mask of large connected regions, grown to include their faint edges."""
    s = gaussian_filter(cube.data, smooth)
    regions, _ = label(s > snr * robust_rms(s[line_free]))
    sizes = np.bincount(regions.ravel())
    keep = sizes >= min_voxels
    keep[0] = False
    mask = keep[regions]
    return binary_dilation(mask, iterations=grow) if grow and mask.any() else mask


def moments(cube: Cube, mask: np.ndarray):
    """Integrated intensity (Jy/beam km/s), mean velocity and dispersion (km/s).

    Noise can push a weighted mean outside the masked channels; such pixels are blanked.
    """
    d = np.where(mask, cube.data, 0.0)
    v = cube.velocity[:, None, None]
    total = d.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        m1 = np.where(total > 0, (d * v).sum(0) / total, np.nan)
        lo = np.where(mask, v, np.inf).min(0)
        hi = np.where(mask, v, -np.inf).max(0)
        m1 = np.where((m1 >= lo) & (m1 <= hi), m1, np.nan)
        var = np.where(total > 0, (d * (v - m1) ** 2).sum(0) / total, np.nan)
    return total * cube.dv, m1, np.sqrt(np.clip(var, 0, None))


def spectrum(cube: Cube, mask: np.ndarray) -> np.ndarray:
    """Total spectrum in Jy over the mask's sky footprint."""
    return cube.data[:, mask.any(0)].sum(1) / cube.beam_pixels


def total_flux(cube: Cube, mask: np.ndarray) -> float:
    """Masked line flux in Jy km/s."""
    return float(cube.data[mask].sum() * cube.dv / cube.beam_pixels)


def line_width(velocity, spec, level=0.5) -> float:
    """Width between the outermost crossings of `level` * peak, linearly interpolated."""
    cut = level * spec.max()
    i = np.flatnonzero(spec >= cut)
    a, b = i[0], i[-1]
    if a == 0 or b == len(spec) - 1:
        raise ValueError("line reaches the edge of the band")
    lo = np.interp(cut, spec[[a - 1, a]], velocity[[a - 1, a]])
    hi = np.interp(cut, spec[[b + 1, b]], velocity[[b + 1, b]])
    return float(abs(hi - lo))
