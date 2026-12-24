"""Mock cube: a rotating gas slab crossing the gap between two radio lobes."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class Cube:
    data: np.ndarray  # (velocity, y, x), Jy/beam
    velocity: np.ndarray  # km/s
    pixel: float  # arcsec
    beam: float  # FWHM, arcsec (circular)

    @property
    def dv(self) -> float:
        return float(abs(self.velocity[1] - self.velocity[0]))

    @property
    def beam_pixels(self) -> float:
        """Beam solid angle in pixels, converting Jy/beam sums to Jy."""
        return np.pi / (4 * np.log(2)) * (self.beam / self.pixel) ** 2


def make_cube(
    flux=8.0, n=64, nchan=80, dv=20.0, pixel=10.0, beam=30.0, v_rot=180.0, sigma_v=25.0,
    lobe=0.5, noise=4e-4, seed=0,
):
    """`flux` is the total line flux in Jy km/s, `lobe` the peak continuum in Jy/beam."""
    vel = (np.arange(nchan) - (nchan - 1) / 2) * dv
    y, x = np.mgrid[:n, :n] - (n - 1) / 2
    fwhm = beam / pixel / 2.3548
    # Slab: long in y, thin in x, perpendicular to the lobe axis.
    slab = np.exp(-0.5 * ((x / 3) ** 2 + (y / 11) ** 2))
    v0 = v_rot * np.tanh(y / 6)
    line = np.exp(-0.5 * ((vel[:, None, None] - v0) / sigma_v) ** 2) * slab
    line = gaussian_filter(line, (0, fwhm, fwhm))
    cube = Cube(line, vel, pixel, beam)
    line *= flux * cube.beam_pixels / (line.sum() * dv)

    lobes = sum(np.exp(-0.5 * (((x - s * 16) / 5) ** 2 + (y / 4) ** 2)) for s in (-1, 1))
    slope = 1 + 1e-5 * vel[:, None, None]  # gentle spectral slope across the band
    rng = np.random.default_rng(seed)
    white = gaussian_filter(rng.normal(size=line.shape), (0, fwhm, fwhm))
    cube.data = line + lobe * lobes * slope + noise * white / white.std()
    return cube
