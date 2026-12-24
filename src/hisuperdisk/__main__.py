"""Run the full pipeline on a mock cube, print the measurements and save a figure."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import line_width, moments, source_mask, spectrum, subtract_continuum, total_flux
from .mock import make_cube
from .physics import brightness_temperature, column_density_emission, hi_mass

parser = argparse.ArgumentParser(prog="hisuperdisk")
parser.add_argument("--flux", type=float, default=8.0, help="input line flux, Jy km/s")
parser.add_argument("--distance", type=float, default=100.0, help="Mpc")
args = parser.parse_args()

raw = make_cube(args.flux)
free = np.abs(raw.velocity) > 400
cube = subtract_continuum(raw, free)
mask = source_mask(cube, free)
if not mask.any():
    raise SystemExit("no line emission detected")
m0, m1, _ = moments(cube, mask)
nhi = column_density_emission(brightness_temperature(m0, cube.beam, cube.beam))
spec = spectrum(cube, mask)
flux = total_flux(cube, mask)
print(f"flux      {flux:.2f} Jy km/s (input {args.flux:.2f})")
print(f"HI mass   {hi_mass(flux, args.distance):.2e} Msun at {args.distance:g} Mpc")
print(f"peak N_HI {nhi.max():.2e} cm^-2")
print(f"W50       {line_width(cube.velocity, spec):.0f} km/s")

half = raw.data.shape[1] * raw.pixel / 120
box = dict(origin="lower", extent=(-half, half, -half, half))
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8), constrained_layout=True)
images = (
    (raw.data[free].mean(0), "Continuum [Jy/beam]", "magma"),
    (np.where(m0 > 0, nhi / 1e20, np.nan), r"$N_{HI}$ [$10^{20}$ cm$^{-2}$]", "viridis"),
    (m1, "Velocity [km/s]", "RdBu_r"),
)
for a, (img, title, cmap) in zip(ax, images, strict=False):
    lim = dict(vmin=-250, vmax=250) if cmap == "RdBu_r" else {}
    fig.colorbar(a.imshow(img, cmap=cmap, **lim, **box), ax=a)
    a.set(title=title, xlabel="arcmin", ylabel="arcmin")
ax[3].step(cube.velocity, spec * 1e3, where="mid")
ax[3].set(title="Integrated spectrum", xlabel="Velocity [km/s]", ylabel="mJy")
Path("figures").mkdir(exist_ok=True)
fig.savefig("figures/mock_superdisk.png", dpi=130)
