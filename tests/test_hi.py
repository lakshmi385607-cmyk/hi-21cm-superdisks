import numpy as np
import pytest

from hisuperdisk import physics as ph
from hisuperdisk.analysis import (
    line_width,
    moments,
    source_mask,
    subtract_continuum,
    total_flux,
)
from hisuperdisk.mock import make_cube


@pytest.fixture(scope="module")
def reduced():
    raw = make_cube(flux=8.0)
    free = np.abs(raw.velocity) > 400
    cube = subtract_continuum(raw, free)
    return raw, free, cube, source_mask(cube, free)


def test_relations():
    assert ph.freq_to_velocity(ph.NU_HI) == 0
    assert ph.freq_to_velocity(ph.NU_HI / 1.01) == pytest.approx(0.01 * ph.C_KMS)
    # A 1 Jy/beam source in a 60 arcsec beam is about 168 K at 21 cm.
    assert ph.brightness_temperature(1, 60, 60) == pytest.approx(168, rel=0.01)
    assert ph.hi_mass(1, 10) == pytest.approx(2.356e7)
    assert ph.column_density_absorption(1, 100, 0.5) == pytest.approx(3.646e20)


def test_mass_and_column_density_agree():
    """Total mass from flux must match N(HI) summed over the same sky area."""
    flux, d_mpc, beam = 1.0, 50.0, 30.0
    area = np.pi / (4 * np.log(2)) * (beam / 206265 * d_mpc * 3.0857e24) ** 2
    n = ph.column_density_emission(ph.brightness_temperature(flux, beam, beam))
    assert n * area * 1.6735e-24 / 1.989e33 == pytest.approx(ph.hi_mass(flux, d_mpc), rel=0.01)


def test_continuum_is_removed(reduced):
    raw, free, cube, _ = reduced
    assert raw.data[free].max() > 0.4
    assert np.abs(cube.data[free].mean(0)).max() < 1e-3


def test_flux_recovery(reduced):
    _, _, cube, mask = reduced
    assert total_flux(cube, mask) == pytest.approx(8.0, rel=0.08)


def test_noise_only_cube_has_no_source():
    raw = make_cube(flux=0.0)
    free = np.abs(raw.velocity) > 400
    cube = subtract_continuum(raw, free)
    assert not source_mask(cube, free).any()


def test_rotation_is_recovered(reduced):
    _, _, cube, mask = reduced
    _, m1, _ = moments(cube, mask)
    assert np.nanmax(np.abs(m1)) < np.abs(cube.velocity).max()
    top, bottom = np.nanmedian(m1[44:48, 30:34]), np.nanmedian(m1[16:20, 30:34])
    assert top == pytest.approx(177, abs=20) and bottom == pytest.approx(-177, abs=20)


def test_line_width():
    v = np.linspace(-500, 500, 501)
    assert line_width(v, np.exp(-0.5 * (v / 50) ** 2)) == pytest.approx(2.3548 * 50, rel=0.01)


def test_continuum_needs_channels():
    with pytest.raises(ValueError):
        subtract_continuum(make_cube(), np.zeros(80, bool))
