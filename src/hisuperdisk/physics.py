"""Standard 21 cm relations. Velocities in km/s, flux densities in Jy, distances in Mpc."""

import numpy as np

NU_HI = 1420.40575177  # MHz
C_KMS = 299792.458


def freq_to_velocity(freq_mhz):
    """Optical-convention velocity, cz."""
    return C_KMS * (NU_HI / np.asarray(freq_mhz) - 1)


def brightness_temperature(s_jy_beam, bmaj, bmin, freq_mhz=NU_HI):
    """Jy/beam to K for a Gaussian beam with FWHM axes in arcsec."""
    return 1.222e6 * np.asarray(s_jy_beam) / ((freq_mhz / 1e3) ** 2 * bmaj * bmin)


def column_density_emission(tb_dv):
    """N(HI) in cm^-2 from integrated brightness (K km/s), optically thin."""
    return 1.823e18 * np.asarray(tb_dv)


def column_density_absorption(tau_dv, t_spin=100.0, covering=1.0):
    """N(HI) in cm^-2 from integrated optical depth (km/s)."""
    return 1.823e18 * t_spin * np.asarray(tau_dv) / covering


def hi_mass(flux_jy_kms, distance_mpc):
    """HI mass in Msun, optically thin, low redshift."""
    return 2.356e5 * distance_mpc**2 * np.asarray(flux_jy_kms)
