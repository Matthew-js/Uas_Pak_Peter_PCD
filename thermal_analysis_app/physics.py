import numpy as np

H = 6.626e-34      # konstanta Planck (J.s)

C = 2.998e8        # kecepatan cahaya (m/s)

K_B = 1.381e-23    # konstanta Boltzmann (J/K)

WIEN_B = 2.898e-3  # konstanta pergeseran Wien (m.K)

RHO = 1.438e-2     # h*c/k_B (m.K), dipakai pada koreksi emisivitas

def planck_radiance(wavelength_um, temp_k):
    """Persamaan (1). Radiansi spektral benda hitam, W m^-2 sr^-1 um^-1."""
    lam = np.asarray(wavelength_um, dtype=float) * 1e-6
    b = (2 * H * C**2 / lam**5) / np.expm1(H * C / (lam * K_B * temp_k))
    return b * 1e-6  # per meter -> per mikrometer

def wien_peak_wavelength(temp_k):
    """Persamaan (2). Panjang gelombang puncak emisi (um)."""
    return WIEN_B / temp_k * 1e6
