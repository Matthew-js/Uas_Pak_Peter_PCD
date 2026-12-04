#!/usr/bin/env python3
"""Compatibility entry point for the thermal-analysis application."""

import sys

from thermal_analysis_app.cli import main
from thermal_analysis_app.hotspots import (
    detect_hotspots_contextual,
    detect_local_anomaly,
)
from thermal_analysis_app.landsat_math import (
    auto_urban_mask,
    brightness_to_lst,
    compute_suhi,
    dn_to_radiance,
    emissivity_from_ndvi,
    mtl_thermal_constants,
    ndbi_from_dn,
    ndvi_from_dn,
    parse_mtl,
    radiance_to_brightness_temp,
    reference_ring,
    toa_reflectance,
)
from thermal_analysis_app.physics import (
    planck_radiance,
    wien_peak_wavelength,
)

__all__ = [
    "auto_urban_mask",
    "brightness_to_lst",
    "compute_suhi",
    "detect_hotspots_contextual",
    "detect_local_anomaly",
    "dn_to_radiance",
    "emissivity_from_ndvi",
    "mtl_thermal_constants",
    "ndbi_from_dn",
    "ndvi_from_dn",
    "parse_mtl",
    "planck_radiance",
    "radiance_to_brightness_temp",
    "reference_ring",
    "toa_reflectance",
    "wien_peak_wavelength",
]

if __name__ == "__main__":
    main(["demo", "--out", "hasil"] if len(sys.argv) == 1 else None)
