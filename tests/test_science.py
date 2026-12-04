import json

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from thermal_analysis_app.cli import main
from thermal_analysis_app.hotspots import detect_hotspots_contextual
from thermal_analysis_app.landsat_math import (
    compute_suhi,
    dn_to_radiance,
    landsat_clear_mask,
    parse_mtl_group,
    radiance_to_brightness_temp,
)
from thermal_analysis_app.physics import planck_radiance, wien_peak_wavelength
from thermal_analysis_app.raster_io import read_aligned_raster


def test_wien_peak_tracks_article_examples():
    assert wien_peak_wavelength(300) == pytest.approx(9.66, abs=0.02)
    assert wien_peak_wavelength(800) == pytest.approx(3.62, abs=0.02)


def test_planck_radiance_increases_with_temperature():
    assert planck_radiance(10.0, 800.0) > planck_radiance(10.0, 300.0)


def test_dn_calibration_round_trip_to_brightness_temperature():
    multiplier, additive, k1, k2 = 3.3420e-4, 0.1, 774.8853, 1321.0789
    expected_temperature = np.array([290.0, 300.0, 310.0])
    radiance = k1 / np.expm1(k2 / expected_temperature)
    digital_number = np.rint((radiance - additive) / multiplier).astype(np.uint16)

    measured_radiance = dn_to_radiance(digital_number, multiplier, additive)
    measured_temperature = radiance_to_brightness_temp(
        measured_radiance, k1, k2
    )

    np.testing.assert_allclose(measured_temperature, expected_temperature, atol=0.1)


def test_suhi_is_difference_between_urban_and_reference_means():
    temperatures = np.full((21, 21), 20.0)
    urban = np.zeros_like(temperatures, dtype=bool)
    urban[9:12, 9:12] = True
    temperatures[urban] = 25.0

    result, ring = compute_suhi(
        temperatures, urban, buffer_px=4, gap_px=1
    )

    assert result["dT_SUHI_C"] == pytest.approx(5.0)
    assert ring.any()
    assert not np.any(ring & urban)


def test_contextual_hotspot_uses_both_thermal_bands():
    rng = np.random.default_rng(42)
    t11 = 300 + rng.normal(0, 0.1, (31, 31))
    t4 = t11 + 8
    t4[15, 15] = 360
    t11[15, 15] = 305

    hotspots, rows = detect_hotspots_contextual(t4, t11)

    assert hotspots[15, 15]
    assert any(row["row"] == 15 and row["col"] == 15 for row in rows)


def test_landsat_cli_writes_temperature_products_and_suhi_summary(tmp_path):
    shape = (30, 30)
    thermal_dn = np.full(shape, 34_000, dtype=np.uint16)
    urban = np.zeros(shape, dtype=np.uint8)
    urban[10:20, 10:20] = 1
    thermal_dn[urban > 0] = 36_000
    red = np.full(shape, 10_000, dtype=np.uint16)
    nir = np.full(shape, 20_000, dtype=np.uint16)

    mtl = tmp_path / "scene_MTL.txt"
    mtl.write_text(
        "\n".join(
            [
                "RADIANCE_MULT_BAND_10 = 3.3420E-04",
                "RADIANCE_ADD_BAND_10 = 0.10000",
                "K1_CONSTANT_BAND_10 = 774.8853",
                "K2_CONSTANT_BAND_10 = 1321.0789",
                "REFLECTANCE_MULT_BAND_4 = 0.00002",
                "REFLECTANCE_ADD_BAND_4 = 0",
                "REFLECTANCE_MULT_BAND_5 = 0.00002",
                "REFLECTANCE_ADD_BAND_5 = 0",
            ]
        ),
        encoding="utf-8",
    )
    profile = {
        "driver": "GTiff",
        "height": shape[0],
        "width": shape[1],
        "count": 1,
        "transform": from_origin(112.5, -7.0, 0.001, 0.001),
        "crs": "EPSG:4326",
    }
    inputs = {"b10": thermal_dn, "b4": red, "b5": nir, "urban": urban}
    for name, array in inputs.items():
        with rasterio.open(
            tmp_path / f"{name}.tif",
            "w",
            dtype=array.dtype,
            **profile,
        ) as dataset:
            dataset.write(array, 1)

    output = tmp_path / "result"
    main(
        [
            "landsat",
            "--mtl",
            str(mtl),
            "--b10",
            str(tmp_path / "b10.tif"),
            "--b4",
            str(tmp_path / "b4.tif"),
            "--b5",
            str(tmp_path / "b5.tif"),
            "--urban-mask",
            str(tmp_path / "urban.tif"),
            "--buffer-px",
            "6",
            "--gap-px",
            "1",
            "--out",
            str(output),
        ]
    )

    summary = json.loads((output / "ringkasan.json").read_text(encoding="utf-8"))
    assert summary["SUHI"]["dT_SUHI_C"] > 0
    assert (output / "lst_C.tif").exists()
    assert (output / "peta_landsat.png").exists()
    assert (output / "hotspot_landsat.csv").exists()
    with rasterio.open(output / "lst_C.tif") as dataset:
        assert dataset.crs == "EPSG:4326"
        assert dataset.transform == profile["transform"]


def test_raster_alignment_rejects_different_dimensions(tmp_path):
    path = tmp_path / "misaligned.npy"
    np.save(path, np.zeros((3, 4)))

    with pytest.raises(SystemExit, match="ukuran yang diharapkan"):
        read_aligned_raster(path, None, (4, 4), None, "Band 4")


def test_qa_pixel_mask_excludes_cloud_flags_but_keeps_clear_water():
    qa = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128], dtype=np.uint16)

    np.testing.assert_array_equal(
        landsat_clear_mask(qa),
        [True, False, False, False, False, False, False, True, True],
    )


def test_mtl_group_uses_level2_reflectance_scaling(tmp_path):
    mtl = tmp_path / "scene_MTL.txt"
    mtl.write_text(
        "GROUP = LEVEL2_SURFACE_REFLECTANCE_PARAMETERS\n"
        "  REFLECTANCE_MULT_BAND_4 = 2.75e-05\n"
        "  REFLECTANCE_ADD_BAND_4 = -0.2\n"
        "END_GROUP = LEVEL2_SURFACE_REFLECTANCE_PARAMETERS\n"
        "GROUP = LEVEL1_PROCESSING_RECORD\n"
        "  REFLECTANCE_MULT_BAND_4 = 2.0000E-05\n"
        "  REFLECTANCE_ADD_BAND_4 = -0.100000\n"
        "END_GROUP = LEVEL1_PROCESSING_RECORD\n",
        encoding="utf-8",
    )

    values = parse_mtl_group(
        mtl, "LEVEL2_SURFACE_REFLECTANCE_PARAMETERS"
    )

    assert float(values["REFLECTANCE_MULT_BAND_4"]) == pytest.approx(2.75e-05)
    assert float(values["REFLECTANCE_ADD_BAND_4"]) == pytest.approx(-0.2)


def test_landsat_level2_cli_scales_lst_and_masks_bad_qa(tmp_path):
    shape = (30, 30)
    scene_dir = tmp_path / "scene"
    scene_dir.mkdir()
    st = np.full(shape, 44_000, dtype=np.uint16)
    st[10:20, 10:20] = 44_500
    st[0, 1] = 0
    qa = np.zeros(shape, dtype=np.uint16)
    qa[0, 0] = 1
    red = np.full(shape, 12_000, dtype=np.uint16)
    nir = np.full(shape, 20_000, dtype=np.uint16)
    swir = np.full(shape, 14_000, dtype=np.uint16)
    urban = np.zeros(shape, dtype=np.uint8)
    urban[10:20, 10:20] = 1

    mtl = scene_dir / "LC08_SAMPLE_MTL.txt"
    mtl.write_text(
        "GROUP = LEVEL2_SURFACE_REFLECTANCE_PARAMETERS\n"
        "  REFLECTANCE_MULT_BAND_4 = 2.75e-05\n"
        "  REFLECTANCE_ADD_BAND_4 = -0.2\n"
        "  REFLECTANCE_MULT_BAND_5 = 2.75e-05\n"
        "  REFLECTANCE_ADD_BAND_5 = -0.2\n"
        "  REFLECTANCE_MULT_BAND_6 = 2.75e-05\n"
        "  REFLECTANCE_ADD_BAND_6 = -0.2\n"
        "END_GROUP = LEVEL2_SURFACE_REFLECTANCE_PARAMETERS\n"
        "GROUP = LEVEL2_SURFACE_TEMPERATURE_PARAMETERS\n"
        "  TEMPERATURE_MULT_BAND_ST_B10 = 0.00341802\n"
        "  TEMPERATURE_ADD_BAND_ST_B10 = 149.0\n"
        "END_GROUP = LEVEL2_SURFACE_TEMPERATURE_PARAMETERS\n",
        encoding="utf-8",
    )
    profile = {
        "driver": "GTiff",
        "height": shape[0],
        "width": shape[1],
        "count": 1,
        "transform": from_origin(112.5, -7.0, 0.001, 0.001),
        "crs": "EPSG:4326",
    }
    inputs = {
        "LC08_SAMPLE_ST_B10.TIF": st,
        "LC08_SAMPLE_QA_PIXEL.TIF": qa,
        "LC08_SAMPLE_SR_B4.TIF": red,
        "LC08_SAMPLE_SR_B5.TIF": nir,
        "LC08_SAMPLE_SR_B6.TIF": swir,
    }
    for filename, array in inputs.items():
        with rasterio.open(
            scene_dir / filename, "w", dtype=array.dtype, **profile
        ) as dataset:
            dataset.write(array, 1)
    urban_path = tmp_path / "urban.tif"
    with rasterio.open(urban_path, "w", dtype=urban.dtype, **profile) as dataset:
        dataset.write(urban, 1)

    output = tmp_path / "result"
    main(
        [
            "landsat-l2",
            "--scene-dir",
            str(scene_dir),
            "--urban-mask",
            str(urban_path),
            "--buffer-px",
            "6",
            "--gap-px",
            "1",
            "--out",
            str(output),
        ]
    )

    summary = json.loads(
        (output / "ringkasan_landsat_l2.json").read_text(encoding="utf-8")
    )
    assert summary["piksel_valid"] == shape[0] * shape[1] - 2
    assert summary["SUHI"]["dT_SUHI_C"] > 0
    with rasterio.open(output / "lst_landsat_l2_C.tif") as dataset:
        values = dataset.read(1)
        assert values[15, 15] > values[5, 5]
        assert np.isnan(values[0, 0])
        assert dataset.transform == profile["transform"]
