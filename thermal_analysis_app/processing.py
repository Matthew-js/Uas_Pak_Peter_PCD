import json
import os
import numpy as np
from .hotspots import (
    cluster_count,
    detect_hotspots_contextual,
    detect_local_anomaly,
)
from .landsat_math import (auto_urban_mask, brightness_to_lst, compute_suhi, emissivity_from_ndvi, mtl_thermal_constants, ndbi_from_dn, ndvi_from_dn, parse_mtl, dn_to_radiance, radiance_to_brightness_temp)
from .landsat_math import landsat_clear_mask, parse_mtl_group
from .raster_io import (
    find_l2_scene_files,
    find_scene_files,
    read_aligned_raster,
    read_raster,
    save_raster,
    write_csv,
)
from .visualization import make_figure

def cmd_landsat(args):
    os.makedirs(args.out, exist_ok=True)
    bbox = tuple(float(v) for v in args.bbox.split(",")) if args.bbox else None
    if args.scene_dir:
        f = find_scene_files(args.scene_dir)
        print("Berkas ditemukan:", {k: (os.path.basename(v) if v else None)
                                   for k, v in f.items()})
        args.mtl = args.mtl or f["mtl"]
        args.b10 = args.b10 or f[f"b{args.band}"]
        args.b4, args.b5, args.b6 = (args.b4 or f["b4"], args.b5 or f["b5"],
                                     args.b6 or f["b6"])
    if not args.mtl or not args.b10:
        raise SystemExit("Berikan --scene-dir, atau --mtl dan --b10.")

    meta = parse_mtl(args.mtl)
    m_l, a_l, k1, k2 = mtl_thermal_constants(meta, args.band)
    qcal, profile = read_raster(args.b10, bbox)
    print(f"Ukuran raster: {qcal.shape}; konstanta Band {args.band}: "
          f"ML={m_l}, AL={a_l}, K1={k1}, K2={k2}")

    nodata = qcal == 0
    radiance = dn_to_radiance(qcal, m_l, a_l)             # Persamaan (3)
    tb_k = radiance_to_brightness_temp(radiance, k1, k2)  # Persamaan (4)
    tb_k[nodata] = np.nan
    tb_c = tb_k - 273.15

    ndvi = ndbi = None
    if args.b4 and args.b5:
        red = read_aligned_raster(
            args.b4, bbox, qcal.shape, profile, "Band 4"
        )
        nir = read_aligned_raster(
            args.b5, bbox, qcal.shape, profile, "Band 5"
        )
        ndvi = ndvi_from_dn(red, nir, meta)
        eps = emissivity_from_ndvi(ndvi)
        eps_note = "emisivitas dari NDVI"
        if args.b6:
            swir = read_aligned_raster(
                args.b6, bbox, qcal.shape, profile, "Band 6"
            )
            ndbi = ndbi_from_dn(nir, swir, meta)
    else:
        eps = np.full(tb_k.shape, args.emissivity)
        eps_note = f"emisivitas tetap {args.emissivity}"
    lst_c = brightness_to_lst(tb_k, eps) - 273.15
    print("LST:", eps_note, "(belum ada koreksi atmosfer)")

    save_raster(os.path.join(args.out, "suhu_kecerahan_C"), tb_c, profile)
    save_raster(os.path.join(args.out, "lst_C"), lst_c, profile)

    summary = {
        "catatan": "T_B bukan LST; LST hanya dikoreksi emisivitas, belum atmosfer.",
        "emisivitas": eps_note,
        "TB_C": {"min": float(np.nanmin(tb_c)), "mean": float(np.nanmean(tb_c)),
                 "max": float(np.nanmax(tb_c))},
        "LST_C": {"min": float(np.nanmin(lst_c)), "mean": float(np.nanmean(lst_c)),
                  "max": float(np.nanmax(lst_c))},
    }

    urban = ring = None
    if args.urban_mask:
        urban = read_aligned_raster(
            args.urban_mask, bbox, qcal.shape, profile, "Mask kota"
        ) > 0
    elif args.auto_urban:
        if ndvi is None or ndbi is None:
            raise SystemExit("--auto-urban butuh Band 4, 5, dan 6 "
                             "(gunakan --scene-dir atau --b4 --b5 --b6).")
        urban = auto_urban_mask(ndvi, ndbi) & ~nodata
        summary["mask_kota"] = "heuristik NDBI>0 & NDVI<0.2 (bukan batas resmi)"
        print(f"Mask kota otomatis: {int(urban.sum())} piksel")
    if urban is not None:
        # Air (NDVI < 0) dikeluarkan dari zona rujukan agar laut/sungai
        # tidak membuat SUHI tampak berlebihan.
        valid = ~nodata
        if ndvi is not None:
            valid &= ~(ndvi < 0)
        res, ring = compute_suhi(lst_c, urban, args.buffer_px, args.gap_px,
                                 valid=valid)
        summary["SUHI"] = res
        print("SUHI:", json.dumps(res, indent=2))

    hot, rows = detect_local_anomaly(tb_k, args.window, args.z, args.min_excess)
    summary["hotspot_anomali_lokal"] = {"piksel": int(hot.sum()),
                                        "kluster": cluster_count(hot)}
    write_csv(os.path.join(args.out, "hotspot_landsat.csv"), rows)
    make_figure(os.path.join(args.out, "peta_landsat.png"), tb_c, lst_c,
                urban, ring, hot, hotspot_label="Anomali termal lokal")
    with open(os.path.join(args.out, "ringkasan.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Selesai. Keluaran ada di:", args.out)

def cmd_landsat_l2(args):
    """Process a Landsat Collection 2 Level-2 surface-temperature scene."""
    os.makedirs(args.out, exist_ok=True)
    bbox = tuple(float(value) for value in args.bbox.split(",")) if args.bbox else None
    files = find_l2_scene_files(args.scene_dir)
    missing = [name for name, path in files.items() if path is None]
    if missing:
        raise SystemExit(
            "Berkas Level-2 tidak lengkap di folder adegan: "
            + ", ".join(missing)
        )

    reflectance_meta = parse_mtl_group(
        files["mtl"], "LEVEL2_SURFACE_REFLECTANCE_PARAMETERS"
    )
    temperature_meta = parse_mtl_group(
        files["mtl"], "LEVEL2_SURFACE_TEMPERATURE_PARAMETERS"
    )
    try:
        st_mult = float(temperature_meta["TEMPERATURE_MULT_BAND_ST_B10"])
        st_add = float(temperature_meta["TEMPERATURE_ADD_BAND_ST_B10"])
    except KeyError as error:
        raise SystemExit(
            f"Konstanta suhu Level-2 tidak ditemukan di MTL: {error}"
        ) from error

    st_dn, profile = read_raster(files["st_b10"], bbox)
    qa_pixel = read_aligned_raster(
        files["qa_pixel"], bbox, st_dn.shape, profile, "QA_PIXEL"
    )
    red = read_aligned_raster(files["b4"], bbox, st_dn.shape, profile, "Band 4")
    nir = read_aligned_raster(files["b5"], bbox, st_dn.shape, profile, "Band 5")
    swir = read_aligned_raster(files["b6"], bbox, st_dn.shape, profile, "Band 6")

    qa_clear = landsat_clear_mask(qa_pixel)
    valid = qa_clear & (st_dn != 0) & (red != 0) & (nir != 0) & (swir != 0)
    lst_k = st_dn.astype(float) * st_mult + st_add
    ndvi = ndvi_from_dn(red, nir, reflectance_meta)
    ndbi = ndbi_from_dn(nir, swir, reflectance_meta)
    valid &= np.isfinite(lst_k) & np.isfinite(ndvi) & np.isfinite(ndbi)
    if not valid.any():
        raise SystemExit(
            "Semua piksel tertutup QA, NoData, atau nilai indeks tidak valid."
        )

    lst_c = lst_k - 273.15
    lst_c[~valid] = np.nan
    lst_k[~valid] = np.nan
    save_raster(os.path.join(args.out, "lst_landsat_l2_C"), lst_c, profile)

    summary = {
        "metode": "Landsat Collection 2 Level-2 Surface Temperature",
        "catatan": (
            "Produk LST Level-2 resmi memakai koreksi atmosfer dan emisivitas "
            "USGS. Piksel fill, awan terdilasi, cirrus, awan, bayangan awan, "
            "dan salju dikeluarkan menggunakan QA_PIXEL bit 0-5."
        ),
        "st_scale": st_mult,
        "st_offset_K": st_add,
        "piksel_valid": int(valid.sum()),
        "piksel_dikeluarkan_qa_atau_nodata": int(valid.size - valid.sum()),
        "LST_C": {
            "min": float(np.nanmin(lst_c)),
            "mean": float(np.nanmean(lst_c)),
            "max": float(np.nanmax(lst_c)),
        },
    }
    scene_metadata_path = os.path.join(args.scene_dir, "scene.json")
    if os.path.exists(scene_metadata_path):
        with open(scene_metadata_path, "r", encoding="utf-8") as file:
            summary["adegan"] = json.load(file)

    urban = ring = None
    if args.urban_mask:
        urban = read_aligned_raster(
            args.urban_mask, bbox, st_dn.shape, profile, "Mask kota"
        ) > 0
        urban &= valid
    elif args.auto_urban:
        urban = auto_urban_mask(ndvi, ndbi) & valid
        summary["mask_kota"] = (
            "heuristik NDBI>0 dan NDVI<0.2; bukan batas administratif resmi"
        )
    if urban is not None:
        valid_reference = valid & (ndvi >= 0)
        result, ring = compute_suhi(
            lst_c, urban, args.buffer_px, args.gap_px, valid=valid_reference
        )
        summary["SUHI"] = result

    hot, rows = detect_local_anomaly(
        lst_k, args.window, args.z, args.min_excess
    )
    summary["anomali_termal_lokal"] = {
        "piksel": int(hot.sum()),
        "kluster": cluster_count(hot),
        "catatan": "Anomali suhu permukaan, bukan konfirmasi kebakaran.",
    }
    write_csv(os.path.join(args.out, "anomali_landsat_l2.csv"), rows)
    make_figure(
        os.path.join(args.out, "peta_landsat_l2.png"),
        lst_c,
        lst_c,
        urban,
        ring,
        hot,
        brightness_label="LST Landsat C2 Level-2 (°C)",
        surface_label="LST + batas kota/rujukan (°C)",
        hotspot_label="Anomali termal lokal",
    )
    with open(
        os.path.join(args.out, "ringkasan_landsat_l2.json"),
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
    print("Selesai. Keluaran ada di:", args.out)

def cmd_hotspot(args):
    os.makedirs(args.out, exist_ok=True)
    t11, _ = read_raster(args.t11)
    t11 = t11.astype(float) + (273.15 if args.celsius else 0)
    if args.t4:
        t4 = read_raster(args.t4)[0].astype(float) + (273.15 if args.celsius else 0)
        hot, rows = detect_hotspots_contextual(t4, t11)
    else:
        print("T4 tidak diberikan -> memakai anomali lokal kanal tunggal "
              "(kurang spesifik dibanding uji dua kanal).")
        hot, rows = detect_local_anomaly(t11)
    write_csv(os.path.join(args.out, "hotspot.csv"), rows)
    make_figure(
        os.path.join(args.out, "peta_hotspot.png"),
        t11 - 273.15,
        t11 - 273.15,
        hot=hot,
        brightness_label="Suhu kanal T11 (°C)",
        surface_label="Suhu kanal T11 (°C; bukan LST)",
        hotspot_label=(
            "Hotspot kontekstual" if args.t4 else "Anomali termal lokal"
        ),
    )
    print(f"Hotspot: {int(hot.sum())} piksel, {cluster_count(hot)} kluster.")
