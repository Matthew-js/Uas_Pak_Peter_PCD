#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
thermal_analysis.py
===================
Program pendamping artikel:
"Analisis Citra Termal Berbasis Prinsip Radiasi Benda Hitam untuk Deteksi
Urban Heat Island dan Titik Panas Kebakaran Lahan Menggunakan Data Satelit"

Memetakan alur pada Bagian 2-3 jurnal ke kode:

  Persamaan (1)  Hukum Planck              -> planck_radiance()
  Persamaan (2)  Hukum Pergeseran Wien     -> wien_peak_wavelength()
  Persamaan (3)  DN -> radiansi TOA        -> dn_to_radiance()
  Persamaan (4)  radiansi -> suhu kecerahan-> radiance_to_brightness_temp()
  Koreksi emisivitas (NDVI) -> LST         -> emissivity_from_ndvi(), brightness_to_lst()
  dT_SUHI = LST_kota - LST_non-kota        -> compute_suhi()
  Deteksi hotspot kontekstual              -> detect_hotspots_contextual(),
                                              detect_local_anomaly()

CATATAN PENTING (sejalan dengan jurnal):
  * Suhu kecerahan (T_B) BUKAN LST. LST di sini hanya dikoreksi emisivitas;
    koreksi atmosfer belum dilakukan. Gunakan produk LST resmi (mis. Landsat
    Collection 2 Surface Temperature atau MODIS MYD11A2) untuk analisis serius.
  * Deteksi hotspot di sini adalah versi SEDERHANA dari algoritma kontekstual
    MODIS Collection 6 (Giglio dkk., 2016), bukan implementasi penuh.
    Hotspot = indikator potensi kebakaran, bukan konfirmasi kebakaran.

Dependensi: numpy, scipy, matplotlib. Opsional: rasterio (GeoTIFF dengan
georeferensi) atau tifffile (baca GeoTIFF tanpa georeferensi).

Contoh pemakaian:
  python thermal_analysis.py physics --out hasil
  python thermal_analysis.py demo    --out hasil
  python thermal_analysis.py landsat --mtl LC09_..._MTL.txt --b10 LC09_..._B10.TIF \\
         --b4 ..._B4.TIF --b5 ..._B5.TIF --urban-mask kota.tif --out hasil
  python thermal_analysis.py hotspot --t11 t11_kelvin.tif --t4 t4_kelvin.tif --out hasil

Citra satelit ASLI (folder hasil unduhan USGS, dipotong ke area kajian):
  python thermal_analysis.py landsat --scene-dir C:/data/LC09_118066_... \
         --bbox 112.55,-7.40,112.90,-7.15 --auto-urban --out hasil_surabaya

LIVE / near-real-time:
  python thermal_analysis.py firms  --map-key KUNCI_ANDA --bbox 111,-8.8,114.5,-6.8
  python thermal_analysis.py camera --source sim            (simulasi)
  python thermal_analysis.py camera --source 0 --raw-scale 0.01   (kamera termal UVC)
"""

import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np
from scipy import ndimage as ndi

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# Konstanta fisika (Persamaan 1 dan 2)
# --------------------------------------------------------------------------
H = 6.626e-34      # konstanta Planck (J.s)
C = 2.998e8        # kecepatan cahaya (m/s)
K_B = 1.381e-23    # konstanta Boltzmann (J/K)
WIEN_B = 2.898e-3  # konstanta pergeseran Wien (m.K)
RHO = 1.438e-2     # h*c/k_B (m.K), dipakai pada koreksi emisivitas


# --------------------------------------------------------------------------
# 1. Fisika radiasi benda hitam
# --------------------------------------------------------------------------
def planck_radiance(wavelength_um, temp_k):
    """Persamaan (1). Radiansi spektral benda hitam, W m^-2 sr^-1 um^-1."""
    lam = np.asarray(wavelength_um, dtype=float) * 1e-6
    b = (2 * H * C**2 / lam**5) / np.expm1(H * C / (lam * K_B * temp_k))
    return b * 1e-6  # per meter -> per mikrometer


def wien_peak_wavelength(temp_k):
    """Persamaan (2). Panjang gelombang puncak emisi (um)."""
    return WIEN_B / temp_k * 1e6


def cmd_physics(args):
    os.makedirs(args.out, exist_ok=True)
    lam = np.linspace(1.5, 20, 800)
    fig, ax = plt.subplots(figsize=(8, 5))
    for t, label, col in [(300, "Permukaan bumi ~300 K", "tab:green"),
                          (800, "Api ~800 K", "tab:red")]:
        ax.plot(lam, planck_radiance(lam, t), color=col, label=label)
        lp = wien_peak_wavelength(t)
        ax.plot(lp, planck_radiance(lp, t), "o", color=col)
        ax.annotate(f"λmaks = {lp:.1f} µm", (lp, planck_radiance(lp, t)),
                    textcoords="offset points", xytext=(8, 6), fontsize=9)
        print(f"T = {t} K -> lambda_maks = {lp:.2f} um")
    for band in (4, 11):
        ax.axvline(band, ls="--", color="gray", lw=0.8)
        ax.text(band + 0.15, 2e-1, f"{band} µm", rotation=90, fontsize=8,
                color="gray")
    ax.set_yscale("log")
    ax.set_ylim(1e-1, 2e3)
    ax.set_xlabel("Panjang gelombang (µm)")
    ax.set_ylabel("Radiansi spektral (W m$^{-2}$ sr$^{-1}$ µm$^{-1}$)")
    ax.set_title("Hukum Planck dan Pergeseran Wien")
    ax.legend()
    ax.grid(alpha=0.3)
    path = os.path.join(args.out, "fisika_planck_wien.png")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Disimpan:", path)


# --------------------------------------------------------------------------
# 2. Konversi nilai piksel Landsat -> suhu kecerahan -> LST
# --------------------------------------------------------------------------
def parse_mtl(path):
    """Baca berkas metadata Landsat (MTL.txt) menjadi dict key -> value."""
    meta = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.match(r"\s*([A-Z0-9_]+)\s*=\s*(.+?)\s*$", line)
            if m:
                meta[m.group(1)] = m.group(2).strip('"')
    return meta


def mtl_thermal_constants(meta, band=10):
    """Ambil M_L, A_L, K1, K2 untuk kanal termal dari metadata."""
    try:
        return (float(meta[f"RADIANCE_MULT_BAND_{band}"]),
                float(meta[f"RADIANCE_ADD_BAND_{band}"]),
                float(meta[f"K1_CONSTANT_BAND_{band}"]),
                float(meta[f"K2_CONSTANT_BAND_{band}"]))
    except KeyError as e:
        raise SystemExit(f"Kunci metadata tidak ditemukan di MTL: {e}")


def dn_to_radiance(qcal, m_l, a_l):
    """Persamaan (3): L_lambda = M_L * Q_cal + A_L."""
    return m_l * qcal.astype(float) + a_l


def radiance_to_brightness_temp(radiance, k1, k2):
    """Persamaan (4): T_B = K2 / ln(K1 / L + 1). Hasil dalam Kelvin."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return k2 / np.log(k1 / radiance + 1.0)


def toa_reflectance(dn, meta, band):
    """Reflektansi TOA tanpa koreksi sudut matahari (cukup untuk indeks rasio)."""
    m = float(meta[f"REFLECTANCE_MULT_BAND_{band}"])
    a = float(meta[f"REFLECTANCE_ADD_BAND_{band}"])
    return m * dn.astype(float) + a


def ndvi_from_dn(red_dn, nir_dn, meta):
    """NDVI dari reflektansi TOA."""
    red, nir = toa_reflectance(red_dn, meta, 4), toa_reflectance(nir_dn, meta, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (nir - red) / (nir + red)


def ndbi_from_dn(nir_dn, swir_dn, meta):
    """NDBI = (SWIR1 - NIR) / (SWIR1 + NIR); lahan terbangun cenderung > 0."""
    nir, swir = toa_reflectance(nir_dn, meta, 5), toa_reflectance(swir_dn, meta, 6)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (swir - nir) / (swir + nir)


def auto_urban_mask(ndvi, ndbi, min_px=200):
    """Mask kota HEURISTIK: NDBI > 0 dan NDVI < 0.2, dibersihkan morfologi.
    Hanya pendekatan kasar; untuk publikasi gunakan batas kota resmi/peta
    tutupan lahan dan berikan lewat --urban-mask."""
    m = (ndbi > 0) & (ndvi < 0.2)
    m = ndi.binary_opening(m, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, range(1, n + 1))
    return np.isin(lab, 1 + np.nonzero(sizes >= min_px)[0])


def emissivity_from_ndvi(ndvi, ndvi_soil=0.2, ndvi_veg=0.5,
                         eps_soil=0.97, eps_veg=0.99):
    """Estimasi emisivitas dengan metode ambang NDVI (fraksi vegetasi Pv)."""
    pv = np.clip((ndvi - ndvi_soil) / (ndvi_veg - ndvi_soil), 0, 1) ** 2
    eps = np.where(ndvi < ndvi_soil, eps_soil,
                   np.where(ndvi > ndvi_veg, eps_veg,
                            eps_soil + (eps_veg - eps_soil) * pv))
    return eps


def brightness_to_lst(tb_k, emissivity, wavelength_um=10.895):
    """Koreksi emisivitas satu-kanal: LST = T_B / (1 + (lam*T_B/rho) ln(eps)).
    Koreksi atmosfer BELUM diterapkan."""
    lam = wavelength_um * 1e-6
    return tb_k / (1.0 + (lam * tb_k / RHO) * np.log(emissivity))


# --------------------------------------------------------------------------
# 3. SUHI
# --------------------------------------------------------------------------
def reference_ring(urban_mask, buffer_px, gap_px=0, valid=None):
    """Zona rujukan non-perkotaan berupa cincin penyangga di sekitar kota."""
    outer = ndi.binary_dilation(urban_mask, iterations=buffer_px)
    inner = ndi.binary_dilation(urban_mask, iterations=max(gap_px, 1))
    ring = outer & ~inner
    if valid is not None:
        ring &= valid
    return ring


def compute_suhi(lst_c, urban_mask, buffer_px=50, gap_px=3, valid=None):
    """dT_SUHI = LST_perkotaan - LST_non-perkotaan (rata-rata)."""
    ring = reference_ring(urban_mask, buffer_px, gap_px, valid)
    u = urban_mask & np.isfinite(lst_c)
    r = ring & np.isfinite(lst_c)
    if u.sum() == 0 or r.sum() == 0:
        raise SystemExit("Mask perkotaan atau zona rujukan kosong.")
    res = {
        "lst_perkotaan_mean_C": float(np.mean(lst_c[u])),
        "lst_rujukan_mean_C": float(np.mean(lst_c[r])),
        "dT_SUHI_C": float(np.mean(lst_c[u]) - np.mean(lst_c[r])),
        "piksel_perkotaan": int(u.sum()),
        "piksel_rujukan": int(r.sum()),
    }
    return res, ring


# --------------------------------------------------------------------------
# 4. Deteksi titik panas (hotspot)
# --------------------------------------------------------------------------
def detect_hotspots_contextual(t4, t11, t4_pot=310.0, dt_pot=10.0,
                               t4_abs=360.0):
    """Versi sederhana algoritma kontekstual terinspirasi MODIS C6 (siang).

    Langkah: (1) uji potensi api (ambang absolut longgar), (2) hitung latar
    belakang dari jendela yang membesar (5x5 ... 21x21) tanpa piksel potensi
    api dan tanpa 3x3 di sekitar piksel, (3) uji kontekstual terhadap rata-rata
    dan simpangan baku latar. Tidak memakai satu ambang suhu universal.
    Kembalikan: mask hotspot, daftar rincian.
    """
    t4 = np.asarray(t4, float)
    t11 = np.asarray(t11, float)
    dt = t4 - t11
    valid = np.isfinite(t4) & np.isfinite(t11) & (t4 > 0) & (t11 > 0)
    potential = valid & (t4 > t4_pot) & (dt > dt_pot)
    hot = np.zeros(t4.shape, bool)
    rows = []
    nr, nc = t4.shape
    for r, c in zip(*np.nonzero(potential)):
        if t4[r, c] > t4_abs:
            hot[r, c] = True
            rows.append(dict(row=int(r), col=int(c), T4_K=float(t4[r, c]),
                             T11_K=float(t11[r, c]), dT_K=float(dt[r, c]),
                             metode="ambang absolut T4>%.0fK" % t4_abs,
                             window=0))
            continue
        for w in (5, 7, 9, 11, 13, 15, 17, 19, 21):
            h = w // 2
            r0, r1 = max(r - h, 0), min(r + h + 1, nr)
            c0, c1 = max(c - h, 0), min(c + h + 1, nc)
            bg = valid[r0:r1, c0:c1] & ~potential[r0:r1, c0:c1]
            # kecualikan 3x3 di sekitar piksel pusat
            rr, cc = np.ogrid[r0:r1, c0:c1]
            bg &= ~((np.abs(rr - r) <= 1) & (np.abs(cc - c) <= 1))
            n_bg = int(bg.sum())
            if n_bg >= 8 and n_bg >= 0.25 * (w * w - 9):
                break
        else:
            continue  # latar belakang tidak memadai -> tidak diputuskan
        b4 = t4[r0:r1, c0:c1][bg]
        b11 = t11[r0:r1, c0:c1][bg]
        bdt = dt[r0:r1, c0:c1][bg]
        ok = (dt[r, c] > bdt.mean() + max(3.5 * bdt.std(), 6.0)
              and t4[r, c] > b4.mean() + 3.0 * b4.std()
              and t11[r, c] > b11.mean() + b11.std() - 4.0)
        if ok:
            hot[r, c] = True
            rows.append(dict(row=int(r), col=int(c), T4_K=float(t4[r, c]),
                             T11_K=float(t11[r, c]), dT_K=float(dt[r, c]),
                             metode="kontekstual", window=w))
    return hot, rows


def detect_local_anomaly(t_k, window=21, z_thr=3.0, min_excess_k=5.0):
    """Anomali termal kanal tunggal (mis. Landsat Band 10) terhadap piksel di
    sekitarnya (pusat dikeluarkan dari statistik latar)."""
    x = np.asarray(t_k, float)
    valid = np.isfinite(x)
    x0 = np.where(valid, x, 0.0)
    n_win = window * window
    s = ndi.uniform_filter(x0, window, mode="nearest") * n_win - x0
    sq = ndi.uniform_filter(x0**2, window, mode="nearest") * n_win - x0**2
    n = ndi.uniform_filter(valid.astype(float), window, mode="nearest") * n_win \
        - valid
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s / n
        std = np.sqrt(np.maximum(sq / n - mean**2, 0))
        z = (x - mean) / np.maximum(std, 0.5)
    hot = valid & (n > 0.5 * n_win) & (z > z_thr) & ((x - mean) > min_excess_k)
    rows = [dict(row=int(r), col=int(c), T_K=float(x[r, c]),
                 excess_K=float(x[r, c] - mean[r, c]), z=float(z[r, c]),
                 metode="anomali lokal kanal tunggal", window=window)
            for r, c in zip(*np.nonzero(hot))]
    return hot, rows


# --------------------------------------------------------------------------
# Utilitas I/O
# --------------------------------------------------------------------------
def read_raster(path, bbox=None):
    """Baca raster. bbox=(barat,selatan,timur,utara) dalam derajat (WGS84)
    memotong citra (butuh rasterio). Kembalikan (array, profile atau None)."""
    if path.lower().endswith(".npy"):
        return np.load(path), None
    try:
        import rasterio
        from rasterio.windows import Window, from_bounds
        from rasterio.warp import transform_bounds
    except ImportError:
        rasterio = None
    if rasterio is not None:
        with rasterio.open(path) as src:
            if bbox is None:
                return src.read(1), src.profile
            w, s_, e, n = transform_bounds("EPSG:4326", src.crs, *bbox)
            win = from_bounds(w, s_, e, n, src.transform)
            win = win.round_offsets().round_lengths()
            win = win.intersection(Window(0, 0, src.width, src.height))
            arr = src.read(1, window=win)
            prof = src.profile.copy()
            prof.update(height=arr.shape[0], width=arr.shape[1],
                        transform=src.window_transform(win))
            return arr, prof
    if bbox is not None:
        raise SystemExit("--bbox membutuhkan rasterio (pip install rasterio).")
    try:
        import tifffile
        return tifffile.imread(path), None
    except ImportError:
        raise SystemExit("Instal rasterio atau tifffile untuk membaca GeoTIFF "
                         "(pip install rasterio), atau berikan berkas .npy.")


def find_scene_files(folder):
    """Cari berkas MTL dan band Landsat Level-1 di folder hasil unduhan USGS."""
    files = os.listdir(folder)

    def pick(pattern):
        hit = sorted(f for f in files if re.search(pattern, f, re.I))
        return os.path.join(folder, hit[0]) if hit else None
    return dict(mtl=pick(r"_MTL\.txt$"),
                b4=pick(r"(?<![A-Za-z])_B4\.TIF$"),
                b5=pick(r"(?<![A-Za-z])_B5\.TIF$"),
                b6=pick(r"(?<![A-Za-z])_B6\.TIF$"),
                b10=pick(r"(?<![A-Za-z])_B10\.TIF$"),
                b11=pick(r"(?<![A-Za-z])_B11\.TIF$"))


def save_raster(path, arr, profile):
    np.save(path + ".npy", arr)
    if profile is not None:
        try:
            import rasterio
            p = profile.copy()
            p.update(dtype="float32", count=1, nodata=np.nan, compress="deflate")
            with rasterio.open(path + ".tif", "w", **p) as dst:
                dst.write(arr.astype("float32"), 1)
        except ImportError:
            pass


def write_csv(path, rows):
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write("tidak ada hotspot terdeteksi\n")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def cluster_count(mask):
    _, n = ndi.label(mask, structure=np.ones((3, 3)))
    return int(n)


# --------------------------------------------------------------------------
# Visualisasi
# --------------------------------------------------------------------------
def make_figure(path, tb_c, lst_c, urban=None, ring=None, hot=None,
                title_suffix=""):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    im0 = axes[0].imshow(tb_c, cmap="inferno")
    axes[0].set_title("Suhu kecerahan T_B (°C)" + title_suffix)
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    lo, hi = np.nanpercentile(lst_c, [1, 99])
    im1 = axes[1].imshow(lst_c, cmap="inferno", vmin=lo, vmax=hi)
    axes[1].set_title("LST (koreksi emisivitas) (°C)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    if urban is not None:
        axes[1].contour(urban, levels=[0.5], colors="cyan", linewidths=1)
    if ring is not None:
        axes[1].contour(ring, levels=[0.5], colors="lime", linewidths=0.8)

    axes[2].imshow(lst_c, cmap="gray", vmin=lo, vmax=hi)
    if hot is not None and hot.any():
        rr, cc = np.nonzero(hot)
        axes[2].scatter(cc, rr, s=40, facecolors="none", edgecolors="red",
                        linewidths=1.2, label=f"hotspot ({len(rr)} piksel)")
        axes[2].legend(loc="upper right")
    axes[2].set_title("Titik panas terdeteksi")
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------
# Sub-perintah: landsat
# --------------------------------------------------------------------------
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
        red = read_raster(args.b4, bbox)[0]
        nir = read_raster(args.b5, bbox)[0]
        ndvi = ndvi_from_dn(red, nir, meta)
        eps = emissivity_from_ndvi(ndvi)
        eps_note = "emisivitas dari NDVI"
        if args.b6:
            swir = read_raster(args.b6, bbox)[0]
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
        urban = read_raster(args.urban_mask, bbox)[0] > 0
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
                urban, ring, hot)
    with open(os.path.join(args.out, "ringkasan.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("Selesai. Keluaran ada di:", args.out)


# --------------------------------------------------------------------------
# Sub-perintah: hotspot (T4/T11 dalam Kelvin, mis. dari produk MODIS)
# --------------------------------------------------------------------------
def cmd_hotspot(args):
    os.makedirs(args.out, exist_ok=True)
    t11, profile = read_raster(args.t11)
    t11 = t11.astype(float) + (273.15 if args.celsius else 0)
    if args.t4:
        t4 = read_raster(args.t4)[0].astype(float) + (273.15 if args.celsius else 0)
        hot, rows = detect_hotspots_contextual(t4, t11)
    else:
        print("T4 tidak diberikan -> memakai anomali lokal kanal tunggal "
              "(kurang spesifik dibanding uji dua kanal).")
        hot, rows = detect_local_anomaly(t11)
    write_csv(os.path.join(args.out, "hotspot.csv"), rows)
    make_figure(os.path.join(args.out, "peta_hotspot.png"), t11 - 273.15,
                t11 - 273.15, hot=hot)
    print(f"Hotspot: {int(hot.sum())} piksel, {cluster_count(hot)} kluster.")


# --------------------------------------------------------------------------
# Sub-perintah: demo (data sintetis + validasi alur lengkap)
# --------------------------------------------------------------------------
def synth_scene(n=200, seed=42):
    """Adegan sintetis: kota hangat, sungai dingin, vegetasi, dan titik api."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    base = 303.0 + ndi.gaussian_filter(rng.normal(0, 1, (n, n)), 6) * 4
    dist = np.hypot(yy - 0.5 * n, xx - 0.5 * n)
    urban = dist < 0.18 * n
    urban_heat = 6.0 * np.exp(-(dist / (0.24 * n)) ** 4)
    t = base + urban_heat
    river = np.abs(yy - (0.15 * n + 0.1 * np.sin(xx / 12))) < 2.5
    t[river] -= 4.0
    t += rng.normal(0, 0.3, (n, n))
    ndvi = np.clip(0.65 - 0.5 * np.exp(-(dist / (0.22 * n)) ** 2)
                   + rng.normal(0, 0.05, (n, n)), -0.1, 0.9)
    ndvi[river] = -0.05
    ndvi[urban] = np.clip(ndvi[urban] * 0.4, 0.05, 0.25)

    # Titik api (di luar kota): piksel kecil dengan T4 tinggi (sub-piksel)
    fires = [(40, 150), (41, 150), (150, 40), (160, 170), (170, 120), (171, 121)]
    t11 = t.copy()
    t4 = t + 8.0 + rng.normal(0, 0.8, (n, n))   # T4 siang sedikit > T11
    for r, c in fires:
        t11[r, c] += 14.0
        t4[r, c] += 45.0 + rng.uniform(0, 15)
    return dict(t_true=t, t11=t11, t4=t4, urban=urban, ndvi=ndvi, fires=fires)


def cmd_demo(args):
    os.makedirs(args.out, exist_ok=True)
    sc = synth_scene()
    t_true = sc["t11"]

    # Konstanta tipikal Landsat 8 Band 10 (sekadar demonstrasi)
    m_l, a_l, k1, k2 = 3.3420e-4, 0.10000, 774.8853, 1321.0789

    # Simulasikan data mentah (DN) dari suhu "benar" lewat kebalikan Persamaan 3-4
    rad_true = k1 / np.expm1(k2 / t_true)
    qcal = np.round((rad_true - a_l) / m_l).astype(np.uint16)
    print(f"DN simulasi: min={qcal.min()}, maks={qcal.max()}")

    # --- Jalankan pipeline persis seperti pada data nyata ---
    radiance = dn_to_radiance(qcal, m_l, a_l)               # Pers. (3)
    tb_k = radiance_to_brightness_temp(radiance, k1, k2)    # Pers. (4)
    err = np.abs(tb_k - t_true)
    print(f"Validasi konversi DN->T_B: galat maks = {err.max():.4f} K "
          f"(hanya galat kuantisasi DN)")

    eps = emissivity_from_ndvi(sc["ndvi"])
    lst_c = brightness_to_lst(tb_k, eps) - 273.15
    tb_c = tb_k - 273.15

    # --- SUHI ---
    res, ring = compute_suhi(lst_c, sc["urban"], buffer_px=50, gap_px=3)
    print("\nSUHI (demo):")
    for k, v in res.items():
        print(f"  {k}: {v:.2f}" if isinstance(v, float) else f"  {k}: {v}")

    # --- Hotspot ---
    hot, rows = detect_hotspots_contextual(sc["t4"], sc["t11"])
    truth = np.zeros_like(hot)
    for r, c in sc["fires"]:
        truth[r, c] = True
    tp = int((hot & truth).sum())
    fp = int((hot & ~truth).sum())
    fn = int((~hot & truth).sum())
    print(f"\nHotspot kontekstual: terdeteksi={int(hot.sum())} piksel "
          f"(benar={tp}, salah={fp}, terlewat={fn}) dari {int(truth.sum())} "
          "titik api sintetis")
    hot1, _ = detect_local_anomaly(tb_k)
    print(f"Anomali lokal kanal tunggal (tanpa T4): {int(hot1.sum())} piksel")

    write_csv(os.path.join(args.out, "hotspot_demo.csv"), rows)
    make_figure(os.path.join(args.out, "peta_demo.png"), tb_c, lst_c,
                sc["urban"], ring, hot, title_suffix=" [DEMO]")
    summary = {"SUHI": res,
               "galat_maks_konversi_K": float(err.max()),
               "hotspot": {"terdeteksi": int(hot.sum()), "benar": tp,
                           "salah": fp, "terlewat": fn}}
    with open(os.path.join(args.out, "ringkasan_demo.json"), "w",
              encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\nKeluaran demo ada di:", args.out)


# --------------------------------------------------------------------------
# LIVE 1: hotspot near-real-time dari NASA FIRMS
# --------------------------------------------------------------------------
FIRMS_URL = ("https://firms.modaps.eosdis.nasa.gov/api/area/csv/"
             "{key}/{src}/{w},{s},{e},{n}/{days}")


def fetch_firms(map_key, source, bbox, days=1, timeout=60):
    """Unduh deteksi api aktif (CSV) dari FIRMS area API. days: 1-5."""
    import io
    import urllib.request
    url = FIRMS_URL.format(key=map_key, src=source, w=bbox[0], s=bbox[1],
                           e=bbox[2], n=bbox[3], days=days)
    with urllib.request.urlopen(url, timeout=timeout) as r:
        text = r.read().decode("utf-8", errors="replace")
    if not text.lstrip().lower().startswith("latitude"):
        raise RuntimeError("Respons FIRMS bukan CSV: " + text[:200])
    return list(csv.DictReader(io.StringIO(text)))


def simulate_firms(bbox, step):
    """Titik sintetis untuk menguji tampilan tanpa internet/kunci API."""
    rng = np.random.default_rng(100 + step)
    n = 15 + step % 5
    lon = rng.uniform(bbox[0], bbox[2], n)
    lat = rng.uniform(bbox[1], bbox[3], n)
    return [dict(latitude=f"{a:.4f}", longitude=f"{o:.4f}",
                 bright_ti4=f"{rng.uniform(300, 360):.1f}",
                 frp=f"{rng.uniform(0.5, 30):.1f}", confidence="n",
                 acq_date=time.strftime("%Y-%m-%d"), acq_time="0000",
                 daynight="D") for a, o in zip(lat, lon)]


def setup_live_backend(no_window):
    if no_window:
        return False
    try:
        plt.switch_backend("TkAgg")
        return True
    except Exception as e:  # tkinter tidak tersedia
        print("Jendela interaktif tidak tersedia (" + str(e) + "); "
              "gambar disimpan sebagai PNG tiap pembaruan.")
        plt.switch_backend("Agg")
        return False


def live_sleep(fig, seconds, interactive):
    """Tunggu sambil menjaga jendela tetap responsif. False bila ditutup."""
    end = time.time() + seconds
    while time.time() < end:
        if interactive:
            if not plt.fignum_exists(fig.number):
                return False
            plt.pause(0.5)
        else:
            time.sleep(min(0.5, max(end - time.time(), 0)))
    return True


def cmd_firms(args):
    os.makedirs(args.out, exist_ok=True)
    bbox = tuple(float(v) for v in args.bbox.split(","))
    if not args.simulate and not args.map_key:
        raise SystemExit("Butuh --map-key (gratis, daftar di "
                         "firms.modaps.eosdis.nasa.gov/api/map_key/) "
                         "atau pakai --simulate untuk uji tampilan.")
    interactive = setup_live_backend(args.no_window)
    fig, ax = plt.subplots(figsize=(8, 7))
    step = 0
    while True:
        try:
            rows = (simulate_firms(bbox, step) if args.simulate else
                    fetch_firms(args.map_key, args.source, bbox,
                                min(max(args.days, 1), 5)))
        except Exception as e:
            print("Gagal mengambil data FIRMS:", e)
            rows = None
        if rows is not None:
            lon = np.array([float(r["longitude"]) for r in rows])
            lat = np.array([float(r["latitude"]) for r in rows])
            frp = np.array([float(r.get("frp") or 0) for r in rows])
            ax.clear()
            sc = ax.scatter(lon, lat, c=frp, s=30 + 3 * frp, cmap="YlOrRd",
                            edgecolors="k", linewidths=0.4)
            ax.set_xlim(bbox[0], bbox[2])
            ax.set_ylim(bbox[1], bbox[3])
            ax.set_xlabel("Bujur")
            ax.set_ylabel("Lintang")
            ax.grid(alpha=0.3)
            tag = "SIMULASI" if args.simulate else args.source
            ax.set_title(f"Hotspot {tag} - {len(rows)} deteksi "
                         f"({args.days} hari) - {time.strftime('%H:%M:%S')}")
            if len(rows):
                if not hasattr(fig, "_cb"):
                    fig._cb = fig.colorbar(sc, ax=ax, label="FRP (MW)")
            write_csv(os.path.join(args.out, "firms_terbaru.csv"), rows)
            fig.savefig(os.path.join(args.out, "firms_terbaru.png"), dpi=130)
            print(f"[{time.strftime('%H:%M:%S')}] {len(rows)} deteksi "
                  "(hotspot = indikasi, bukan konfirmasi kebakaran)")
        step += 1
        if args.once or (args.max_updates and step >= args.max_updates):
            break
        if not live_sleep(fig, args.interval * 60, interactive):
            break
    plt.close(fig)


# --------------------------------------------------------------------------
# LIVE 2: kamera termal
# --------------------------------------------------------------------------
def emissivity_correct_broadband(t_app_k, emissivity, t_refl_k):
    """Koreksi emisivitas pita lebar (pendekatan hukum Stefan-Boltzmann,
    seperti perangkat lunak kamera termal): T^4 = (Tapp^4 - (1-e)Trefl^4)/e.
    Hanya pendekatan; tidak mengoreksi atmosfer/jarak."""
    t4 = (t_app_k**4 - (1 - emissivity) * t_refl_k**4) / emissivity
    return np.power(np.maximum(t4, 0), 0.25)


class SimCamera:
    """Kamera termal sintetis 80x60: latar ~27 C, benda hangat bergerak,
    dan sumber panas kecil (mirip api) yang berkedip."""
    def __init__(self, w=80, h=60):
        self.w, self.h, self.t, self.rng = w, h, 0, np.random.default_rng(0)

    def read(self):
        yy, xx = np.mgrid[0:self.h, 0:self.w]
        cx = self.w / 2 + 22 * np.sin(self.t / 15)
        cy = self.h / 2 + 12 * np.cos(self.t / 11)
        k = 273.15 + 27 + 9 * np.exp(-((xx - cx)**2 + (yy - cy)**2) / 60)
        if (self.t // 10) % 2 == 0:
            k[10:12, 65:67] += 55
        k += self.rng.normal(0, 0.25, k.shape)
        self.t += 1
        return True, k

    def release(self):
        pass


class CvCamera:
    """Kamera termal UVC lewat OpenCV. Dua kemungkinan format:
    - 16-bit radiometrik (mis. Lepton/PureThermal Y16): suhu_K = nilai * raw_scale
      (0.01 untuk centi-Kelvin).
    - 8-bit/BGR: HANYA relatif, dipetakan linear ke [t_min, t_max] (bukan
      pengukuran suhu sebenarnya)."""
    def __init__(self, index, raw_scale, t_min, t_max, y16):
        try:
            import cv2
        except ImportError:
            raise SystemExit("Instal OpenCV: pip install opencv-python")
        self.cv2, self.scale = cv2, raw_scale
        self.t_min, self.t_max = t_min, t_max
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise SystemExit(f"Kamera {index} tidak bisa dibuka.")
        if y16:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"Y16 "))
        self.cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        self.warned = False

    def read(self):
        ok, f = self.cap.read()
        if not ok:
            return False, None
        if f.ndim == 3:
            f = self.cv2.cvtColor(f, self.cv2.COLOR_BGR2GRAY)
        if f.dtype == np.uint16:
            return True, f.astype(float) * self.scale
        if not self.warned:
            print("PERINGATAN: frame 8-bit -> suhu hanya RELATIF "
                  f"({self.t_min}-{self.t_max} C), bukan radiometrik.")
            self.warned = True
        return True, 273.15 + self.t_min + f.astype(float) / 255 * (
            self.t_max - self.t_min)

    def release(self):
        self.cap.release()


def cmd_camera(args):
    os.makedirs(args.out, exist_ok=True)
    if args.source == "sim":
        cam = SimCamera()
    else:
        cam = CvCamera(int(args.source), args.raw_scale, args.t_min,
                       args.t_max, args.y16)
    interactive = setup_live_backend(args.no_window)
    fig, (ax, axh) = plt.subplots(1, 2, figsize=(11, 5),
                                  gridspec_kw={"width_ratios": [3, 1]})
    img = None
    n = 0
    try:
        while True:
            ok, k = cam.read()
            if not ok:
                print("Gagal membaca frame.")
                break
            if args.emissivity < 1.0:
                k = emissivity_correct_broadband(k, args.emissivity,
                                                 args.t_refl + 273.15)
            c = k - 273.15
            hot, _ = detect_local_anomaly(k, window=9, z_thr=args.z,
                                          min_excess_k=args.min_excess)
            r, cc = np.unravel_index(np.nanargmax(c), c.shape)
            if img is None:
                img = ax.imshow(c, cmap="inferno")
                fig.colorbar(img, ax=ax, fraction=0.046, label="°C")
                mark, = ax.plot([], [], "c+", ms=14, mew=2)
                anom, = ax.plot([], [], "o", mfc="none", mec="lime", ms=12)
                txt = ax.text(0.01, 0.99, "", transform=ax.transAxes,
                              va="top", color="white", fontsize=9,
                              bbox=dict(fc="black", alpha=0.5))
                ax.set_xticks([])
                ax.set_yticks([])
            img.set_data(c)
            img.set_clim(np.nanmin(c), max(np.nanmax(c), np.nanmin(c) + 1))
            mark.set_data([cc], [r])
            ar, ac = np.nonzero(hot)
            anom.set_data(ac, ar)
            tag = "SIMULASI" if args.source == "sim" else f"kamera {args.source}"
            ax.set_title(f"Kamera termal ({tag}), emisivitas={args.emissivity}")
            txt.set_text(f"min {np.nanmin(c):.1f}  rata2 {np.nanmean(c):.1f}  "
                         f"maks {np.nanmax(c):.1f} °C\nanomali: {int(hot.sum())} px")
            axh.clear()
            axh.hist(c.ravel(), bins=40, color="tab:orange")
            axh.set_xlabel("°C")
            axh.set_title("Histogram")
            fig.tight_layout()
            n += 1
            if interactive:
                if not plt.fignum_exists(fig.number):
                    break
                plt.pause(1.0 / args.fps)
            else:
                time.sleep(1.0 / args.fps)
            if args.frames and n >= args.frames:
                break
    finally:
        fig.savefig(os.path.join(args.out, "kamera_terakhir.png"), dpi=130)
        cam.release()
        plt.close(fig)
    print(f"{n} frame diproses. Frame terakhir: "
          f"{os.path.join(args.out, 'kamera_terakhir.png')}")


# --------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        description="Analisis citra termal: radiasi benda hitam, UHI, hotspot.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("physics", help="Kurva Planck dan puncak Wien")
    s.add_argument("--out", default="hasil")
    s.set_defaults(func=cmd_physics)

    s = sub.add_parser("demo", help="Demo lengkap dengan data sintetis")
    s.add_argument("--out", default="hasil")
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("landsat", help="Proses Landsat 8/9 Level-1")
    s.add_argument("--scene-dir", help="folder hasil unduhan USGS (berkas "
                   "MTL dan band dicari otomatis)")
    s.add_argument("--mtl", help="berkas *_MTL.txt")
    s.add_argument("--b10", help="raster Band 10 (DN)")
    s.add_argument("--b6", help="Band 6 (SWIR1), untuk NDBI/--auto-urban")
    s.add_argument("--bbox", help="potong ke area: barat,selatan,timur,utara "
                   "(derajat; butuh rasterio)")
    s.add_argument("--auto-urban", action="store_true",
                   help="buat mask kota heuristik dari NDBI/NDVI")
    s.add_argument("--band", type=int, default=10, choices=(10, 11))
    s.add_argument("--b4", help="Band 4 (merah), untuk NDVI/emisivitas")
    s.add_argument("--b5", help="Band 5 (NIR), untuk NDVI/emisivitas")
    s.add_argument("--emissivity", type=float, default=0.98,
                   help="emisivitas tetap bila B4/B5 tidak diberikan")
    s.add_argument("--urban-mask", help="raster mask kawasan kota (>0 = kota)")
    s.add_argument("--buffer-px", type=int, default=100,
                   help="lebar zona rujukan (piksel)")
    s.add_argument("--gap-px", type=int, default=5,
                   help="jarak pengecualian dari tepi kota (piksel)")
    s.add_argument("--window", type=int, default=21)
    s.add_argument("--z", type=float, default=3.0)
    s.add_argument("--min-excess", type=float, default=5.0)
    s.add_argument("--out", default="hasil")
    s.set_defaults(func=cmd_landsat)

    s = sub.add_parser("hotspot", help="Deteksi hotspot dari raster suhu")
    s.add_argument("--t11", required=True, help="raster suhu ~11 um")
    s.add_argument("--t4", help="raster suhu ~4 um (opsional, lebih spesifik)")
    s.add_argument("--celsius", action="store_true",
                   help="masukan dalam Celsius (default Kelvin)")
    s.add_argument("--out", default="hasil")
    s.set_defaults(func=cmd_hotspot)

    s = sub.add_parser("firms", help="LIVE: hotspot near-real-time NASA FIRMS")
    s.add_argument("--map-key", default=os.environ.get("FIRMS_MAP_KEY"),
                   help="MAP_KEY gratis (atau variabel lingkungan FIRMS_MAP_KEY)")
    s.add_argument("--bbox", default="111,-8.8,114.5,-6.8",
                   help="barat,selatan,timur,utara (default: Jawa Timur)")
    s.add_argument("--source", default="VIIRS_SNPP_NRT",
                   help="mis. VIIRS_SNPP_NRT, VIIRS_NOAA20_NRT, MODIS_NRT")
    s.add_argument("--days", type=int, default=1, help="1-5 hari terakhir")
    s.add_argument("--interval", type=float, default=30,
                   help="menit antar pembaruan (default 30)")
    s.add_argument("--once", action="store_true", help="ambil sekali saja")
    s.add_argument("--max-updates", type=int, default=0)
    s.add_argument("--simulate", action="store_true",
                   help="data sintetis untuk uji tampilan (tanpa internet)")
    s.add_argument("--no-window", action="store_true",
                   help="jangan buka jendela; simpan PNG saja")
    s.add_argument("--out", default="hasil")
    s.set_defaults(func=cmd_firms)

    s = sub.add_parser("camera", help="LIVE: tampilan kamera termal")
    s.add_argument("--source", default="sim",
                   help="'sim' (simulasi) atau nomor kamera OpenCV (0,1,...)")
    s.add_argument("--raw-scale", type=float, default=0.01,
                   help="frame 16-bit -> Kelvin (0.01 = centi-Kelvin)")
    s.add_argument("--y16", action="store_true",
                   help="minta format Y16 (kamera radiometrik UVC)")
    s.add_argument("--t-min", type=float, default=20.0,
                   help="skala relatif untuk frame 8-bit (C)")
    s.add_argument("--t-max", type=float, default=40.0)
    s.add_argument("--emissivity", type=float, default=1.0,
                   help="koreksi emisivitas pita lebar (1.0 = tanpa koreksi)")
    s.add_argument("--t-refl", type=float, default=20.0,
                   help="suhu pantulan latar (C) untuk koreksi emisivitas")
    s.add_argument("--z", type=float, default=3.0)
    s.add_argument("--min-excess", type=float, default=5.0)
    s.add_argument("--fps", type=float, default=8.0)
    s.add_argument("--frames", type=int, default=0, help="0 = tanpa batas")
    s.add_argument("--no-window", action="store_true")
    s.add_argument("--out", default="hasil")
    s.set_defaults(func=cmd_camera)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    if len(sys.argv) == 1:       # tombol Run di VS Code tanpa argumen
        main(["demo", "--out", "hasil"])
    else:
        main()
