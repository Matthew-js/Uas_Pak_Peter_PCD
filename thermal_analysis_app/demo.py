import json
import os
import numpy as np
from scipy import ndimage as ndi
from .hotspots import detect_hotspots_contextual, detect_local_anomaly
from .landsat_math import brightness_to_lst, compute_suhi, emissivity_from_ndvi, dn_to_radiance, radiance_to_brightness_temp
from .raster_io import write_csv
from .visualization import make_figure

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
