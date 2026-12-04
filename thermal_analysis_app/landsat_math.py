import re
import numpy as np
from scipy import ndimage as ndi
from .physics import RHO

def parse_mtl(path):
    """Baca berkas metadata Landsat (MTL.txt) menjadi dict key -> value."""
    meta = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = re.match(r"\s*([A-Z0-9_]+)\s*=\s*(.+?)\s*$", line)
            if m:
                meta[m.group(1)] = m.group(2).strip('"')
    return meta

def parse_mtl_group(path, group_name):
    """Read key/value metadata only from one named Landsat MTL group."""
    meta = {}
    current_group = None
    with open(path, "r", encoding="utf-8", errors="ignore") as metadata_file:
        for line in metadata_file:
            group_match = re.match(r"\s*GROUP\s*=\s*(\S+)", line)
            end_match = re.match(r"\s*END_GROUP\s*=", line)
            if group_match:
                current_group = group_match.group(1)
                continue
            if end_match:
                current_group = None
                continue
            if current_group == group_name:
                value_match = re.match(
                    r"\s*([A-Z0-9_]+)\s*=\s*(.+?)\s*$", line
                )
                if value_match:
                    meta[value_match.group(1)] = value_match.group(2).strip('"')
    if not meta:
        raise SystemExit(
            f"Grup {group_name} tidak ditemukan atau tidak berisi parameter: {path}"
        )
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

def landsat_clear_mask(qa_pixel):
    """Return clear Landsat 8/9 C2 pixels, excluding QA_PIXEL bits 0 through 5."""
    qa = np.asarray(qa_pixel, dtype=np.uint16)
    return (qa & 0b111111) == 0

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
