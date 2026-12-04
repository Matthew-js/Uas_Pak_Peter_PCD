import csv
import os
import re
import numpy as np

def read_raster(path, bbox=None):
    """Baca raster. bbox=(barat,selatan,timur,utara) dalam derajat (WGS84)
    memotong citra (butuh rasterio). Kembalikan (array, profile atau None)."""
    path = os.fspath(path)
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

def read_aligned_raster(path, bbox, reference_shape, reference_profile, label):
    """Read a raster and reject grids that cannot be compared pixel by pixel."""
    array, profile = read_raster(path, bbox)
    if array.shape != reference_shape:
        raise SystemExit(
            f"{label} memiliki ukuran {array.shape}; "
            f"ukuran yang diharapkan {reference_shape}."
        )
    if profile is not None and reference_profile is not None:
        if (profile.get("transform") != reference_profile.get("transform")
                or profile.get("crs") != reference_profile.get("crs")):
            raise SystemExit(
                f"Grid {label} tidak selaras dengan raster termal."
            )
    return array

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

def find_l2_scene_files(folder):
    """Find Landsat Collection 2 Level-2 bands in a prepared scene folder."""
    files = os.listdir(folder)

    def pick(suffix):
        hits = sorted(
            name for name in files if name.upper().endswith(suffix.upper())
        )
        return os.path.join(folder, hits[0]) if hits else None

    return {
        "mtl": pick("_MTL.TXT"),
        "st_b10": pick("_ST_B10.TIF"),
        "b4": pick("_SR_B4.TIF"),
        "b5": pick("_SR_B5.TIF"),
        "b6": pick("_SR_B6.TIF"),
        "qa_pixel": pick("_QA_PIXEL.TIF"),
    }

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
