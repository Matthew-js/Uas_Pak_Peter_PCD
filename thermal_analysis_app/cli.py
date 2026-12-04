import argparse
import os
from .demo import cmd_demo
from .live import cmd_camera, cmd_firms
from .physics_cli import cmd_physics
from .processing import cmd_hotspot, cmd_landsat, cmd_landsat_l2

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

    s = sub.add_parser(
        "landsat-l2",
        help="Proses Landsat Collection 2 Level-2 (LST siap pakai)",
    )
    s.add_argument("--scene-dir", required=True, help="folder adegan Level-2")
    s.add_argument("--bbox", help="barat,selatan,timur,utara dalam derajat")
    s.add_argument("--auto-urban", action="store_true",
                   help="buat mask kota heuristik dari NDBI/NDVI")
    s.add_argument("--urban-mask", help="raster batas kota (>0 = kota)")
    s.add_argument("--buffer-px", type=int, default=100)
    s.add_argument("--gap-px", type=int, default=5)
    s.add_argument("--window", type=int, default=21)
    s.add_argument("--z", type=float, default=3.0)
    s.add_argument("--min-excess", type=float, default=5.0)
    s.add_argument("--out", default="hasil_landsat_l2")
    s.set_defaults(func=cmd_landsat_l2)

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
