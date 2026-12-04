import csv
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from .hotspots import detect_local_anomaly
from .raster_io import write_csv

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
