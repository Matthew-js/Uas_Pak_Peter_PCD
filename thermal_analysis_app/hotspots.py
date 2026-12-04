import numpy as np
from scipy import ndimage as ndi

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

def cluster_count(mask):
    _, n = ndi.label(mask, structure=np.ones((3, 3)))
    return int(n)
