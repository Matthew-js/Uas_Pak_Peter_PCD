import os
import numpy as np
import matplotlib.pyplot as plt
from .physics import planck_radiance, wien_peak_wavelength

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
