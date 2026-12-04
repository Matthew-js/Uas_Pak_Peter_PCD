import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def make_figure(path, tb_c, lst_c, urban=None, ring=None, hot=None,
                title_suffix="", brightness_label="Suhu kecerahan T_B (°C)",
                surface_label="LST (koreksi emisivitas) (°C)",
                hotspot_label="Titik panas"):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    im0 = axes[0].imshow(tb_c, cmap="inferno")
    axes[0].set_title(brightness_label + title_suffix)
    fig.colorbar(im0, ax=axes[0], fraction=0.046)

    lo, hi = np.nanpercentile(lst_c, [1, 99])
    im1 = axes[1].imshow(lst_c, cmap="inferno", vmin=lo, vmax=hi)
    axes[1].set_title(surface_label)
    fig.colorbar(im1, ax=axes[1], fraction=0.046)
    if urban is not None:
        axes[1].contour(urban, levels=[0.5], colors="cyan", linewidths=1)
    if ring is not None:
        axes[1].contour(ring, levels=[0.5], colors="lime", linewidths=0.8)

    axes[2].imshow(lst_c, cmap="gray", vmin=lo, vmax=hi)
    if hot is not None and hot.any():
        rr, cc = np.nonzero(hot)
        axes[2].scatter(cc, rr, s=40, facecolors="none", edgecolors="red",
                        linewidths=1.2, label=f"{len(rr)} piksel")
        axes[2].legend(loc="upper right", fontsize=8)
    axes[2].set_title(hotspot_label + " terdeteksi")
    for a in axes:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
