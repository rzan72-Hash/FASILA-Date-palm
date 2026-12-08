"""Fasila pilot study - figure: one dot per palm, black bar = cultivar mean."""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["Ajwa", "Safawi", "Rothanah"]
COLORS = {"Ajwa": "#257de0", "Safawi": "#f47230", "Rothanah": "#f2a600"}
PANELS = [("max_width_cm", "Frond width (cm)"),
          ("length_width_ratio", "Length / width ratio"),
          ("leaflet_angle_deg", "Leaflet angle to rachis (°)"),
          ("L_lightness", "Colour lightness L*")]


def run(out, order=None):
    order = list(order) if order else ORDER
    df = pd.read_csv(os.path.join(out, "pilot_features.csv"))
    df = df[df.cultivar.isin(order)]
    comp = pd.read_csv(os.path.join(out, "cultivar_comparison.csv"))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    rng = np.random.default_rng(1)
    for ax, (f, label) in zip(axes, PANELS):
        for i, cv in enumerate(order):
            sub = df[df.cultivar == cv]
            x = i + rng.uniform(-0.12, 0.12, len(sub))
            ax.scatter(x, sub[f], s=55, color=COLORS[cv], edgecolor="white", linewidth=1.5, zorder=3)
            ax.hlines(sub[f].mean(), i - 0.28, i + 0.28, color="#222222", linewidth=2, zorder=4)
        p = comp.loc[comp.feature.str.startswith(label.split(" (")[0].split(" L*")[0][:12]), "anova_p"]
        ptxt = ("ANOVA p < 0.001" if p.iloc[0] < 0.001 else f"ANOVA p = {p.iloc[0]:.3f}") if len(p) else ""
        ax.set_title(f"{label}\n{ptxt}", fontsize=10, loc="left")
        ax.set_xticks(range(3)); ax.set_xticklabels(order)
        ax.set_xlim(-0.6, 2.6)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#999999"); ax.spines["bottom"].set_color("#999999")
    fig.tight_layout()
    path = os.path.join(out, "pilot_features_by_cultivar.png")
    fig.savefig(path, dpi=200)
    return path


if __name__ == "__main__":
    print(run(sys.argv[1], sys.argv[2:] or None))
