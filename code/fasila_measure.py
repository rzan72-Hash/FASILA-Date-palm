"""
Fasila pilot study - image-based morphometric measurements.

For every palm, the 'whole' frond photo is used:
  1. find the measuring tape and work out pixels per cm
     (the tape alternates bright/dark green every 10 cm)
  2. separate the frond from the canvas, the tape and the ID card
  3. measure shape, leaflet angle and colour features

Run:  python fasila_measure.py <Fasila_Data folder> <output folder> [metadata file ...]
"""
import sys, os, json
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy import ndimage
from skimage import color, morphology, measure, filters, feature

# ---------------------------------------------------------------- helpers
def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0


def tape_masks(rgb):
    """Bright tape segments: vivid light green. Returns bright mask."""
    hsv = color.rgb2hsv(rgb)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bright = (h > 0.25) & (h < 0.45) & (s > 0.45) & (v > 0.55)
    bright = morphology.remove_small_objects(bright, 150)
    return bright


def fit_tape_line(bright):
    """Fit a straight line through the bright tape pixels (PCA)."""
    ys, xs = np.nonzero(bright)
    if len(xs) < 500:
        return None
    pts = np.column_stack([xs, ys]).astype(float)
    c = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    d = vt[0]                      # direction along tape
    t = (pts - c) @ d
    off = np.abs((pts - c) @ np.array([-d[1], d[0]]))
    keep = off < np.percentile(off, 95) + 3
    return dict(c=c, d=d, tmin=t[keep].min(), tmax=t[keep].max(),
                halfwidth=max(6.0, np.percentile(off[keep], 98)))


def px_per_cm(rgb, line, bright):
    """Each bright-green block of the tape is exactly 10 cm long.
    Measure every complete bright block along the tape direction and take the median."""
    H, W = rgb.shape[:2]
    m = morphology.closing(bright, morphology.disk(4))
    lab_img = measure.label(m)
    c, d = line["c"], line["d"]
    lens = []
    for reg in measure.regionprops(lab_img):
        if reg.area < 300:
            continue
        ys, xs = reg.coords[:, 0], reg.coords[:, 1]
        # skip blocks cut by the image border
        if ys.min() <= 2 or ys.max() >= H - 3 or xs.min() <= 2 or xs.max() >= W - 3:
            continue
        t = (np.column_stack([xs, ys]) - c) @ d
        lens.append(t.max() - t.min())
    lens = np.array(lens)
    if len(lens) < 2:
        return np.nan, len(lens)
    med = np.median(lens)
    good = lens[(lens > 0.75 * med) & (lens < 1.25 * med)]
    if len(good) < 2:
        return np.nan, len(good)
    return float(np.median(good)) / 10.0, int(len(good))


def frond_mask(rgb, line):
    lab = color.rgb2lab(rgb)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    m = (A < -4) & (L > 12) & (L < 92)
    # remove tape (both bright and dark segments) with a band around the fitted line
    if line is not None:
        H, W = rgb.shape[:2]
        yy, xx = np.mgrid[0:H, 0:W]
        rel = np.stack([xx - line["c"][0], yy - line["c"][1]], -1)
        off = np.abs(rel @ np.array([-line["d"][1], line["d"][0]]))
        m &= ~(off < line["halfwidth"] + 10)
    # remove the ID card (bright, low chroma) neighbourhood
    card = (L > 80) & (np.hypot(A, B) < 25)
    card = morphology.dilation(morphology.remove_small_objects(card, 300), morphology.disk(6))
    m &= ~card
    m = morphology.opening(m, morphology.disk(1))
    m = morphology.remove_small_objects(m, 400)
    # keep the main component (closing first so leaflets join the rachis)
    closed = morphology.closing(m, morphology.disk(9))
    lab_img = measure.label(closed)
    if lab_img.max() == 0:
        return m
    big = np.argmax(np.bincount(lab_img.ravel())[1:]) + 1
    return m & (lab_img == big)


def shape_features(mask, ppc):
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(float)
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    ax = vt[0]
    if ax[1] > 0:                  # point the axis upwards (tip is at the top of the photo)
        ax = -ax
    nrm = np.array([-ax[1], ax[0]])
    u = (pts - c) @ ax
    v = (pts - c) @ nrm
    u0, u1 = np.percentile(u, [0.5, 99.5])
    bins = np.linspace(u0, u1, 41)
    widths = []
    for i in range(40):
        sel = (u >= bins[i]) & (u < bins[i + 1])
        if sel.sum() < 30:
            widths.append(0)
            continue
        lo, hi = np.percentile(v[sel], [1, 99])
        widths.append(hi - lo)
    widths = np.array(widths)
    length = u1 - u0
    wmax = np.percentile(widths, 95)
    imax = int(np.argmax(ndimage.uniform_filter1d(widths, 5)))
    hull = morphology.convex_hull_image(mask)
    feats = dict(
        length_cm=length / ppc if ppc == ppc else np.nan,
        max_width_cm=wmax / ppc if ppc == ppc else np.nan,
        length_width_ratio=length / wmax,
        max_width_position=(imax + 0.5) / 40.0,   # 0 = base, 1 = tip
        leaf_fill_ratio=mask.sum() / hull.sum(),  # leaflet density inside the outline
    )
    return feats, ax


def leaflet_angle(rgb, mask, ax):
    """Median angle (deg) between leaflet edges and the rachis axis."""
    g = color.rgb2gray(rgb)
    Axx, Axy, Ayy = feature.structure_tensor(g, sigma=2.5, order="xy")
    # orientation of the dominant line (perpendicular to gradient)
    theta = 0.5 * np.arctan2(2 * Axy, Axx - Ayy) + np.pi / 2
    l1 = 0.5 * (Axx + Ayy + np.sqrt((Axx - Ayy) ** 2 + 4 * Axy ** 2))
    l2 = 0.5 * (Axx + Ayy - np.sqrt((Axx - Ayy) ** 2 + 4 * Axy ** 2))
    coh = (l1 - l2) / (l1 + l2 + 1e-9)
    inner = morphology.erosion(mask, morphology.disk(2))
    sel = inner & (coh > 0.5) & (l1 > np.percentile(l1[inner], 40))
    vec = np.stack([np.cos(theta[sel]), np.sin(theta[sel])], -1)
    axang = np.abs(vec @ ax)                       # |cos| between line and axis
    ang = np.degrees(np.arccos(np.clip(axang, 0, 1)))
    w = coh[sel]
    o = np.argsort(ang)
    cw = np.cumsum(w[o]) / w.sum()
    return float(ang[o][np.searchsorted(cw, 0.5)])


def colour_features(rgb, mask, line):
    lab = color.rgb2lab(rgb)
    # normalise by the canvas (same cloth in every photo) to reduce lighting effects
    H, W = rgb.shape[:2]
    canvas = ~morphology.dilation(mask, morphology.disk(8))
    if line is not None:
        yy, xx = np.mgrid[0:H, 0:W]
        rel = np.stack([xx - line["c"][0], yy - line["c"][1]], -1)
        canvas &= np.abs(rel @ np.array([-line["d"][1], line["d"][0]])) > line["halfwidth"] + 15
    canvas &= lab[..., 0] < 85          # drop the white ID card
    ref = np.median(rgb[canvas], 0)
    rgbn = np.clip(rgb / ref * np.array([0.75, 0.62, 0.47]), 0, 1)
    labn = color.rgb2lab(rgbn)
    Lf, Af, Bf = [np.median(labn[..., i][mask]) for i in range(3)]
    return dict(L_lightness=Lf, a_green_red=Af, b_blue_yellow=Bf,
                hue_angle_deg=float(np.degrees(np.arctan2(Bf, Af))))


def overlay(rgb, mask, line, path, title):
    im = Image.fromarray((rgb * 255).astype(np.uint8))
    ov = np.array(im).copy()
    ov[mask] = (0.45 * ov[mask] + 0.55 * np.array([255, 0, 200])).astype(np.uint8)
    im2 = Image.fromarray(ov)
    d = ImageDraw.Draw(im2)
    if line is not None:
        p0 = line["c"] + line["tmin"] * line["d"]
        p1 = line["c"] + line["tmax"] * line["d"]
        d.line([tuple(p0), tuple(p1)], fill=(255, 255, 0), width=4)
    d.rectangle([0, 0, 960, 40], fill=(0, 0, 0))
    d.text((10, 10), title, fill=(255, 255, 255))
    im2.save(path, quality=80)


# ---------------------------------------------------------------- main
def run(data_dir, out_dir, meta_files=("metadata.csv",)):
    os.makedirs(os.path.join(out_dir, "qc"), exist_ok=True)
    meta = pd.concat([pd.read_csv(os.path.join(data_dir, m)) for m in meta_files], ignore_index=True)
    rows = []
    for _, r in meta[meta.part == "whole"].iterrows():
        path = os.path.join(data_dir, r.relative_path)
        rgb = load_rgb(path)
        bright = tape_masks(rgb)
        line = fit_tape_line(bright)
        ppc, nseg = px_per_cm(rgb, line, bright) if line else (np.nan, 0)
        mask = frond_mask(rgb, line)
        f, ax = shape_features(mask, ppc)
        f["leaflet_angle_deg"] = leaflet_angle(rgb, mask, ax)
        f.update(colour_features(rgb, mask, line))
        f.update(dict(palm_id=r.palm_id, cultivar=r.cultivar, frond_id=r.frond_id,
                      image=r.file_name, px_per_cm=ppc, tape_segments_used=nseg))
        rows.append(f)
        overlay(rgb, mask, line, os.path.join(out_dir, "qc", r.palm_id + ".jpg"),
                f"{r.palm_id}  px/cm={ppc:.2f}  L/W={f['length_width_ratio']:.2f}  angle={f['leaflet_angle_deg']:.1f}")
        print(r.palm_id, round(ppc, 2), nseg)
    df = pd.DataFrame(rows)
    first = ["palm_id", "cultivar", "frond_id", "image", "px_per_cm", "tape_segments_used"]
    df = df[first + [c for c in df.columns if c not in first]]
    df.to_csv(os.path.join(out_dir, "pilot_features.csv"), index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], tuple(sys.argv[3:]) or ("metadata.csv",))
