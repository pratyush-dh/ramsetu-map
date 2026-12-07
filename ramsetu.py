"""Ram Setu map + shoal-crest profile.
GLO-30 land (>0 m) over GEBCO bathymetry. Output grid: UTM 44N (EPSG:32644), metres.
GEBCO is ~450 m native (resampled to RES, no new detail); vertical datums not harmonised.
"""
import argparse
import os
import warnings
from pathlib import Path

# A system-wide PostGIS/PostgreSQL install often sets these to its own (older) PROJ/GDAL data,
# which breaks the PROJ bundled with the rasterio/pyproj wheels. Use the bundled data instead.
for _v in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
    os.environ.pop(_v, None)

import numpy as np
import rasterio
import matplotlib.pyplot as plt
import datetime
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib import transforms
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap, LightSource
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.merge import merge
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label, map_coordinates, zoom
from scipy.spatial import cKDTree

CRS, NODATA = "EPSG:32644", -32767.0
tf_fwd = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
tf_inv = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=HERE / "data")
    p.add_argument("--out", type=Path, default=None, help="output folder (default: out/<res>m)")
    p.add_argument("--gebco", default="gebco_clip.tif")
    p.add_argument("--glo30", nargs="+", default=[
        "Copernicus_DSM_COG_10_N09_00_E079_00_DEM.tif",
        "Copernicus_DSM_COG_10_N09_00_E080_00_DEM.tif"])
    p.add_argument("--bbox", nargs=4, type=float, default=(79.0, 8.9, 80.1, 9.5),
                   metavar=("W", "S", "E", "N"))
    p.add_argument("--res", type=float, default=200.0, help="grid resolution, m")
    p.add_argument("--start", nargs=2, type=float, default=(79.437, 9.160), metavar=("LON", "LAT"))
    p.add_argument("--end", nargs=2, type=float, default=(79.685, 9.081), metavar=("LON", "LAT"))
    p.add_argument("--map-pad", type=float, default=18.0, help="map margin around the axis, km")
    p.add_argument("--bathy-exag", type=float, default=250.0, help="vertical exaggeration of sea-floor hillshade")
    p.add_argument("--author", default="Pratyush Dhungana", help="credit line printed on the map")
    p.add_argument("--half-w", type=float, default=2500.0, help="profile swath half-width either side of the path, m")
    a = p.parse_args()
    if a.out is None:
        a.out = HERE / "out" / f"{a.res:g}m"
    return a


def build_grid(bbox, res, tf):
    cx, cy = tf.transform([bbox[0], bbox[2]] * 2, [bbox[1]] * 2 + [bbox[3]] * 2)
    x0, x1 = np.floor(min(cx) / res) * res, np.ceil(max(cx) / res) * res
    y0, y1 = np.floor(min(cy) / res) * res, np.ceil(max(cy) / res) * res
    w, h = int((x1 - x0) / res), int((y1 - y0) / res)
    return x0, x1, y0, y1, w, h, from_origin(x0, y1, res, res)


def load_merged(a, tf):
    """Return (z, grid) with GLO-30 land over GEBCO sea on the target grid."""
    x0, x1, y0, y1, w, h, T = build_grid(a.bbox, a.res, tf)

    def to_grid(src, resampling, **kw):
        dst = np.full((h, w), np.nan, np.float32)
        reproject(src, dst, dst_transform=T, dst_crs=CRS, dst_nodata=np.nan, resampling=resampling, **kw)
        return dst

    with rasterio.open(a.data / a.gebco) as ds:
        if ds.crs is None:
            raise ValueError("GEBCO file has no CRS")
        gebco = to_grid(rasterio.band(ds, 1), Resampling.cubic, src_nodata=ds.nodata)

    dss = [rasterio.open(a.data / n) for n in a.glo30]
    try:
        if len({str(d.crs) for d in dss}) != 1:
            raise ValueError("GLO-30 tiles have mixed CRS")
        pad = 0.02
        b = a.bbox
        arr, T_src = merge(dss, bounds=(b[0] - pad, b[1] - pad, b[2] + pad, b[3] + pad), nodata=NODATA)
        src_crs = dss[0].crs
    finally:
        for d in dss:
            d.close()
    glo = to_grid(arr[0].astype(np.float32), Resampling.average,
                  src_transform=T_src, src_crs=src_crs, src_nodata=NODATA)

    # GLO-30 reports open water as 0 m, so only trust it above 0
    z = np.where(glo > 0, glo, gebco)
    print(f"{w}x{h} cells @ {a.res:g} m | z {np.nanmin(z):.0f} to {np.nanmax(z):.0f} m | NaN {np.isnan(z).mean():.1%}")
    return z, (x0, x1, y0, y1)


PAPER, PAPER_DK = "#f1e4c3", "#e6d2a2"
INK, MUTED, MAROON, SAFFRON = "#3b2417", "#6e5438", "#7a1d12", "#e08a1e"
CHAIN_CM = LinearSegmentedColormap.from_list("chain", ["#ffcf5a", "#f39a2c", "#d6501c", "#a02a14", "#5e1a0e"])
SEA_CM = LinearSegmentedColormap.from_list("sea", ["#1f3b4d", "#2f5d6b", "#5d8f96", "#a9c4bb", "#dfe0c8"])
LAND_CM = LinearSegmentedColormap.from_list("land", ["#ecd9a2", "#dcc07f", "#c4a05e", "#a07c42", "#7c5c2c"])
HALO = [pe.withStroke(linewidth=2.2, foreground=(0.95, 0.89, 0.76, .9))]
SERIF = ["Palatino Linotype", "Book Antiqua", "Georgia", "DejaVu Serif"]
DEVA = "Nirmala UI"
plt.rcParams["font.family"] = SERIF
plt.rcParams["image.composite_image"] = False  # keep full-resolution rasters in the PDF
plt.rcParams["pdf.fonttype"] = 42  # embed TrueType so text stays live/selectable in the PDF


def big_land(zz, res, min_km2=4.0):
    """Mask of large landmasses (Mannar, Dhanushkodi spit); islets and bars are kept out of it."""
    lab, nl = label(zz > 0)
    areas = np.bincount(lab.ravel(), minlength=nl + 1) * res * res / 1e6
    areas[0] = 0
    return areas[lab] > min_km2


def sea_color(v):
    return SEA_CM(np.clip((v + 100) / 100, 0, 1) ** 1.6)


def graticule(ax, ext, step):
    """Faint lon/lat lines; returns where each crosses the four frame edges."""
    x0, x1, y0, y1 = ext
    lo0, la0 = tf_inv.transform(x0, y0)
    lo1, la1 = tf_inv.transform(x1, y1)
    cr = {"b": [], "t": [], "l": [], "r": []}
    for lon in np.arange(np.ceil(min(lo0, lo1) / step) * step, max(lo0, lo1) + step, step):
        la = np.linspace(la0 - 0.3, la1 + 0.3, 200)
        X, Y = tf_fwd.transform(np.full_like(la, lon), la)
        ax.plot(X, Y, color=INK, lw=0.35, ls=(0, (1.5, 4)), alpha=.55, zorder=3)
        for k, yy in (("b", y0), ("t", y1)):
            xx = np.interp(yy, Y, X)
            if x0 < xx < x1:
                cr[k].append((xx, f"{lon:.1f}°E"))
    for lat in np.arange(np.ceil(la0 / step) * step, la1 + step, step):
        lo = np.linspace(lo0 - 0.3, lo1 + 0.3, 200)
        X, Y = tf_fwd.transform(lo, np.full_like(lo, lat))
        ax.plot(X, Y, color=INK, lw=0.35, ls=(0, (1.5, 4)), alpha=.55, zorder=3)
        for k, xx in (("l", x0), ("r", x1)):
            yy = np.interp(xx, X, Y)
            if y0 < yy < y1:
                cr[k].append((yy, f"{lat:.1f}°N"))
    return cr


def frame_strips(ax, ext, cr, sw=0.0048):
    """Alternating maroon/parchment graticule border just inside the frame."""
    x0, x1, y0, y1 = ext
    sx = sw * (y1 - y0) / (x1 - x0)
    bt = transforms.blended_transform_factory(ax.transData, ax.transAxes)
    lr = transforms.blended_transform_factory(ax.transAxes, ax.transData)
    for key, (lo, hi), tr in (("b", (x0, x1), bt), ("t", (x0, x1), bt), ("l", (y0, y1), lr), ("r", (y0, y1), lr)):
        pts = [lo] + sorted(p for p, _ in cr[key]) + [hi]
        for i, (u, v) in enumerate(zip(pts[:-1], pts[1:])):
            fc = MAROON if i % 2 == 0 else PAPER
            if key in "bt":
                xy, w_, h_ = (u, 0 if key == "b" else 1 - sw), v - u, sw
            else:
                xy, w_, h_ = (0 if key == "l" else 1 - sx, u), sx, v - u
            ax.add_patch(Rectangle(xy, w_, h_, transform=tr, fc=fc, ec=INK, lw=0.4, zorder=12))


def card(ax, x, y, w, h):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.005", transform=ax.transAxes,
                                fc=(0.96, 0.9, 0.76, .93), ec=MAROON, lw=0.8, zorder=20))


def ramp_swatch(ax, x, y, w, h, colors):
    k = ax.inset_axes([x, y, w, h], zorder=22)
    k.imshow(np.asarray(colors)[None], aspect="auto")
    k.set_xticks([]); k.set_yticks([])
    for sp in k.spines.values():
        sp.set_linewidth(0.6); sp.set_color(INK)


def load_locator(path):
    with rasterio.open(path) as ds:
        scale = max(1, ds.width // 700)
        arr = ds.read(1, out_shape=(ds.height // scale, ds.width // scale), resampling=Resampling.average)
        b = ds.bounds
    return arr.astype(np.float32), (b.left, b.right, b.bottom, b.top)


def locator_inset(ax, loc, ext):
    arr, lext = loc
    k = ax.inset_axes([0.775, 0.665, 0.205, 0.30], zorder=22)
    img = np.where(arr[..., None] > 0, np.array([.93, .85, .62]), sea_color(arr)[..., :3] * .4 + .6)
    k.imshow(img, extent=lext, aspect="equal", interpolation="bilinear")
    x0, x1, y0, y1 = ext
    ring = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)])
    lo, la = tf_inv.transform(ring[:, 0], ring[:, 1])
    k.plot(lo, la, color=MAROON, lw=1.3)
    k.set_xlim(lext[0], lext[1]); k.set_ylim(lext[2], lext[3])
    for t, lo_, la_ in (("I N D I A", 78.15, 10.9), ("S R I   L A N K A", 80.95, 7.75)):
        k.text(lo_, la_, t, fontsize=5.6, style="italic", color=INK, ha="center", va="center", path_effects=HALO)
    k.set_xticks([]); k.set_yticks([])
    for sp in k.spines.values():
        sp.set_linewidth(1.0); sp.set_color(MAROON)


def river_text(ax, chain, text, s_center, offset, fs, m_per_pt, color, tracking=6.0):
    """Lay letters along a smoothed, offset copy of the path so the label flows like a river."""
    sm = gaussian_filter1d(chain, 20, axis=0, mode="nearest")
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(sm, axis=0).T))]
    tan = np.gradient(sm, axis=0); tan /= np.hypot(*tan.T)[:, None]
    nrm = np.c_[-tan[:, 1], tan[:, 0]]
    fp = FontProperties(family=SERIF, style="italic", weight="bold")
    adv = [(0.5 * fs if ch == " " else TextPath((0, 0), ch, size=fs, prop=fp).get_extents().width) + tracking for ch in text]
    total = sum(adv)
    pos = np.cumsum(adv) - np.array(adv) / 2 - total / 2
    for ch, p_pt in zip(text, pos):
        if ch == " ":
            continue
        s_ = s_center + p_pt * m_per_pt
        i = int(np.clip(np.searchsorted(seg, s_), 1, len(seg) - 1))
        pt = sm[i] + nrm[i] * offset
        ang = np.degrees(np.arctan2(tan[i, 1], tan[i, 0]))
        ax.text(pt[0], pt[1], ch, fontsize=fs, fontweight="bold", style="italic", color=color, ha="center",
                va="center", rotation=ang, rotation_mode="anchor", zorder=9,
                path_effects=[pe.withStroke(linewidth=3, foreground=(0.96, 0.9, 0.76, .92))])


def rosette(fig, cx, cy, r, n=8):
    """Eight-petal lotus motif, drawn in inches."""
    tr = fig.dpi_scale_trans
    fig.add_artist(Circle((cx, cy), r * 1.08, transform=tr, fc=PAPER, ec=MAROON, lw=1.0, zorder=30))
    for k in range(n):
        ang = 360 * k / n
        px, py = cx + 0.52 * r * np.cos(np.radians(ang)), cy + 0.52 * r * np.sin(np.radians(ang))
        fig.add_artist(Ellipse((px, py), r * 0.95, r * 0.42, angle=ang, transform=tr, fc=SAFFRON, ec=MAROON, lw=0.5,
                               alpha=.9, zorder=31))
    fig.add_artist(Circle((cx, cy), r * 0.2, transform=tr, fc=MAROON, ec=INK, lw=0.4, zorder=32))


def plot_map(z, grid, res, p0, p1, path, pad_km=18.0, bathy_exag=250.0, chain=None, corridor_km=3.5,
             chain_level=-4.0, locator=None, info=None, author=""):
    """Cartographic chart of the Ram Setu shoal chain in a parchment / Indic manuscript-map style."""
    info = info or {}
    gx0, gx1, gy0, gy1 = grid
    pad = pad_km * 1000
    ex0 = max(gx0, np.floor((min(p0[0], p1[0]) - pad) / res) * res)
    ex1 = min(gx1, np.ceil((max(p0[0], p1[0]) + pad) / res) * res)
    ey0 = max(gy0, np.floor((min(p0[1], p1[1]) - pad) / res) * res)
    ey1 = min(gy1, np.ceil((max(p0[1], p1[1]) + pad) / res) * res)
    r0, r1 = int(round((gy1 - ey1) / res)), int(round((gy1 - ey0) / res))
    c0, c1 = int(round((ex0 - gx0) / res)), int(round((ex1 - gx0) / res))
    zz = np.nan_to_num(z[r0:r1, c0:c1], nan=-100)
    ext = (ex0, ex1, ey0, ey1)

    sea = np.minimum(gaussian_filter(zz, 400 / res), 0)
    zp = np.where(zz > 0, zz, sea)

    sea_rgb = sea_color(zp)[..., :3]
    land_rgb = LAND_CM(np.clip(zz / 25, 0, 1))[..., :3]
    shade = LightSource(315, 45).hillshade(np.where(zz > 0, zz, 0), vert_exag=25, dx=res, dy=res)
    land_rgb = land_rgb * (0.78 + 0.22 * shade[..., None])
    bz = np.minimum(gaussian_filter(zz, 380 / res), 0)
    bsh = sum(w * LightSource(az, 40).hillshade(bz, vert_exag=bathy_exag, dx=res, dy=res)
              for az, w in ((315, .5), (270, .25), (360, .25)))
    bsh = np.clip((bsh - np.median(bsh)) * 1.6, -0.32, 0.5)
    sea_rgb = np.clip(sea_rgb * (1 + 0.85 * bsh[..., None]) + 0.10 * np.clip(bsh[..., None], 0, 1), 0, 1)
    land = gaussian_filter((zz > 0).astype(float), 0.7)[..., None]
    rgb = np.clip(land * land_rgb + (1 - land) * sea_rgb, 0, 1)

    # aged-paper toning: sepia wash + faint grain (applied before the Ram Setu band so the band stays vivid)
    rng = np.random.default_rng(7)
    grain = gaussian_filter(rng.normal(size=zz.shape), 0.9)
    grain = grain / grain.std() * 0.018
    rgb = np.clip(rgb * np.array([1.0, 0.95, 0.84]) * (1 + grain[..., None]), 0, 1)

    if chain is not None:
        rr, cc = np.mgrid[0:zz.shape[0], 0:zz.shape[1]]
        cx_, cy_ = ex0 + (cc + .5) * res, ey1 - (rr + .5) * res
        dense = np.vstack([np.c_[np.linspace(a_[0], b_[0], 12), np.linspace(a_[1], b_[1], 12)]
                           for a_, b_ in zip(chain[:-1], chain[1:])])
        dist = cKDTree(dense).query(np.c_[cx_.ravel(), cy_.ravel()])[0].reshape(zz.shape)
        grey = (rgb @ np.array([.3, .59, .11]))[..., None]
        wf = (np.clip((dist - 4000) / 14000, 0, 1) * 0.35)[..., None]
        rgb = np.clip(rgb * (1 - wf) + (grey * .85 + .15) * wf * np.array([1.0, .95, .84]), 0, 1)
        big = big_land(zz, res)
        band = gaussian_filter(((zp > chain_level) & (dist < corridor_km * 1000) & ~big).astype(float), 0.8)
        band = np.where(gaussian_filter(big.astype(float), 1.5) > 0.05, 0, band)
        crgb = CHAIN_CM(np.clip((zp - chain_level) / (3.0 - chain_level), 0, 1) ** 0.9)[..., :3]
        relief = np.where(zz > 0, 0.78 + 0.22 * shade, 1 + 0.85 * bsh)[..., None]
        crgb = np.clip(crgb * relief, 0, 1)
        rgb = np.clip(rgb * (1 - 0.92 * band[..., None]) + crgb * 0.92 * band[..., None], 0, 1)
    yy_, xx_ = np.mgrid[0:zz.shape[0], 0:zz.shape[1]]
    vig = 1 - 0.16 * (((xx_ / zz.shape[1] - .5) * 2) ** 2 + ((yy_ / zz.shape[0] - .5) * 2) ** 2) / 2
    rgb = np.clip(rgb * vig[..., None], 0, 1)

    # ---- page layout (inches): title band, map, details footer
    Wi, lm, top, foot = 10.0, 0.85, 1.3, 2.35
    mapw = Wi - 2 * lm
    maph = mapw * (ey1 - ey0) / (ex1 - ex0)
    Hi = maph + top + foot
    fig = plt.figure(figsize=(Wi, Hi))
    fig.patch.set_facecolor(PAPER)
    ax = fig.add_axes([lm / Wi, foot / Hi, mapw / Wi, maph / Hi])
    T = lambda x, y, s, **k: fig.text(x / Wi, y / Hi, s, **k)
    up = 8  # smooth the raster ~8x so it stays crisp at 300 dpi in print / PDF
    big_rgb = np.clip(zoom(rgb.astype(np.float32), (up, up, 1), order=3), 0, 1)
    ax.imshow(big_rgb, extent=ext, interpolation="nearest", zorder=1)
    ax.set_xlim(ex0, ex1); ax.set_ylim(ey0, ey1)

    gk = 10000
    for xx in np.arange(np.ceil(ex0 / gk) * gk, ex1, gk):
        ax.plot([xx, xx], [ey0, ey1], color=INK, lw=0.25, alpha=.2, zorder=3)
    for yy in np.arange(np.ceil(ey0 / gk) * gk, ey1, gk):
        ax.plot([ex0, ex1], [yy, yy], color=INK, lw=0.25, alpha=.2, zorder=3)

    kw = dict(extent=ext, origin="upper", zorder=4)
    ax.contour(zp, levels=[-30, -15, -7, -3, -1], colors="#2f5d6b", linewidths=0.3, alpha=.4, negative_linestyles="solid", **kw)
    major = ax.contour(zp, levels=[-100, -50, -20, -10, -5, -2], colors="#24495a", linewidths=0.55, alpha=.7,
                       negative_linestyles="solid", **kw)
    ax.clabel(major, levels=[-20, -5], fmt=lambda v: f"\u2212{-v:g}", fontsize=6, inline=True, inline_spacing=6)
    ax.contour(zz, levels=[0], colors=INK, linewidths=0.85, **kw)

    cr = graticule(ax, ext, 0.1)
    frame_strips(ax, ext, cr)
    ax.set_xticks([p for p, _ in sorted(cr["b"])], [t for _, t in sorted(cr["b"])])
    ax.set_yticks([p for p, _ in sorted(cr["l"])], [t for _, t in sorted(cr["l"])])
    ax.tick_params(length=0, labelsize=7, colors=MUTED, pad=4)
    sx_ = ax.secondary_xaxis("top", functions=(lambda v: v, lambda v: v))
    sy_ = ax.secondary_yaxis("right", functions=(lambda v: v, lambda v: v))
    xs = np.arange(np.ceil(ex0 / gk) * gk, ex1, gk); ys = np.arange(np.ceil(ey0 / gk) * gk, ey1, gk)
    sx_.set_xticks(xs, [f"{v / 1000:.0f}" for v in xs]); sy_.set_yticks(ys, [f"{v / 1000:.0f}" for v in ys])
    for sa in (sx_, sy_):
        sa.tick_params(length=0, labelsize=6.5, colors=MUTED, pad=4)
        sa.spines[:].set_visible(False)
    for sp in ax.spines.values():
        sp.set_linewidth(1.3); sp.set_color(MAROON)

    # ---- the Ram Setu path
    if chain is not None:
        ax.plot(chain[:, 0], chain[:, 1], color=PAPER, lw=4.2, solid_capstyle="round", zorder=6, alpha=.92)
        ax.plot(chain[:, 0], chain[:, 1], color=MAROON, lw=1.7, solid_capstyle="round", zorder=7)
        seg = np.r_[0, np.cumsum(np.hypot(*np.diff(chain, axis=0).T))]
        tang = lambda i: (lambda t: t / np.hypot(*t))(chain[min(i + 3, len(chain) - 1)] - chain[max(i - 3, 0)])
        for km in [k for k in range(5, int(seg[-1] / 1000) + 1, 5) if seg[-1] / 1000 - k > 2.5]:
            i = int(np.searchsorted(seg, km * 1000))
            t = tang(i); nrm = np.array([-t[1], t[0]])
            a_, b_ = chain[i] - nrm * 500, chain[i] + nrm * 500
            ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color=MAROON, lw=1.1, zorder=7)
            ax.text(*(chain[i] - nrm * 1300), str(km), fontsize=6.5, ha="center", va="center", color=MAROON, zorder=8,
                    path_effects=HALO)
        m_per_pt = (ex1 - ex0) / (mapw * 72)
        river_text(ax, chain, "RAM SETU", seg[-1] * .52, 5200, 15, m_per_pt, MAROON)
        for p, t_ in ((chain[0], "A"), (chain[-1], "B")):
            ax.plot(*p, "o", ms=5.5, mfc=PAPER, mec=MAROON, mew=1.3, zorder=9)
            ax.annotate(t_, p, xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8,
                        fontweight="bold", color=MAROON, zorder=9, path_effects=HALO)

    for t, lo, la, c in (("Rameswaram I.", 79.345, 9.285, "#4a3320"), ("Mannar I.", 79.78, 9.045, "#4a3320"),
                         ("P A L K   B A Y", 79.52, 9.34, "#24495a"), ("G U L F   O F   M A N N A R", 79.55, 8.93, "#d9e3d2")):
        x, y = tf_fwd.transform(lo, la)
        if ex0 < x < ex1 and ey0 < y < ey1:
            ax.text(x, y, t, ha="center", va="center", fontsize=7.5, color=c, style="italic", alpha=.92, zorder=8,
                    path_effects=HALO if c != "#d9e3d2" else [pe.withStroke(linewidth=1.8, foreground=(.12, .22, .3, .5))])

    # ---- bottom-left: legend card stacked above the scale-bar card
    Wm = ex1 - ex0
    lx, lw_ = 0.018, 0.255
    ly, lh = 0.118, 0.195
    card(ax, lx, 0.035, lw_, 0.07)                       # scale bar card
    bx, by = lx + 0.016, 0.052
    for k, fc in enumerate((INK, PAPER)):
        ax.add_patch(Rectangle((bx + k * 5000 / Wm, by), 5000 / Wm, 0.011, transform=ax.transAxes, fc=fc, ec=INK, lw=.6, zorder=22))
    for k, lbl in enumerate(("0", "5", "10 km")):
        ax.text(bx + k * 5000 / Wm, by + 0.019, lbl, transform=ax.transAxes, ha="left" if k == 2 else "center",
                fontsize=6.8, color=INK, zorder=22, va="bottom")
    card(ax, lx, ly, lw_, lh)                            # legend card
    rows = [ly + lh - 0.027 - i * 0.034 for i in range(5)]
    sw_x, tx = lx + 0.012, lx + 0.1
    ax.plot([sw_x, sw_x + 0.07], [rows[0]] * 2, transform=ax.transAxes, color=PAPER, lw=4, zorder=22, solid_capstyle="round")
    ax.plot([sw_x, sw_x + 0.07], [rows[0]] * 2, transform=ax.transAxes, color=MAROON, lw=1.6, zorder=23, solid_capstyle="round")
    ax.text(tx, rows[0], "Ram Setu path, km", transform=ax.transAxes, va="center", fontsize=7, color=INK, zorder=22)
    ramp_swatch(ax, sw_x, rows[1] - 0.008, 0.07, 0.016, CHAIN_CM(np.linspace(0, 1, 64)))
    ax.text(tx, rows[1], "Shoal band, \u22124 to +3 m", transform=ax.transAxes, va="center", fontsize=7, color=INK, zorder=22)
    ev = np.linspace(-100, 25, 96)
    ramp_swatch(ax, sw_x, rows[2] - 0.008, 0.07, 0.016,
                [sea_color(v) if v < 0 else LAND_CM(np.clip(v / 25, 0, 1)) for v in ev])
    ax.text(tx, rows[2], "Depth / height, \u2212100 to +25 m", transform=ax.transAxes, va="center", fontsize=7, color=INK, zorder=22)
    ax.plot([sw_x, sw_x + 0.07], [rows[3]] * 2, transform=ax.transAxes, color="#24495a", lw=0.8, zorder=22)
    ax.text(tx, rows[3], "Depth contours, 2\u2013100 m", transform=ax.transAxes, va="center", fontsize=7, color=INK, zorder=22)
    ax.plot([sw_x, sw_x + 0.07], [rows[4]] * 2, transform=ax.transAxes, color=INK, lw=1.1, zorder=22)
    ax.text(tx, rows[4], "Coastline", transform=ax.transAxes, va="center", fontsize=7, color=INK, zorder=22)

    if locator is not None:
        locator_inset(ax, locator, ext)

    # ---- title cartouche
    T(Wi / 2, Hi - 0.62, "राम सेतु", fontfamily=DEVA, fontsize=26, color=MAROON, ha="center", va="center")
    T(Wi / 2, Hi - 0.98, "R A M   S E T U   ·   R A M A \u2019 S   B R I D G E   ·   A D A M \u2019 S   B R I D G E",
      fontsize=8.5, color=INK, ha="center", va="center", style="italic")

    # ---- details footer
    import textwrap
    wrap = lambda t, n=54: textwrap.fill(t, n)
    ln = info.get("path_km")
    cols = [
        ("ABOUT THE MAP", "Ram Setu, called Rama\u2019s Bridge in the Ramayana tradition and Adam\u2019s Bridge on sea charts, is a "
         f"chain of shoals and sandbars about {ln:.0f} km long between Pamban (Rameswaram) Island, India, and Mannar Island, "
         "Sri Lanka. This sheet shows the drowned crest of the chain traced from open elevation data, with the sea floor in relief."
         if ln else ""),
        ("DATA & METHOD", f"Land: Copernicus GLO-30 DEM (30 m, EGM2008). Sea: GEBCO 2026 grid (15\u2033, about 450 m). "
         f"Both resampled to {res:g} m. Path: centreline of the band shallower than \u22124 m within "
         f"{corridor_km:g} km, smoothed over 1.5 km. Sea-floor relief hillshaded, vertical exaggeration {bathy_exag:g}\u00d7. "
         "Contours at 2, 5, 10, 20, 50 and 100 m."),
        ("PROJECTION & NOTES", "WGS 84 / UTM zone 44N (EPSG:32644). Graticule every 0.1\u00b0, grid lines every 10 km. "
         + (f"Crest along the path: median {info['crest_med']:+.1f} m, maximum {info['crest_max']:+.1f} m, deepest saddle "
            f"{info['crest_min']:+.1f} m. ".replace("-", "−") if "crest_med" in info else "")
         + "Vertical datums are not harmonised and GEBCO is interpolated, so heights are relative and seabed detail is approximate."),
    ]
    colw = (mapw - 0.5) / 3
    T(lm, foot - 0.2, "", fontsize=1)
    for k, (head, body) in enumerate(cols):
        x = lm + k * (colw + 0.25)
        T(x, foot - 0.28, head, fontsize=7.6, fontweight="bold", color=MAROON, va="center")
        T(x, foot - 0.45, wrap(body, int(colw * 15.2)), fontsize=6.6, color=INK, va="top", linespacing=1.35)
    fig.add_artist(Line2D([lm / Wi, (Wi - lm) / Wi], [(foot - 0.16) / Hi] * 2, color=MAROON, lw=0.8))
    fig.add_artist(Line2D([lm / Wi, (Wi - lm) / Wi], [0.62 / Hi] * 2, color=MAROON, lw=0.5))
    today = datetime.date.today().strftime("%d %B %Y")
    T(Wi / 2, 0.40, f"Cartography & analysis: {author}   ·   {today}", fontsize=8.5, style="italic", color=INK,
      ha="center", va="center")

    # ---- manuscript-style double border + lotus corners
    d1, d2 = 0.24, 0.31
    for dd, lw_b, col in ((d1, 2.4, MAROON), (d2, 0.8, SAFFRON)):
        fig.add_artist(Rectangle((dd, dd), Wi - 2 * dd, Hi - 2 * dd, transform=fig.dpi_scale_trans, fill=False,
                                 ec=col, lw=lw_b, zorder=25))
    for cx, cy in ((d1, d1), (Wi - d1, d1), (d1, Hi - d1), (Wi - d1, Hi - d1)):
        rosette(fig, cx, cy, 0.2)
    for cx in (Wi / 2,):  # small lotus on the footer divider
        rosette(fig, cx, 0.62, 0.075)

    path = Path(path)
    meta = {"Title": "Ram Setu - topo-bathymetric chart", "Author": author}
    fig.savefig(path, dpi=220, facecolor=fig.get_facecolor())                       # PNG (screen)
    fig.savefig(path.with_suffix(".pdf"), dpi=300, facecolor=fig.get_facecolor(), metadata=meta)  # vector text/lines
    fig.savefig(path.with_suffix(".jpg"), dpi=300, facecolor=fig.get_facecolor(),
                pil_kwargs={"quality": 95, "dpi": (300, 300), "subsampling": 0})        # print JPEG
    plt.close(fig)


def ridge_path(z, grid, res, p0, p1, half_w=4000.0, level=-4.0, smooth_m=1500.0):
    """Centreline of the shallow shoal band (z > level) between p0 and p1, as UTM points.
    Cross-axis centroid of (z - level)+ per station, smoothed along the axis."""
    x0, _, _, y1 = grid
    L = np.linalg.norm(p1 - p0)
    u = (p1 - p0) / L
    n = np.array([-u[1], u[0]])
    zs = gaussian_filter(np.nan_to_num(z, nan=-100), 400 / res)
    D, O = np.meshgrid(np.arange(0, L + res, res / 2), np.arange(-half_w, half_w + res / 2, res / 2))
    X, Y = p0[0] + D * u[0] + O * n[0], p0[1] + D * u[1] + O * n[1]
    v = map_coordinates(zs, [(y1 - Y) / res - 0.5, (X - x0) / res - 0.5], order=1, cval=-100)
    wgt = np.clip(v - level, 0, None) ** 1.5
    tot = wgt.sum(axis=0)
    off = np.where(tot > 1e-6, (wgt * O).sum(axis=0) / np.maximum(tot, 1e-6), np.nan)
    d = D[0]
    ok = ~np.isnan(off)
    off = np.interp(d, d[ok], off[ok])
    off = gaussian_filter1d(off, smooth_m / (res / 2), mode="nearest")
    off[0] = off[-1] = 0.0  # pin ends to A and B
    off = np.clip(off, -half_w, half_w)
    return np.c_[p0[0] + d * u[0] + off * n[0], p0[1] + d * u[1] + off * n[1]]


def crest_along_path(z, grid, res, chain, half_w):
    z = np.where(big_land(np.nan_to_num(z, nan=-100), res), np.nan, z)  # ignore Mannar / spit land
    """Max elevation across +-half_w perpendicular to the traced path, at res spacing along it."""
    x0, _, _, y1 = grid
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(chain, axis=0).T))]
    d = np.arange(0, seg[-1], res)
    P = np.c_[np.interp(d, seg, chain[:, 0]), np.interp(d, seg, chain[:, 1])]
    t = np.gradient(gaussian_filter1d(P, 3, axis=0, mode="nearest"), axis=0)
    t /= np.hypot(*t.T)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    O = np.arange(-half_w, half_w + res, res)[:, None]
    X, Y = P[:, 0] + O * nrm[:, 0], P[:, 1] + O * nrm[:, 1]
    v = map_coordinates(np.nan_to_num(z, nan=-9999), [(y1 - Y) / res - 0.5, (X - x0) / res - 0.5], order=1, cval=-9999)
    v[v < -1000] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        crest = np.nanmax(v, axis=0)
    return d, crest


def plot_profile(d, crest, path):
    fig, ax = plt.subplots(figsize=(10, 3.4), constrained_layout=True)
    fig.patch.set_facecolor(PAPER); ax.set_facecolor("#f6ecd2")
    km = d / 1000
    lo = np.nanmin(crest) - 0.4
    ax.fill_between(km, crest, lo, color="#7aa3a6", alpha=.55, lw=0)
    ax.fill_between(km, crest, 0, where=crest >= 0, color="#d6501c", alpha=.75, lw=0, interpolate=True)
    ax.plot(km, crest, color=MAROON, lw=1.5)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlim(0, km[-1]); ax.set_ylim(lo, max(1.0, np.nanmax(crest) + 0.3))
    ax.set_xlabel("Distance along path (km)", fontsize=8, color=MUTED, style="italic")
    ax.set_ylabel("Crest elevation (m)", fontsize=8, color=MUTED, style="italic")
    ax.tick_params(labelsize=7.5, colors=MUTED, length=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MAROON)
    ax.set_title("राम सेतु  ·  Ram Setu", loc="left", fontsize=13, color=MAROON, fontfamily=[DEVA] + SERIF)
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    a = parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tf = Transformer.from_crs("EPSG:4326", CRS, always_xy=True)
    z, grid = load_merged(a, tf)
    p0, p1 = np.array(tf.transform(*a.start)), np.array(tf.transform(*a.end))

    chain = ridge_path(z, grid, a.res, p0, p1)
    np.savetxt(a.out / "ramsetu_path_utm44n.csv", chain, delimiter=",", header="x_m,y_m", comments="", fmt="%.1f")
    loc = load_locator(a.data / a.gebco)
    d, crest = crest_along_path(z, grid, a.res, chain, a.half_w)
    plot_profile(d, crest, a.out / "ramsetu_profile.png")
    np.savetxt(a.out / "ramsetu_crest.csv", np.c_[d, crest], delimiter=",",
               header="distance_m,crest_m", comments="", fmt="%.2f")
    info = dict(path_km=d[-1] / 1000, crest_max=np.nanmax(crest), crest_med=np.nanmedian(crest), crest_min=np.nanmin(crest))
    plot_map(z, grid, a.res, p0, p1, a.out / "ramsetu_map.png", a.map_pad, a.bathy_exag, chain,
             locator=loc, info=info, author=a.author)
    print(f"path {d[-1] / 1000:.1f} km | crest max {np.nanmax(crest):.1f} m, median {np.nanmedian(crest):.1f} m, "
          f"deepest saddle {np.nanmin(crest):.1f} m")


if __name__ == "__main__":
    main()
