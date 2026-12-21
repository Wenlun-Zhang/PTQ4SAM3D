"""Motivation figure of the geometry-preserving reconstruction: where W4A4 quantization
breaks the sparse-structure geometry of SAM 3D Objects.

Three panels per sample, from the FP model and one quantized model (captured with
capture_ss_occupancy.py: the ss_generator latent z [8,16,16,16] and the ss_decoder's
64^3 occupancy logits):

  (a) FP surface (marching cubes of the FP logits) + the boundary tokens (16^3 grid, 4^3 voxels
      each; a token is "boundary" when any of its voxels touches the FP surface band) drawn as
      translucent cubes colored by the normalized token latent error ||z_q - z_fp|| / max.
  (b) FP occupied voxels as solid cubes (exposed faces only), with the quantized model's
      occupancy flips drawn on top as translucent, slightly larger cubes:
      red = occupied -> empty, blue = empty -> occupied (one depth-sorted collection).
  (c) cross-section at a given height: 16x16 token error heat, FP occupied voxels in the FP color,
      flips overlaid translucently, token grid, boundary tokens outlined. Fully vector.

usage:
  python motivation_figure.py --fp fp.npz --quant calib.npz --sample 0056_basket_1 --z 32 \
      --out-dir figures/motivation --name basket_0056 [--panels abc] [--png] [--elev 24 --azim -58]
  --fp / --quant accept several npz files (comma separated); the sample is looked up in all of them.
Environment knobs (all optional): FP_COLOR (#a8c3b0), TOKEN_CMAP (Purples), FLIP_ALPHA_3D (0.38),
FLIP_ALPHA_2D (0.42).
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"]
matplotlib.rcParams["svg.fonttype"] = "none"  # keep text as text in SVG (editable in PowerPoint / Illustrator)
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import cm, colors
from matplotlib.patches import Patch, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from skimage import measure

FP_COLOR = os.environ.get("FP_COLOR", "#a8c3b0")
TOKEN_CMAP = os.environ.get("TOKEN_CMAP", "Purples")
FLIP_ALPHA_3D = float(os.environ.get("FLIP_ALPHA_3D", 0.38))
FLIP_ALPHA_2D = float(os.environ.get("FLIP_ALPHA_2D", 0.42))
RED = (0.84, 0.15, 0.16)
BLUE = (0.12, 0.47, 0.71)
LEGEND = ("Decoded Voxels (FP)", "Occupied to Empty Flip (W4A4)", "Empty to Occupied Flip (W4A4)")
CBAR_LABEL = "Normalized Token Latent Error"
FACE_DIRS = [(0, 0, -1), (0, 0, 1), (0, -1, 0), (0, 1, 0), (1, 0, 0), (-1, 0, 0)]  # order of cube_faces


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------

def load_sample(fp_files: list[str], q_files: list[str], key: str) -> dict:
    """z / occ of the FP and the quantized model for the sample whose id contains `key`."""
    def find(files):
        for f in files:
            a = np.load(f)
            hits = [k for k, s in enumerate(a["ids"]) if key in str(s)]
            if hits:
                return a, hits[0]
        raise SystemExit(f"sample {key!r} not found in {files}")
    fp, i = find(fp_files)
    q, j = find(q_files)
    return {"id": str(fp["ids"][i]), "z_fp": fp["z"][i].astype(np.float32), "occ_fp": fp["occ"][i].astype(np.float32),
            "z_q": q["z"][j].astype(np.float32), "occ_q": q["occ"][j].astype(np.float32)}


def derive(sample: dict) -> dict:
    o, oq = sample["occ_fp"], sample["occ_q"]
    occ, occq = o > 0, oq > 0
    t = torch.from_numpy(occ).float()[None, None]
    band = ((F.max_pool3d(t, 3, 1, 1) > 0) & ~(-F.max_pool3d(-t, 3, 1, 1) > 0))[0, 0].numpy()  # surface +-1 voxel
    tok_band = band.reshape(16, 4, 16, 4, 16, 4).transpose(0, 2, 4, 1, 3, 5).reshape(16, 16, 16, 64).any(-1)
    err = np.sqrt(((sample["z_q"] - sample["z_fp"]) ** 2).sum(0))
    err = err / err.max()
    verts, faces, _, _ = measure.marching_cubes(np.clip(o, -20, 20), level=0.0)
    return {"occ": occ, "occq": occq, "band": band, "tok_band": tok_band, "tok_err": err, "verts": verts, "faces": faces,
            "flip_oe": occ & ~occq, "flip_eo": ~occ & occq}


# ----------------------------------------------------------------------------
# geometry helpers
# ----------------------------------------------------------------------------

def _hex(c: str):
    c = c.lstrip("#")
    return tuple(int(c[k:k + 2], 16) / 255 for k in (0, 2, 4))


def cube_faces(x, y, z, s, off=0.0):
    x, y, z = x - off, y - off, z - off
    p = np.array([[x, y, z], [x + s, y, z], [x + s, y + s, z], [x, y + s, z], [x, y, z + s], [x + s, y, z + s], [x + s, y + s, z + s], [x, y + s, z + s]])
    return [[p[0], p[1], p[2], p[3]], [p[4], p[5], p[6], p[7]], [p[0], p[1], p[5], p[4]], [p[2], p[3], p[7], p[6]], [p[1], p[2], p[6], p[5]], [p[0], p[3], p[7], p[4]]]


def exposed_faces(mask: np.ndarray) -> list:
    """faces of the unit cubes of `mask` not shared with another voxel of `mask`"""
    pad = np.pad(mask, 1)
    polys = []
    for (x, y, z) in np.argwhere(mask):
        for f, (dx, dy, dz) in zip(cube_faces(x, y, z, 1.0), FACE_DIRS):
            if not pad[x + 1 + dx, y + 1 + dy, z + 1 + dz]:
                polys.append(f)
    return polys


def setup_3d(ax, elev, azim):
    ax.set_xlim(0, 64); ax.set_ylim(0, 64); ax.set_zlim(0, 64)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=elev, azim=azim); ax.set_axis_off()


def _colorbar(fig, ax, mappable, **kw):
    cb = fig.colorbar(mappable, ax=ax, **kw)
    cb.set_label(CBAR_LABEL, fontsize=11, fontweight="bold")
    cb.ax.tick_params(labelsize=9)
    for lab in cb.ax.get_yticklabels():
        lab.set_fontweight("bold")
    return cb


# ----------------------------------------------------------------------------
# panels
# ----------------------------------------------------------------------------

def panel_a(fig, ax, d: dict, elev: float, azim: float) -> None:
    norm = colors.Normalize(0, 1); cmap = plt.get_cmap(TOKEN_CMAP)
    setup_3d(ax, elev, azim)
    ax.add_collection3d(Poly3DCollection(d["verts"][d["faces"]], facecolor=_hex(FP_COLOR), edgecolor="none", alpha=0.35))
    polys, cols = [], []
    for (x, y, z) in np.argwhere(d["tok_band"]):
        polys.extend(cube_faces(x * 4, y * 4, z * 4, 4)); cols.extend([cmap(norm(d["tok_err"][x, y, z]))] * 6)
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors="#444444", linewidths=0.12, alpha=0.45))
    sm = cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    _colorbar(fig, ax, sm, shrink=0.55, pad=-0.12, fraction=0.04)


def panel_b(fig, ax, d: dict, elev: float, azim: float) -> None:
    fpc = _hex(FP_COLOR)
    setup_3d(ax, elev, azim)
    polys = exposed_faces(d["occ"]); cols = [(*fpc, 1.0)] * len(polys)
    for arr, col in ((d["flip_oe"], RED), (d["flip_eo"], BLUE)):
        for (x, y, z) in np.argwhere(arr):
            polys.extend(cube_faces(x, y, z, 1.08, off=0.04)); cols.extend([(*col, FLIP_ALPHA_3D)] * 6)
    ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolors="none", zsort="average"))
    ax.legend(handles=[Patch(color=fpc, label=LEGEND[0]), Patch(color=RED, alpha=FLIP_ALPHA_3D + 0.2, label=LEGEND[1]),
                       Patch(color=BLUE, alpha=FLIP_ALPHA_3D + 0.2, label=LEGEND[2])],
              loc="lower left", bbox_to_anchor=(0.0, -0.06), frameon=False, prop={"size": 11, "weight": "bold"})


def panel_c(fig, ax, d: dict, zsel: int) -> None:
    """fully vector: one rectangle per token (heat), per FP voxel, per flipped voxel"""
    norm = colors.Normalize(0, 1); cmap = plt.get_cmap(TOKEN_CMAP); fpc = _hex(FP_COLOR)
    tz = zsel // 4
    for (tx, ty) in np.ndindex(16, 16):
        ax.add_patch(Rectangle((tx * 4, ty * 4), 4, 4, facecolor=cmap(norm(d["tok_err"][tx, ty, tz])), edgecolor="none", alpha=0.9))
    for (x, y) in np.argwhere(d["occ"][:, :, zsel]):
        ax.add_patch(Rectangle((x, y), 1, 1, facecolor=fpc, edgecolor="none"))
    for arr, col in ((d["flip_oe"], RED), (d["flip_eo"], BLUE)):
        for (x, y) in np.argwhere(arr[:, :, zsel]):
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=(*col, FLIP_ALPHA_2D), edgecolor="none"))
    for t in range(17):
        ax.axhline(t * 4, color="white", lw=0.35, alpha=0.8); ax.axvline(t * 4, color="white", lw=0.35, alpha=0.8)
    for (tx, ty) in np.argwhere(d["tok_band"][:, :, tz]):
        ax.add_patch(Rectangle((tx * 4, ty * 4), 4, 4, fill=False, edgecolor="#222222", lw=0.9))
    ax.set_xlim(0, 64); ax.set_ylim(0, 64); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    sm = cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
    _colorbar(fig, ax, sm, shrink=0.8, pad=0.02)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fp", required=True, help="npz file(s) of the FP capture, comma separated")
    ap.add_argument("--quant", required=True, help="npz file(s) of the quantized capture, comma separated")
    ap.add_argument("--sample", required=True, help="substring of the sample id, e.g. 0056_basket_1")
    ap.add_argument("--z", default="mid", help="slice height for (c): integer in [0, 63] or 'mid' (object's mid-height)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", default=None, help="output basename (default: the sample key)")
    ap.add_argument("--panels", default="abc", help="which panels to write, e.g. 'abc' or 'b'")
    ap.add_argument("--combined", action="store_true", help="also write one PNG with the three panels side by side")
    ap.add_argument("--png", action="store_true", help="also write a PNG preview of every panel")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--elev", type=float, default=24); ap.add_argument("--azim", type=float, default=-58)
    a = ap.parse_args()

    sample = load_sample(a.fp.split(","), a.quant.split(","), a.sample)
    d = derive(sample)
    zs = np.where(d["occ"].any((0, 1)))[0]
    zsel = int((zs.min() + zs.max()) // 2) if a.z == "mid" else int(a.z)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    name = a.name or a.sample
    nf, nfb = int((d["flip_oe"] | d["flip_eo"]).sum()), int(((d["flip_oe"] | d["flip_eo"]) & d["band"]).sum())
    print(f"{sample['id']}: boundary tokens {int(d['tok_band'].sum())}/4096, flips {nf} ({100 * nfb / max(nf, 1):.0f} % within 1 voxel of the surface), slice z={zsel}")

    def save(fig, stem):
        fig.savefig(out / f"{stem}.svg", bbox_inches="tight")
        if a.png:
            fig.savefig(out / f"{stem}.png", dpi=a.dpi, bbox_inches="tight")
        plt.close(fig)
        print("  wrote", out / f"{stem}.svg")

    if "a" in a.panels:
        fig = plt.figure(figsize=(6.2, 5.6)); panel_a(fig, fig.add_subplot(111, projection="3d"), d, a.elev, a.azim); save(fig, f"{name}_a_tokens")
    if "b" in a.panels:
        fig = plt.figure(figsize=(5.6, 5.6)); panel_b(fig, fig.add_subplot(111, projection="3d"), d, a.elev, a.azim); save(fig, f"{name}_b_flips")
    if "c" in a.panels:
        fig = plt.figure(figsize=(6.2, 5.6)); panel_c(fig, fig.add_subplot(111), d, zsel); save(fig, f"{name}_c_slice_z{zsel}")
    if a.combined:
        fig = plt.figure(figsize=(16.5, 5.6))
        panel_a(fig, fig.add_subplot(1, 3, 1, projection="3d"), d, a.elev, a.azim)
        panel_b(fig, fig.add_subplot(1, 3, 2, projection="3d"), d, a.elev, a.azim)
        panel_c(fig, fig.add_subplot(1, 3, 3), d, zsel)
        plt.tight_layout(); fig.savefig(out / f"{name}_abc.png", dpi=a.dpi); plt.close(fig); print("  wrote", out / f"{name}_abc.png")


if __name__ == "__main__":
    main()
