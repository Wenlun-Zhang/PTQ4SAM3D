"""Render ONE predicted mesh (a `predictions/<sample_id>` directory of any run, or a glb file)
into ONE image: the mesh in its canonical frame, normalised to the unit cube, drawn with the
glb's own vertex colours from a fixed camera. Nothing from the dataset is needed.

usage:
  CUDA_VISIBLE_DEVICES=0 python ./visualization/render_prediction.py \\
      <OUTPUT_ROOT>/predictions/sample_0059_sa3dao_0060_crate_1 --out crate.png
  # several views side by side, bigger tiles:
  CUDA_VISIBLE_DEVICES=0 python ./visualization/render_prediction.py <pred_dir_or_glb> --view front34,side,top --tile 600 --out x.png

Views: front34 (default), front, side, back34, top. The frame is the glb's (y up), the same for
every run, so images of different runs for one sample are directly comparable. pyrender + EGL
(PYOPENGL_PLATFORM=egl is set below; CUDA_VISIBLE_DEVICES picks the GPU used for rasterisation).
Nothing here touches solver/ or quantization/.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
if str(Path(__file__).resolve().parents[2]) not in sys.path:  # the directory that contains the ptq4sam3d package
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402
import pyrender  # noqa: E402
import trimesh  # noqa: E402
from PIL import Image  # noqa: E402

from ptq4sam3d.utils import layout_metrics as LAY  # noqa: E402

BG = np.array([248, 248, 246], dtype=np.uint8)
VIEWS = {"front34": np.array([1.5, 1.05, 2.1]), "front": np.array([0.0, 0.6, 3.0]), "side": np.array([3.0, 0.8, 0.0]),
         "back34": np.array([-1.5, 1.05, -2.1]), "top": np.array([0.3, 3.0, 0.3])}


def look_at(eye, target=np.zeros(3), up=np.array([0, 1.0, 0])):
    f = target - eye; f /= np.linalg.norm(f)
    s = np.cross(f, up); s /= np.linalg.norm(s)
    u = np.cross(s, f)
    pose = np.eye(4); pose[:3, 0] = s; pose[:3, 1] = u; pose[:3, 2] = -f; pose[:3, 3] = eye
    return pose


def pyr_mesh(mesh: trimesh.Trimesh, verts: np.ndarray) -> pyrender.Mesh:
    m = trimesh.Trimesh(vertices=verts, faces=mesh.faces, process=False)
    if mesh.visual.kind == "vertex" and mesh.visual.vertex_colors is not None:
        m.visual.vertex_colors = np.asarray(mesh.visual.vertex_colors)[:, :4]
    else:
        m.visual.vertex_colors = np.tile(np.array([170, 170, 175, 255], np.uint8), (len(verts), 1))
    return pyrender.Mesh.from_trimesh(m, smooth=False)


def render_shape(mesh: trimesh.Trimesh, renderer: pyrender.OffscreenRenderer, view: str) -> np.ndarray:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    pmin, pmax = verts.min(0), verts.max(0)
    verts = (verts - (pmin + pmax) / 2) / ((pmax - pmin).max() / 2)  # unit cube, like the shape metrics
    scene = pyrender.Scene(bg_color=np.append(BG / 255.0, 1.0), ambient_light=np.array([0.35, 0.35, 0.35]))
    scene.add(pyr_mesh(mesh, verts))
    pose = look_at(VIEWS[view] / np.linalg.norm(VIEWS[view]) * 3.4)
    scene.add(pyrender.PerspectiveCamera(yfov=0.72, znear=0.1, zfar=20), pose=pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.0), pose=pose)
    scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.5), pose=look_at(np.array([-2.0, 3.0, 1.0])))
    color, _ = renderer.render(scene)
    return color


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pred", type=Path, help="predictions/<sample_id> directory (its glb is found like the evaluator does) or a .glb file")
    ap.add_argument("--out", type=Path, required=True, help="output image (png / jpg)")
    ap.add_argument("--view", default="front34", help="comma list of " + "|".join(VIEWS))
    ap.add_argument("--tile", type=int, default=512, help="image size per view in px")
    args = ap.parse_args()

    glb = args.pred if args.pred.is_file() else LAY.find_pred_mesh(args.pred)
    mesh = LAY.load_mesh(glb)
    views = [v.strip() for v in args.view.split(",") if v.strip()]
    for v in views:
        if v not in VIEWS:
            raise SystemExit(f"unknown view {v}; choose from {', '.join(VIEWS)}")
    renderer = pyrender.OffscreenRenderer(args.tile, args.tile)
    gap = 6
    canvas = Image.new("RGB", (len(views) * args.tile + (len(views) - 1) * gap, args.tile), tuple(int(x) for x in BG))
    for i, v in enumerate(views):
        canvas.paste(Image.fromarray(render_shape(mesh, renderer, v)), (i * (args.tile + gap), 0))
    renderer.delete()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"{glb} ({len(mesh.vertices)} vertices) -> {args.out} [{', '.join(views)}]")


if __name__ == "__main__":
    main()
