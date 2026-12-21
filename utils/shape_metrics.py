import json
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


# Fixed evaluation settings chosen to match the SAM 3D paper, Appendix D.3.1,
# as closely as possible with the released code and public SA-3DAO data.
NUM_POINTS = 1_000_000
NORMALIZATION = "unit_cube"
CHAMFER_REDUCTION = "mean"
RANDOM_SEED = 0
F1_THRESHOLD = 0.01
VOXEL_RESOLUTION = 64
ICP_MAX_ITER = 200
ICP_TOL = 1e-9
ICP_MULTISTART = True
ICP_SEARCH_POINTS = 20_000
ICP_REFINE_ITER = 100
ICP_REFINE_POINTS = 200_000
EMD_POINTS = 2048


def resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_mesh(path: Path) -> trimesh.Trimesh:
    obj = trimesh.load(path, force="scene")
    if isinstance(obj, trimesh.Trimesh):
        return obj
    if isinstance(obj, trimesh.Scene):
        mesh = obj.to_geometry()
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0:
            raise RuntimeError(f"No mesh geometry in {path}")
        return mesh
    raise RuntimeError(f"Unsupported geometry from {path}: {type(obj)}")


def sample_surface_points(mesh: trimesh.Trimesh, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    mesh = mesh.copy()
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) > 0:
        pts, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    else:
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        idx = rng.choice(len(verts), size=n, replace=len(verts) < n)
        pts = verts[idx]
    pts = np.asarray(pts, dtype=np.float64)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) == 0:
        raise RuntimeError("No finite sampled points")
    return pts


def normalize_points(points: np.ndarray, mode: str = NORMALIZATION) -> np.ndarray:
    pmin = points.min(axis=0)
    pmax = points.max(axis=0)
    center = (pmin + pmax) / 2.0
    if mode == "unit_cube":
        scale = (pmax - pmin).max() / 2.0
    elif mode == "diag":
        scale = np.linalg.norm(pmax - pmin)
    elif mode == "diag_half":
        scale = np.linalg.norm(pmax - pmin) / 2.0
    elif mode == "max_extent":
        scale = (pmax - pmin).max() / 2.0
    else:
        raise ValueError(f"Unsupported normalization: {mode}")
    if scale < 1e-12:
        raise RuntimeError("Degenerate point cloud")
    return (points - center) / scale


def nearest_distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    tree = cKDTree(b)
    try:
        d, _ = tree.query(a, k=1, workers=-1)
    except TypeError:
        d, _ = tree.query(a, k=1)
    return d


def best_fit_transform(a: np.ndarray, b: np.ndarray):
    ca = a.mean(axis=0)
    cb = b.mean(axis=0)
    aa = a - ca
    bb = b - cb
    h = aa.T @ bb
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    t = cb - r @ ca
    return r, t


def icp(source: np.ndarray, target: np.ndarray, max_iter: int = ICP_MAX_ITER, tol: float = ICP_TOL):
    src = source.copy()
    r_total = np.eye(3)
    prev = None
    tree = cKDTree(target)

    for _ in range(max_iter):
        try:
            d, idx = tree.query(src, k=1, workers=-1)
        except TypeError:
            d, idx = tree.query(src, k=1)
        matched = target[idx]
        r, t = best_fit_transform(src, matched)
        src = src @ r.T + t
        r_total = r @ r_total
        err = float(d.mean())
        if prev is not None and abs(prev - err) < tol:
            break
        prev = err

    return src, r_total, float(prev if prev is not None else 0.0)


def _icp_initialisations(source: np.ndarray, target: np.ndarray) -> list[np.ndarray]:
    """24 proper rotations of the cube group plus 4 PCA-axis alignments (principal
    axes of source mapped onto those of target, all proper sign combinations)."""
    from scipy.spatial.transform import Rotation

    inits = list(Rotation.create_group("O").as_matrix())

    def axes(points):
        centered = points - points.mean(axis=0)
        _, vectors = np.linalg.eigh(centered.T @ centered)
        return vectors[:, ::-1]

    a, b = axes(source), axes(target)
    for sx, sy in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)]:
        ap = a @ np.diag([sx, sy, 1.0])
        if np.linalg.det(ap) < 0:
            ap[:, 2] *= -1
        r = b @ ap.T
        if np.linalg.det(r) < 0:
            r = b @ (ap * np.array([1.0, 1.0, -1.0])).T
        inits.append(r)
    return inits


def multistart_icp(
    source: np.ndarray,
    target: np.ndarray,
    max_iter: int = ICP_MAX_ITER,
    tol: float = ICP_TOL,
    search_points: int = ICP_SEARCH_POINTS,
    refine_iter: int = ICP_REFINE_ITER,
    seed: int = RANDOM_SEED,
    refine_points: int | None = ICP_REFINE_POINTS,
):
    """Rigid ICP from several initial rotations (see _icp_initialisations), run on
    random `search_points` subsets; the start with the lowest bidirectional Chamfer
    is then refined on random `refine_points` subsets (full clouds if None) and the
    refined rigid transform is applied to the full source. Returns (aligned_source,
    R_total, final_err, info) where info records the chosen start and its angle
    from identity."""
    rng = np.random.default_rng(seed + 10)
    src_s = source[rng.choice(len(source), min(search_points, len(source)), replace=False)]
    tgt_s = target[rng.choice(len(target), min(search_points, len(target)), replace=False)]
    tgt_s_tree = cKDTree(tgt_s)
    inits = _icp_initialisations(src_s, tgt_s)
    best = None
    for index, r0 in enumerate(inits):
        aligned, r_icp, _ = icp(src_s @ r0.T, tgt_s, max_iter, tol)
        try:
            d_fwd = tgt_s_tree.query(aligned, k=1, workers=-1)[0]
        except TypeError:
            d_fwd = tgt_s_tree.query(aligned, k=1)[0]
        cd = float(d_fwd.mean() + nearest_distances(tgt_s, aligned).mean())
        if best is None or cd < best[0]:
            best = (cd, index, r_icp @ r0)
    _, index, r_start = best
    # translation is re-estimated by the refinement (ICP's first step)
    if refine_points and refine_points < max(len(source), len(target)):
        rng_r = np.random.default_rng(seed + 11)
        src_r = source[rng_r.choice(len(source), min(refine_points, len(source)), replace=False)]
        tgt_r = target[rng_r.choice(len(target), min(refine_points, len(target)), replace=False)]
    else:
        src_r, tgt_r = source, target
    src_r0 = src_r @ r_start.T
    aligned_r, r_refine, err = icp(src_r0, tgt_r, refine_iter, tol)
    # icp() composes x -> x @ R.T + t at every step; recover the total translation
    t_total = aligned_r.mean(axis=0) - (src_r0 @ r_refine.T).mean(axis=0)
    r_total = r_refine @ r_start
    aligned = source @ r_total.T + t_total
    info = {"icp_start_index": index, "icp_start_angle_deg": rotation_angle_deg(inits[index]), "icp_search_chamfer": best[0]}
    return aligned, r_total, err, info


def rotation_angle_deg(r: np.ndarray) -> float:
    c = (np.trace(r) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def fscore(pred: np.ndarray, gt: np.ndarray, threshold: float = F1_THRESHOLD):
    d_pg = nearest_distances(pred, gt)
    d_gp = nearest_distances(gt, pred)
    precision = float((d_pg < threshold).mean())
    recall = float((d_gp < threshold).mean())
    f = 0.0 if precision + recall <= 1e-12 else 2 * precision * recall / (precision + recall)
    return f, precision, recall


def chamfer(pred: np.ndarray, gt: np.ndarray, reduction: str) -> float:
    cd_sum = float(nearest_distances(pred, gt).mean() + nearest_distances(gt, pred).mean())
    if reduction == "sum":
        return cd_sum
    if reduction == "mean":
        return 0.5 * cd_sum
    raise ValueError(f"Unsupported Chamfer reduction: {reduction}")


def emd(pred: np.ndarray, gt: np.ndarray) -> float:
    if len(pred) != len(gt):
        raise ValueError("EMD requires equal-sized point sets")
    cost = np.linalg.norm(pred[:, None, :] - gt[None, :, :], axis=-1)
    row_ind, col_ind = linear_sum_assignment(cost)
    return float(cost[row_ind, col_ind].mean())


def voxel_iou(points_a: np.ndarray, points_b: np.ndarray, resolution: int = VOXEL_RESOLUTION):
    def vox(points):
        idx = np.floor((np.clip(points, -1.0, 1.0) + 1.0) * (resolution - 1) / 2.0).astype(np.int16)
        return set(map(tuple, idx))

    va = vox(points_a)
    vb = vox(points_b)
    union = len(va | vb)
    return 0.0 if union == 0 else float(len(va & vb) / union)


def find_pred_glb(pred_dir: Path) -> Path:
    for name in ["glb.glb", "mesh.glb"]:
        p = pred_dir / name
        if p.exists():
            return p
    xs = sorted(pred_dir.glob("*.glb"))
    if not xs:
        raise FileNotFoundError(f"No prediction GLB in {pred_dir}")
    return xs[0]


def validate_predictions(samples: list[dict], exp_root: Path) -> None:
    missing = []
    for sample in samples:
        pred_dir = exp_root / "predictions" / sample["sample_id"]
        try:
            find_pred_glb(pred_dir)
        except FileNotFoundError:
            missing.append(sample["sample_id"])
    if missing:
        raise RuntimeError(
            f"Missing predictions for {len(missing)}/{len(samples)} SA3DAO samples; "
            "formal evaluation requires the complete split."
        )


def evaluate_sample(sample, benchmark_root: Path, exp_root: Path, args):
    sid = sample["sample_id"]
    pred_dir = exp_root / "predictions" / sid
    if not pred_dir.exists():
        raise FileNotFoundError(f"Missing prediction directory in {pred_dir}")

    pred_mesh = load_mesh(find_pred_glb(pred_dir))
    gt_mesh = load_mesh(resolve_path(benchmark_root, sample["gt_glb_path"]))

    pred_pts = sample_surface_points(pred_mesh, args.num_points, args.seed)
    gt_pts = sample_surface_points(gt_mesh, args.num_points, args.seed + 1)

    pred_norm = normalize_points(pred_pts, args.normalization)
    gt_norm = normalize_points(gt_pts, args.normalization)
    icp_info = {}
    if getattr(args, "icp_multistart", ICP_MULTISTART):
        pred_aligned, r_icp, icp_err, icp_info = multistart_icp(
            pred_norm, gt_norm, args.icp_max_iter, args.icp_tol,
            getattr(args, "icp_search_points", ICP_SEARCH_POINTS),
            getattr(args, "icp_refine_iter", ICP_REFINE_ITER), args.seed,
            getattr(args, "icp_refine_points", ICP_REFINE_POINTS),
        )
    else:
        pred_aligned, r_icp, icp_err = icp(pred_norm, gt_norm, args.icp_max_iter, args.icp_tol)

    pred_rng = np.random.default_rng(args.seed + 2)
    gt_rng = np.random.default_rng(args.seed + 3)
    pred_emd_aligned = pred_aligned[
        pred_rng.choice(len(pred_aligned), args.emd_points, replace=False)
    ]
    gt_emd_norm = gt_norm[
        gt_rng.choice(len(gt_norm), args.emd_points, replace=False)
    ]

    return {
        "sample_id": sid,
        "shape_fscore_0_01": fscore(pred_aligned, gt_norm, args.f1_threshold)[0],
        "shape_viou_64": voxel_iou(pred_aligned, gt_norm, args.voxel_resolution),
        "shape_chamfer": chamfer(pred_aligned, gt_norm, args.chamfer_reduction),
        "shape_emd": emd(pred_emd_aligned, gt_emd_norm),
        "shape_icp_rot_deg": rotation_angle_deg(r_icp),
        "shape_icp_error": icp_err,
        **icp_info,
    }


def default_settings():
    """Protocol constants of this module as the settings object evaluate_sample expects."""
    from types import SimpleNamespace

    return SimpleNamespace(
        num_points=NUM_POINTS,
        emd_points=EMD_POINTS,
        normalization=NORMALIZATION,
        chamfer_reduction=CHAMFER_REDUCTION,
        seed=RANDOM_SEED,
        icp_max_iter=ICP_MAX_ITER,
        icp_tol=ICP_TOL,
        icp_multistart=ICP_MULTISTART,
        icp_search_points=ICP_SEARCH_POINTS,
        icp_refine_iter=ICP_REFINE_ITER,
        icp_refine_points=ICP_REFINE_POINTS,
        f1_threshold=F1_THRESHOLD,
        voxel_resolution=VOXEL_RESOLUTION,
    )
