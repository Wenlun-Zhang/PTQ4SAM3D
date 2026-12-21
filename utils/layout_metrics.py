import json
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


NUM_POINTS = 50_000
RANDOM_SEED = 0
ADD_S_THRESHOLD = 0.1
ADD_S_NORMALIZATION = "gt_diameter"
IOU_MODE = "camera_aabb"
ICP_MAX_ITER = 20
ICP_TOL = 1e-7
ICP_MAX_POINTS = 10_000


_Z_UP_TO_Y_UP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
GLB_TO_POSE_FRAME = _Z_UP_TO_Y_UP.T
# PyTorch3D camera (x left, y up, z fwd) -> OpenCV/Aria camera (x right, y down, z fwd)
PRED_CAMERA_TO_GT_CAMERA = np.diag([-1.0, -1.0, 1.0])


def glb_to_pose_frame(points: np.ndarray) -> np.ndarray:
    """Map points sampled from an exported glb into the native frame the predicted
    pose applies to (see GLB_TO_POSE_FRAME)."""
    return np.asarray(points, dtype=np.float64) @ GLB_TO_POSE_FRAME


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
    raise RuntimeError(f"Unsupported mesh type for {path}: {type(obj)}")


def sample_surface(mesh: trimesh.Trimesh, n: int, seed: int) -> np.ndarray:
    np.random.seed(seed)
    mesh = mesh.copy()
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces):
        pts, _ = trimesh.sample.sample_surface(mesh, n)
        return np.asarray(pts, dtype=np.float64)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(verts), n, replace=len(verts) < n)
    return verts[idx]


def apply_transform(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    return points @ transform[:3, :3].T + transform[:3, 3]


def quat_wxyz_to_matrix(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    return Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()


def pred_transform_from_summary(summary: dict) -> np.ndarray:
    q = summary["rotation"]["values"][0]
    t = np.asarray(summary["translation"]["values"][0], dtype=np.float64)
    scale = np.asarray(summary["scale"]["values"][0], dtype=np.float64)
    if scale.size == 1:
        scale = np.repeat(scale.item(), 3)
    r = quat_wxyz_to_matrix(q)
    # The official posing (sam3d_objects.data.dataset.tdfy.transforms_3d.
    # compose_transform -> pytorch3d Transform3d.scale(s).rotate(R).translate(t))
    # uses pytorch3d's ROW-vector convention: x = (v * s) @ R + t. apply_transform
    # below computes points @ T[:3,:3].T + T[:3,3], so T[:3,:3] must be
    # (diag(s) @ R).T -- NOT R @ diag(s), which would apply the inverse rotation
    # (verified numerically against Transform3d).
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = (np.diag(scale) @ r).T
    transform[:3, 3] = t
    return transform


def bbox_iou_3d(points_a: np.ndarray, points_b: np.ndarray) -> float:
    amin, amax = points_a.min(axis=0), points_a.max(axis=0)
    bmin, bmax = points_b.min(axis=0), points_b.max(axis=0)
    inter_min = np.maximum(amin, bmin)
    inter_max = np.minimum(amax, bmax)
    inter = np.maximum(inter_max - inter_min, 0.0)
    inter_vol = float(np.prod(inter))
    vol_a = float(np.prod(np.maximum(amax - amin, 0.0)))
    vol_b = float(np.prod(np.maximum(bmax - bmin, 0.0)))
    union = vol_a + vol_b - inter_vol
    return 0.0 if union <= 1e-12 else inter_vol / union


def layout_iou(points_a: np.ndarray, points_b: np.ndarray, mode: str) -> float:
    if mode == "camera_aabb":
        return bbox_iou_3d(points_a, points_b)
    if mode == "independent_unit_cube_aabb":
        return bbox_iou_3d(normalize_unit_cube(points_a), normalize_unit_cube(points_b))
    raise ValueError(f"Unsupported 3D IoU mode: {mode}")


def nearest_mean(a: np.ndarray, b: np.ndarray) -> float:
    tree = cKDTree(b)
    try:
        d, _ = tree.query(a, k=1, workers=-1)
    except TypeError:
        d, _ = tree.query(a, k=1)
    return float(d.mean())


def point_cloud_diameter(points: np.ndarray) -> float:
    """Deterministically approximate max pairwise distance without O(N^2) memory."""
    center = points.mean(axis=0)
    seeds = [
        int(np.argmin(points[:, axis]))
        for axis in range(3)
    ] + [
        int(np.argmax(points[:, axis]))
        for axis in range(3)
    ]
    seeds.append(int(np.argmax(np.linalg.norm(points - center, axis=1))))

    rng = np.random.default_rng(RANDOM_SEED + 2)
    random_count = min(32, len(points))
    seeds.extend(rng.choice(len(points), random_count, replace=False).tolist())

    best = 0.0
    for seed in seeds:
        current = points[seed]
        for _ in range(3):
            distances = np.linalg.norm(points - current, axis=1)
            farthest = int(np.argmax(distances))
            best = max(best, float(distances[farthest]))
            current = points[farthest]
    return best


def max_extent(points: np.ndarray) -> float:
    return float((points.max(axis=0) - points.min(axis=0)).max())


def normalize_unit_cube(points: np.ndarray) -> np.ndarray:
    pmin, pmax = points.min(axis=0), points.max(axis=0)
    center = (pmin + pmax) / 2.0
    scale = max((pmax - pmin).max() / 2.0, 1e-12)
    return (points - center) / scale


def add_s(pred_pts: np.ndarray, gt_pts: np.ndarray, normalization: str) -> float:
    if normalization == "gt_diameter":
        pred_eval, gt_eval = pred_pts, gt_pts
        d = max(point_cloud_diameter(gt_eval), 1e-12)
    elif normalization == "gt_max_extent":
        pred_eval, gt_eval = pred_pts, gt_pts
        d = max(max_extent(gt_eval), 1e-12)
    elif normalization == "independent_unit_cube":
        pred_eval = normalize_unit_cube(pred_pts)
        gt_eval = normalize_unit_cube(gt_pts)
        d = max(point_cloud_diameter(gt_eval), 1e-12)
    elif normalization == "none":
        pred_eval, gt_eval = pred_pts, gt_pts
        d = 1.0
    else:
        raise ValueError(f"Unsupported ADD-S normalization: {normalization}")
    return 0.5 * (nearest_mean(pred_eval, gt_eval) + nearest_mean(gt_eval, pred_eval)) / d


def best_fit_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    aa, bb = a - ca, b - cb
    h = aa.T @ bb
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0:
        vt[-1] *= -1
        r = vt.T @ u.T
    return r


def icp_rotation_error(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    max_points: int = ICP_MAX_POINTS,
) -> float:
    if len(pred_pts) > max_points:
        rng = np.random.default_rng(RANDOM_SEED)
        pred_pts = pred_pts[rng.choice(len(pred_pts), max_points, replace=False)]
    if len(gt_pts) > max_points:
        rng = np.random.default_rng(RANDOM_SEED + 1)
        gt_pts = gt_pts[rng.choice(len(gt_pts), max_points, replace=False)]
    source = pred_pts.copy()
    tree = cKDTree(gt_pts)
    rotation = np.eye(3)
    previous_error = None

    for _ in range(ICP_MAX_ITER):
        try:
            distances, indices = tree.query(source, k=1, workers=-1)
        except TypeError:
            distances, indices = tree.query(source, k=1)
        matched = gt_pts[indices]
        r = best_fit_rotation(source, matched)
        source_center = source.mean(axis=0)
        target_center = matched.mean(axis=0)
        translation = target_center - r @ source_center
        source = source @ r.T + translation
        rotation = r @ rotation

        error = float(distances.mean())
        if previous_error is not None and abs(previous_error - error) < ICP_TOL:
            break
        previous_error = error

    cos = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def find_pred_mesh(pred_dir: Path) -> Path:
    for name in ["glb.glb", "mesh.glb"]:
        path = pred_dir / name
        if path.exists():
            return path
    matches = sorted(pred_dir.glob("*.glb"))
    if not matches:
        raise FileNotFoundError(f"No predicted mesh in {pred_dir}")
    return matches[0]


def validate_predictions(samples: list[dict], exp_root: Path) -> None:
    missing = []
    for sample in samples:
        pred_dir = exp_root / "predictions" / sample["sample_id"]
        ready = (pred_dir / "DONE").exists() and (pred_dir / "output_summary.json").exists()
        try:
            find_pred_mesh(pred_dir)
        except FileNotFoundError:
            ready = False
        if not ready:
            missing.append(sample["sample_id"])
    if missing:
        raise RuntimeError(
            f"Missing predictions for {len(missing)}/{len(samples)} ADT samples; "
            "formal evaluation requires the complete split."
        )


def evaluate_sample(
    sample: dict,
    benchmark_root: Path,
    exp_root: Path,
    num_points: int,
    add_s_normalization: str,
    iou_mode: str,
):
    sid = sample["sample_id"]
    pred_dir = exp_root / "predictions" / sid
    summary = json.load(open(pred_dir / "output_summary.json"))

    pred_mesh = load_mesh(find_pred_mesh(pred_dir))
    gt_mesh = load_mesh(resolve_path(benchmark_root, sample["gt_glb_path"]))

    pred_local = glb_to_pose_frame(sample_surface(pred_mesh, num_points, RANDOM_SEED))
    gt_local = sample_surface(gt_mesh, num_points, RANDOM_SEED + 1)

    pred_t = pred_transform_from_summary(summary)
    gt_t = np.asarray(sample["gt_transform_cam_obj"], dtype=np.float64)
    if gt_t.shape != (4, 4):
        raise ValueError(f"{sid}: gt_transform_cam_obj must be 4x4")


    pred_pts = apply_transform(pred_local, pred_t) @ PRED_CAMERA_TO_GT_CAMERA
    gt_pts = apply_transform(gt_local, gt_t)
    pred_bbox_points = apply_transform(
        glb_to_pose_frame(np.asarray(pred_mesh.vertices, dtype=np.float64)),
        pred_t,
    ) @ PRED_CAMERA_TO_GT_CAMERA
    gt_bbox_points = apply_transform(
        np.asarray(gt_mesh.vertices, dtype=np.float64),
        gt_t,
    )

    add_s_value = add_s(pred_pts, gt_pts, add_s_normalization)
    return {
        "sample_id": sid,
        "layout_3d_iou": layout_iou(pred_bbox_points, gt_bbox_points, iou_mode),
        "layout_icp_rot_deg": icp_rotation_error(pred_pts, gt_pts),
        "layout_add_s": add_s_value,
        "layout_add_s_at_0_1": float(add_s_value < ADD_S_THRESHOLD),
    }


# ----------------------------------------------------------------------------
# SA-3DAO layout: same metrics, ground truth from pose.json
# ----------------------------------------------------------------------------

def sa3dao_gt_transform(pose_path: Path) -> np.ndarray:
    """pose.json RR is the 3x3 object-to-camera linear map (includes the object
    scale), TT the translation: x_cam = v @ RR^T + TT (OpenCV camera frame)."""
    pose = json.load(open(pose_path, "r"))
    linear = np.asarray(pose["RR"], dtype=np.float64)
    translation = np.asarray(pose["TT"], dtype=np.float64)
    if linear.shape != (3, 3) or translation.shape != (3,):
        raise ValueError(f"{pose_path}: RR/TT have unexpected shapes")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = linear
    transform[:3, 3] = translation
    return transform


def evaluate_sample_sa3dao(sample: dict, benchmark_root: Path, exp_root: Path, num_points: int):
    """SA-3DAO layout row (3D IoU / ICP-Rot / ADD-S / ADD-S@0.1) for one sample
    with a pose.json; prediction posing identical to the ADT path."""
    sid = sample["sample_id"]
    pose_path = resolve_path(benchmark_root, sample["pose_path"])
    if not pose_path.exists():
        raise FileNotFoundError(f"{sid}: {pose_path}")
    pred_dir = exp_root / "predictions" / sid
    summary = json.load(open(pred_dir / "output_summary.json", "r"))

    pred_mesh = load_mesh(find_pred_mesh(pred_dir))
    gt_mesh = load_mesh(resolve_path(benchmark_root, sample["gt_glb_path"]))
    pred_local = glb_to_pose_frame(sample_surface(pred_mesh, num_points, RANDOM_SEED))
    gt_local = sample_surface(gt_mesh, num_points, RANDOM_SEED + 1)

    pred_t = pred_transform_from_summary(summary)
    gt_t = sa3dao_gt_transform(pose_path)
    pred_pts = apply_transform(pred_local, pred_t) @ PRED_CAMERA_TO_GT_CAMERA
    gt_pts = apply_transform(gt_local, gt_t)
    pred_bbox_points = apply_transform(
        glb_to_pose_frame(np.asarray(pred_mesh.vertices, dtype=np.float64)), pred_t
    ) @ PRED_CAMERA_TO_GT_CAMERA
    gt_bbox_points = apply_transform(np.asarray(gt_mesh.vertices, dtype=np.float64), gt_t)

    add_s_value = add_s(pred_pts, gt_pts, ADD_S_NORMALIZATION)
    return {
        "sample_id": sid,
        "layout_3d_iou": layout_iou(pred_bbox_points, gt_bbox_points, IOU_MODE),
        "layout_icp_rot_deg": icp_rotation_error(pred_pts, gt_pts),
        "layout_add_s": add_s_value,
        "layout_add_s_at_0_1": float(add_s_value < ADD_S_THRESHOLD),
    }
