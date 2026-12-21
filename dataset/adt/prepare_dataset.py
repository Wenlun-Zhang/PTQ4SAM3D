"""Build the ADT layout benchmark (40 frames, paper Table 3 setting) from the
official Aria Digital Twin release.

    python ptq4sam3d/dataset/adt/prepare_dataset.py \
        --sequence_cdn <ADT_download_urls.json> \
        --object_cdn <DTC_objects_ADT_download_urls.json> \
        --out_dir <DATA_ROOT>/adt

Inputs are the two link files obtained from the ADT download page
(https://www.projectaria.com/datasets/adt/): ``ADT_download_urls.json`` lists
the sequences, ``DTC_objects_ADT_download_urls.json`` the object meshes. The
links in them expire after a few days; request fresh ones if a download
returns 403.

The frame selection is fixed and shipped with the repository
(``selection_layout40.json`` next to this script, built once from the 2D
bounding-box ground truth of all 236 sequences by ``build_selection.py``:
RGB stream 214-1, rigid objects of the DTC library, visibility >= 0.7, box
area >= 1000 px, one frame per sequence, 26 objects per frame -> 40 test
frames / 1040 instances; the paper uses 40 frames / 1027 instances with
undisclosed ids) plus 2 further frames from 2 other sequences
(``calibration_frames``) that form the calibration pool for post-training
quantization, so calibration shares neither a frame nor a sequence with the
test split. Only these 42 sequences and the object meshes they contain are
downloaded (main_vrs + main_groundtruth + segmentation + depth, about 390 GB
in total, of which depth is about 280 GB).

Steps (each is skipped when its outputs already exist, so the script can be
re-run after an interrupted download):

  1. download the 42 sequences with ``aria_dataset_downloader`` (projectaria_tools)
  2. download the object meshes they need (sha1-verified)
  3. extract each frame: RGB image, per-object mask, per-pixel point map,
     object-to-camera ground-truth pose
  4. write the manifests

Frames are rotated 90 degrees clockwise to upright (Aria RGB frames are
stored sideways); the point map and the GT poses are expressed in the rotated
camera frame (OpenCV convention: x right, y down, z forward), so image, point
map and pose stay mutually consistent and evaluators need no un-rotation. The
point map is ``ray * depth`` with Aria's z=1 unprojection rays, i.e. the
stored ADT depth is z-depth (verified against the posed GT meshes).

Resulting layout:

    <out_dir>/
        raw/sequences/<sequence>/{video.vrs, segmentations.vrs, depth_images.vrs, ...}
        raw/object_library/<prototype>/3d-asset.glb
        benchmark_layout40/
            images/<sequence>__<timestamp_ns>.png
            masks/<sequence>__<timestamp_ns>__<object_uid>.png
            pointmaps/<sequence>__<timestamp_ns>.npy        (H x W x 3 float32, NaN = invalid)
            manifests/manifest.json                        test split (40 frames, 1040 instances)
            manifests/calibration.json                     calibration pool (2 frames)
            manifests/stats.json

All manifest paths are relative to benchmark_layout40/. Pass <out_dir> to the
solver as --data_root. Requires projectaria_tools (pip install projectaria-tools),
numpy, Pillow, scipy.
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from bisect import bisect_left
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


HERE = Path(__file__).resolve().parent
DEFAULT_SELECTION = HERE / "selection_layout40.json"
BENCHMARK_DIRNAME = "benchmark_layout40"
SEQUENCE_DATA_TYPES = ["main_vrs", "main_groundtruth", "segmentation", "depth"]
# 90 deg clockwise image rotation (np.rot90 k=-1): new camera axes in terms of
# the old ones are x' = -y, y' = x, z' = z
UPRIGHT_ROTATION = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
EXPECTED = {"num_test_frames": 40, "num_test": 1040, "num_calibration_frames": 2}


# ----------------------------------------------------------------------------
# download
# ----------------------------------------------------------------------------

def download_sequences(sequence_cdn: Path, sequences_dir: Path, sequence_names: list[str]) -> None:
    """Fetch the selected sequences with projectaria_tools' downloader (it keeps
    a per-sequence status file and skips data types already downloaded)."""
    # the downloader addresses data types by their index in its own group list
    from projectaria_tools.tools.dataset_downloader.dataset_downloader_utils import load_data_groups_from_cdn

    groups = [g for g in load_data_groups_from_cdn(str(sequence_cdn)) if g != "mps_slam_summary"]
    indices = [str(groups.index(name)) for name in SEQUENCE_DATA_TYPES]
    exe = shutil.which("aria_dataset_downloader")
    command = (
        [exe] if exe else [sys.executable, "-m", "projectaria_tools.tools.dataset_downloader.dataset_downloader_main"]
    )
    command += ["-c", str(sequence_cdn), "-o", str(sequences_dir), "-l", *sequence_names, "-d", *indices]
    print("[DOWNLOAD]", " ".join(command[:7]), "...", flush=True)
    sequences_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)


def sha1_of(path: Path) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_objects(object_cdn: Path, library_dir: Path, prototypes: list[str]) -> None:
    """Fetch 3d-asset.glb (+ license, metadata) of every selected object
    prototype; existing files are kept when their sha1 matches."""
    with open(object_cdn, "r") as file:
        objects = json.load(file)["releases"]["ADT"]["objects"]
    missing = [p for p in prototypes if p not in objects]
    if missing:
        raise KeyError(f"prototypes not in {object_cdn}: {missing}")
    for index, prototype in enumerate(prototypes, 1):
        target_dir = library_dir / prototype
        target_dir.mkdir(parents=True, exist_ok=True)
        for key, entry in objects[prototype].items():
            local_name = entry["filename"].split(f"_{prototype}_", 1)[-1]  # ADT_1_1_<proto>_3d-asset.glb -> 3d-asset.glb
            target = target_dir / local_name
            if target.exists() and target.stat().st_size == entry["file_size_bytes"] and sha1_of(target) == entry["sha1sum"]:
                continue
            print(f"[DOWNLOAD] object {index}/{len(prototypes)} {prototype}/{local_name}", flush=True)
            tmp = target.with_suffix(target.suffix + ".part")
            try:
                with urllib.request.urlopen(entry["download_url"]) as response, open(tmp, "wb") as out:
                    shutil.copyfileobj(response, out)
            except Exception as error:  # noqa: BLE001
                tmp.unlink(missing_ok=True)
                raise RuntimeError(
                    f"download of {prototype}/{local_name} failed ({error}); if the error is 403 the links in "
                    f"{object_cdn.name} have expired -- request a fresh file from the ADT download page"
                ) from error
            if sha1_of(tmp) != entry["sha1sum"]:
                tmp.unlink()
                raise RuntimeError(f"sha1 mismatch for {prototype}/{local_name}")
            tmp.replace(target)


# ----------------------------------------------------------------------------
# ground truth
# ----------------------------------------------------------------------------

def transform_from_t_q(t_xyz, q_wxyz) -> np.ndarray:
    out = np.eye(4, dtype=np.float64)
    qw, qx, qy, qz = q_wxyz
    out[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
    out[:3, 3] = np.asarray(t_xyz, dtype=np.float64)
    return out


def load_scene_object_transforms(sequence_dir: Path, timestamp_ns: int) -> dict[str, np.ndarray]:
    """T_scene_object per object uid at the record nearest to timestamp_ns
    (static objects have a single record with timestamp -1)."""
    rows: dict[str, list] = {}
    with open(sequence_dir / "scene_objects.csv", "r") as file:
        for row in csv.DictReader(file):
            rows.setdefault(row["object_uid"], []).append((
                int(row["timestamp[ns]"]),
                transform_from_t_q(
                    [float(row["t_wo_x[m]"]), float(row["t_wo_y[m]"]), float(row["t_wo_z[m]"])],
                    [float(row["q_wo_w"]), float(row["q_wo_x"]), float(row["q_wo_y"]), float(row["q_wo_z"])],
                ),
            ))
    transforms = {}
    for uid, candidates in rows.items():
        dynamic = [item for item in candidates if item[0] >= 0]
        pool = dynamic if dynamic else candidates
        transforms[uid] = min(pool, key=lambda item: abs(item[0] - timestamp_ns))[1]
    return transforms


def load_device_trajectory(sequence_dir: Path):
    rows = []
    with open(sequence_dir / "aria_trajectory.csv", "r") as file:
        for row in csv.DictReader(file):
            rows.append((
                int(row["tracking_timestamp_us"]) * 1000,
                transform_from_t_q(
                    [float(row["tx_world_device"]), float(row["ty_world_device"]), float(row["tz_world_device"])],
                    [float(row["qw_world_device"]), float(row["qx_world_device"]), float(row["qy_world_device"]), float(row["qz_world_device"])],
                ),
            ))
    rows.sort(key=lambda item: item[0])
    return rows


def nearest_transform(rows, timestamp_ns: int):
    timestamps = [item[0] for item in rows]
    index = bisect_left(timestamps, timestamp_ns)
    candidates = [rows[i] for i in (index, index - 1) if 0 <= i < len(rows)]
    best_ts, best_t = min(candidates, key=lambda item: abs(item[0] - timestamp_ns))
    return best_t, abs(best_ts - timestamp_ns)


# ----------------------------------------------------------------------------
# frame extraction (runs inside worker processes; one provider per sequence)
# ----------------------------------------------------------------------------

def build_provider(sequence_dir: Path):
    from projectaria_tools.projects.adt import AriaDigitalTwinDataPathsProvider, AriaDigitalTwinDataProvider

    provider = AriaDigitalTwinDataProvider(AriaDigitalTwinDataPathsProvider(str(sequence_dir)).get_datapaths())
    missing = [
        name for name, ok in [
            ("video.vrs", provider.has_aria_data()),
            ("segmentations.vrs", provider.has_segmentation_images()),
            ("depth_images.vrs", provider.has_depth_images()),
        ] if not ok
    ]
    if missing:
        raise FileNotFoundError(f"{sequence_dir.name}: missing {', '.join(missing)}")
    return provider


def make_ray_map(height: int, width: int, calibration) -> np.ndarray:
    """Unprojection ray (z = 1) of every pixel; NaN where the camera model
    has no valid ray."""
    rays = np.full((height, width, 3), np.nan, dtype=np.float32)
    for y in range(height):
        for x in range(width):
            ray = np.asarray(calibration.unproject_no_checks([float(x), float(y)]), dtype=np.float64)
            if ray.shape == (3,) and np.all(np.isfinite(ray)):
                rays[y, x] = ray
    return rays


def upright_image(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(array, k=-1))


def upright_pointmap(pointmap: np.ndarray) -> np.ndarray:
    rotated = upright_image(pointmap)
    return np.ascontiguousarray(rotated @ UPRIGHT_ROTATION.T.astype(np.float32))


def upright_bbox(bbox_xyxy, height: int):
    x0, y0, x1, y1 = bbox_xyxy
    return [height - 1 - y1, x0, height - 1 - y0, x1]


def extract_sequence(task: dict) -> dict:
    """Export every selected frame of one sequence. Returns the manifest rows
    (or the error) for the sequence."""
    from projectaria_tools.core.stream_id import StreamId

    sequence_dir = Path(task["sequence_dir"])
    benchmark_root = Path(task["benchmark_root"])
    library_dir = Path(task["library_dir"])
    frames = task["frames"]
    try:
        provider = build_provider(sequence_dir)
        trajectory = load_device_trajectory(sequence_dir)
        rays_cache = {}
        rows = []
        for frame in frames:
            stream_id = StreamId(frame["stream_id"])
            timestamp_ns = int(frame["timestamp_ns"])
            frame_id = f"{sequence_dir.name}__{timestamp_ns}"
            image = provider.get_aria_image_by_timestamp_ns(timestamp_ns, stream_id).data().to_numpy_array()
            segmentation = provider.get_segmentation_image_by_timestamp_ns(timestamp_ns, stream_id).data().to_numpy_array()
            depth = provider.get_depth_image_by_timestamp_ns(timestamp_ns, stream_id).data().to_numpy_array()
            if frame["stream_id"] not in rays_cache:
                calibration = provider.get_aria_camera_calibration(stream_id)
                rays_cache[frame["stream_id"]] = make_ray_map(depth.shape[0], depth.shape[1], calibration)
            rays = rays_cache[frame["stream_id"]]

            # camera <- scene at this frame
            t_device_camera = np.asarray(provider.get_aria_transform_device_camera(stream_id).to_matrix(), dtype=np.float64)
            t_scene_device, dt_ns = nearest_transform(trajectory, timestamp_ns)
            t_camera_scene = np.linalg.inv(t_device_camera) @ np.linalg.inv(t_scene_device)
            upright = np.eye(4)
            upright[:3, :3] = UPRIGHT_ROTATION
            t_upcam_scene = upright @ t_camera_scene
            object_transforms = load_scene_object_transforms(sequence_dir, timestamp_ns)

            # frame-level files
            valid = (depth > 0) & np.isfinite(rays).all(axis=2)
            pointmap = np.full(rays.shape, np.nan, dtype=np.float32)
            pointmap[valid] = rays[valid] * (depth[valid].astype(np.float32) / 1000.0)[:, None]
            pointmap = upright_pointmap(pointmap)
            image_rel = Path("images") / f"{frame_id}.png"
            pointmap_rel = Path("pointmaps") / f"{frame_id}.npy"
            Image.fromarray(upright_image(image)).save(benchmark_root / image_rel)
            np.save(benchmark_root / pointmap_rel, pointmap)
            height, width = pointmap.shape[:2]

            for obj in frame["objects"]:
                uid = str(obj["object_uid"])
                prototype = obj["prototype_name"]
                mesh = library_dir / prototype / "3d-asset.glb"
                if not mesh.exists():
                    raise FileNotFoundError(f"missing object mesh {mesh}")
                mask = upright_image(segmentation == int(uid))
                if not mask.any():
                    raise RuntimeError(f"{frame_id}__{uid}: empty segmentation mask")
                mask_rel = Path("masks") / f"{frame_id}__{uid}.png"
                Image.fromarray(mask.astype(np.uint8) * 255).save(benchmark_root / mask_rel)
                rows.append({
                    "sample_id": f"{frame_id}__{uid}",
                    "object_uid": uid,
                    "prototype": prototype,
                    "category": obj.get("category"),
                    "rgb_path": image_rel.as_posix(),
                    "mask_path": mask_rel.as_posix(),
                    "pointmap_path": pointmap_rel.as_posix(),
                    "gt_glb_path": Path(os.path.relpath(mesh, benchmark_root)).as_posix(),
                    "gt_transform_cam_obj": (t_upcam_scene @ object_transforms[uid]).tolist(),
                    "image_size": [height, width],
                    "bbox_xyxy": upright_bbox(obj["bbox_xyxy"], depth.shape[0]),
                    "visibility_ratio": obj.get("visibility_ratio"),
                    "source_sequence": sequence_dir.name,
                    "source_timestamp_ns": timestamp_ns,
                    "stream_id": frame["stream_id"],
                    "aria_pose_nearest_dt_ns": int(dt_ns),
                })
            print(f"[OK] {frame_id}: {len(frame['objects'])} objects", flush=True)
        return {"sequence": sequence_dir.name, "rows": rows}
    except Exception as error:  # noqa: BLE001 - reported per sequence
        return {"sequence": sequence_dir.name, "error": repr(error), "rows": []}


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequence_cdn", required=True, help="ADT_download_urls.json from the ADT download page.")
    parser.add_argument("--object_cdn", required=True, help="DTC_objects_ADT_download_urls.json from the ADT download page.")
    parser.add_argument("--out_dir", required=True, help="Dataset directory to create; pass it to the solver as --data_root.")
    parser.add_argument("--selection", default=str(DEFAULT_SELECTION), help="Frame selection file (default: the one shipped with the repository).")
    parser.add_argument("--skip_download", action="store_true", help="Use already downloaded raw data under <out_dir>/raw.")
    parser.add_argument("--workers", type=int, default=4, help="Sequences extracted in parallel (each worker holds one ADT data provider).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    sequences_dir = out_dir / "raw" / "sequences"
    library_dir = out_dir / "raw" / "object_library"
    benchmark_root = out_dir / BENCHMARK_DIRNAME
    with open(args.selection, "r") as file:
        selection = json.load(file)
    test_frames = selection["frames"]
    calib_frames = selection.get("calibration_frames", [])
    frames = test_frames + calib_frames
    calib_keys = {(f["sequence_name"], int(f["timestamp_ns"])) for f in calib_frames}
    sequence_names = sorted({f["sequence_name"] for f in frames})
    prototypes = sorted({o["prototype_name"] for f in frames for o in f["objects"]})
    print(f"[SELECTION] test {len(test_frames)} frames / {sum(len(f['objects']) for f in test_frames)} instances, "
          f"calibration {len(calib_frames)} frames / {sum(len(f['objects']) for f in calib_frames)} instances, "
          f"{len(sequence_names)} sequences, {len(prototypes)} object prototypes", flush=True)

    if not args.skip_download:
        download_sequences(Path(args.sequence_cdn).resolve(), sequences_dir, sequence_names)
        download_objects(Path(args.object_cdn).resolve(), library_dir, prototypes)

    for subdir in ["images", "masks", "pointmaps", "manifests"]:
        (benchmark_root / subdir).mkdir(parents=True, exist_ok=True)
    tasks = [
        {
            "sequence_dir": str(sequences_dir / name),
            "benchmark_root": str(benchmark_root),
            "library_dir": str(library_dir),
            "frames": [f for f in frames if f["sequence_name"] == name],
        }
        for name in sequence_names
    ]
    with Pool(processes=max(1, args.workers)) as pool:
        results = pool.map(extract_sequence, tasks, chunksize=1)

    failed = [{"sequence": r["sequence"], "error": r["error"]} for r in results if "error" in r]
    rows = [row for r in results for row in r["rows"]]
    rows.sort(key=lambda r: r["sample_id"])
    is_calib = lambda r: (r["source_sequence"], r["source_timestamp_ns"]) in calib_keys  # noqa: E731
    test = [r for r in rows if not is_calib(r)]
    calibration = [r for r in rows if is_calib(r)]
    common = {
        "dataset": "ADT",
        "source_selection": Path(args.selection).name,
        "generated_by": "ptq4sam3d/dataset/adt/prepare_dataset.py",
        "path_root": "paths are relative to the directory containing manifests/",
        "camera_frame": (
            "images rotated 90 deg clockwise to upright; pointmaps (z-depth * unprojection ray) and "
            "gt_transform_cam_obj (object -> camera, 4x4) are expressed in the rotated camera frame, "
            "OpenCV convention (x right, y down, z forward)"
        ),
        "calibration_sequences": sorted({f["sequence_name"] for f in calib_frames}),
        "protocol_note": "local approximation of the SAM 3D Table 3 ADT setting (40 frames, ~26 objects/frame; paper: 40 frames, ~30 objects, 1027 instances, frame ids not public)",
    }
    manifest = {"name": "ADT-layout40", "split": "test", **common, "num_samples": len(test), "samples": test}
    calib_manifest = {"name": "ADT-layout40-calibration-pool", "split": "calibration", **common, "num_samples": len(calibration), "samples": calibration}
    stats = {
        "num_test_frames": len({(r["source_sequence"], r["source_timestamp_ns"]) for r in test}),
        "num_test": len(test),
        "num_calibration_frames": len({(r["source_sequence"], r["source_timestamp_ns"]) for r in calibration}),
        "num_calibration": len(calibration),
        "num_prototypes": len({r["prototype"] for r in rows}),
        "failed_sequences": failed,
    }
    manifest_dir = benchmark_root / "manifests"
    with open(manifest_dir / "manifest.json", "w") as file:
        json.dump(manifest, file, indent=2)
    with open(manifest_dir / "calibration.json", "w") as file:
        json.dump(calib_manifest, file, indent=2)
    with open(manifest_dir / "stats.json", "w") as file:
        json.dump(stats, file, indent=2)
    print("[SAVE]", manifest_dir / "manifest.json")
    print("[SAVE]", manifest_dir / "calibration.json")
    print("[SAVE]", manifest_dir / "stats.json")
    print(json.dumps(stats, indent=2))
    mismatch = {k: (stats[k], v) for k, v in EXPECTED.items() if stats[k] != v}
    if mismatch or failed:
        print("[WARN] result differs from the reference build (got, expected):", mismatch, "failed:", len(failed))
    else:
        print(f"[OK] 40 test frames / 1040 instances + {stats['num_calibration_frames']} calibration frames / "
              f"{stats['num_calibration']} instances")
    print("[DONE]", out_dir, "-> use it as --data_root")


if __name__ == "__main__":
    main()
