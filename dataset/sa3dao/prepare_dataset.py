"""Build the SA-3DAO dataset directory from the official archive.

    python ptq4sam3d/dataset/sa3dao/prepare_dataset.py \
        --zip <downloaded SA-3DAO zip> \
        --out_dir <DATA_ROOT>/sa3dao

The archive (https://ai.meta.com/datasets/sa-3dao-sam-3d-artist-objects/) holds
199 object folders named ``sa3dao_<index>_<category>_<k>``:

    sa3dao_0001_rickshaw_1/
        image.jpg        RGB image (2250 x 1500 for most samples)
        mask.jpg         object mask (grayscale, >0 = object)
        mesh.glb         artist ground-truth mesh      (folders 0001-0100 only)
        pose.json        object-to-camera pose + intrinsics (93 of the 100 GT folders)
        pointmap.ply     per-pixel scene point map at half image resolution,
                         same camera frame and scale as pose.json (binary PLY,
                         present for 93 GT folders and 95 of the 99 others)

Folders 0001-0100 carry a ground-truth mesh and form the public evaluation
split ("test"). Folders 0101-0199 ship image, mask and (mostly) pointmap only:
they are the inputs of Meta's hidden leaderboard split and have no ground
truth. They are listed as the calibration pool for post-training quantization,
so no test sample is ever seen during calibration or reconstruction. Which and
how many pool samples a run uses is decided by the solver
(ptq4sam3d/solver/run_ptq4sam3d.py --sample_num, drawn with the run seed).

The script extracts the archive (files already present are skipped, so it can
be re-run) and writes the manifests. Resulting layout:

    <out_dir>/
        raw/sa3dao_0001_rickshaw_1/ ... sa3dao_0199_puppet_1/
        benchmark_public/manifests/
            manifest.json       test split (folders with mesh.glb)
            calibration.json    calibration pool (folders without mesh.glb), folder order
            stats.json          counts and skipped folders

All paths inside the manifests are RELATIVE to benchmark_public/, so <out_dir>
can be moved or shared as a whole. Pass <out_dir> to the solver as --data_root.
"""

import argparse
import json
import os
import zipfile
from pathlib import Path

from PIL import Image


RGB_NAME = "image.jpg"
MASK_NAME = "mask.jpg"
MESH_NAME = "mesh.glb"
POSE_NAME = "pose.json"
POINTMAP_NAME = "pointmap.ply"
FOLDER_PREFIX = "sa3dao_"
EXPECTED = {"num_folders": 199, "num_test": 100, "num_test_with_pose": 93, "num_calibration": 99}


def relative_to(path: Path, root: Path) -> str:
    return Path(os.path.relpath(path, root)).as_posix()


def extract_archive(zip_path: Path, raw_dir: Path) -> dict:
    """Extract every file of the archive into raw_dir; members that already
    exist with the right size are skipped."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted = skipped = 0
    with zipfile.ZipFile(zip_path) as archive:
        members = [m for m in archive.infolist() if not m.is_dir()]
        for index, member in enumerate(members, 1):
            target = raw_dir / member.filename
            if target.exists() and target.stat().st_size == member.file_size:
                skipped += 1
                continue
            archive.extract(member, raw_dir)
            extracted += 1
            if extracted % 100 == 0:
                print(f"[EXTRACT] {index}/{len(members)} files", flush=True)
    print(f"[EXTRACT] done: {extracted} extracted, {skipped} already present")
    return {"num_archive_files": len(members), "extracted": extracted, "skipped_existing": skipped}


def image_size_hw(path: Path) -> list[int]:
    with Image.open(path) as image:
        width, height = image.size
    return [height, width]


def ply_vertex_count(path: Path) -> int:
    """Read the vertex count from the PLY header without loading the body."""
    with open(path, "rb") as file:
        for _ in range(64):
            line = file.readline().decode("ascii", errors="replace").strip()
            if line.startswith("element vertex"):
                return int(line.split()[-1])
            if line == "end_header":
                break
    raise ValueError(f"No 'element vertex' line in PLY header: {path}")


def build_sample(folder: Path, benchmark_root: Path) -> dict:
    rgb = folder / RGB_NAME
    mask = folder / MASK_NAME
    sample = {
        "object_uid": folder.name,
        "rgb_path": relative_to(rgb, benchmark_root),
        "mask_path": relative_to(mask, benchmark_root),
        "image_size": image_size_hw(rgb),
    }
    mask_size = image_size_hw(mask)
    if mask_size != sample["image_size"]:
        raise ValueError(f"{folder.name}: mask size {mask_size} != image size {sample['image_size']}")

    mesh = folder / MESH_NAME
    if mesh.exists():
        sample["gt_glb_path"] = relative_to(mesh, benchmark_root)

    pose = folder / POSE_NAME
    if pose.exists():
        sample["pose_path"] = relative_to(pose, benchmark_root)

    pointmap = folder / POINTMAP_NAME
    if pointmap.exists():
        count = ply_vertex_count(pointmap)
        if pose.exists():
            width, height = json.load(open(pose))["image_size"]
        else:
            # pointmaps are stored at half the image resolution
            height, width = (sample["image_size"][0] // 2, sample["image_size"][1] // 2)
        if count != width * height:
            raise ValueError(
                f"{folder.name}: pointmap has {count} points but expected {height}x{width}={height * width}"
            )
        sample["pointmap_path"] = relative_to(pointmap, benchmark_root)
        sample["pointmap_size"] = [height, width]
    return sample


def build_manifests(raw_dir: Path, benchmark_root: Path) -> dict:
    manifest_dir = benchmark_root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    folders = sorted(p for p in raw_dir.iterdir() if p.is_dir() and p.name.startswith(FOLDER_PREFIX))
    if not folders:
        raise RuntimeError(f"No {FOLDER_PREFIX}* folders under {raw_dir}")

    test, calibration, skipped = [], [], []
    for folder in folders:
        if not (folder / RGB_NAME).exists() or not (folder / MASK_NAME).exists():
            skipped.append({"folder": folder.name, "reason": "missing image.jpg or mask.jpg"})
            continue
        sample = build_sample(folder, benchmark_root)
        (test if "gt_glb_path" in sample else calibration).append(sample)

    for index, sample in enumerate(test):
        sample["sample_id"] = f"sample_{index:04d}_{sample['object_uid']}"
    for index, sample in enumerate(calibration):
        sample["sample_id"] = f"calib_{index:04d}_{sample['object_uid']}"

    order = ["sample_id", "object_uid", "rgb_path", "mask_path", "gt_glb_path", "pose_path",
             "pointmap_path", "image_size", "pointmap_size"]
    test = [{k: s[k] for k in order if k in s} for s in test]
    calibration = [{k: s[k] for k in order if k in s} for s in calibration]

    common = {
        "source_root": relative_to(raw_dir, benchmark_root),
        "generated_by": "ptq4sam3d/dataset/sa3dao/prepare_dataset.py",
        "path_root": "paths are relative to the directory containing manifests/",
    }
    manifest = {
        "name": "SA-3DAO-public-100",
        "split": "test",
        **common,
        "num_samples": len(test),
        "samples": test,
    }
    calib_manifest = {
        "name": "SA-3DAO-calibration-pool",
        "split": "calibration",
        **common,
        "note": "folders without a GT mesh (hidden-split inputs), in folder order; the solver samples from this pool",
        "num_samples": len(calibration),
        "samples": calibration,
    }
    stats = {
        "num_folders": len(folders),
        "num_test": len(test),
        "num_test_with_pose": sum("pose_path" in s for s in test),
        "num_test_with_pointmap": sum("pointmap_path" in s for s in test),
        "num_calibration": len(calibration),
        "num_calibration_with_pointmap": sum("pointmap_path" in s for s in calibration),
        "skipped": skipped,
    }

    with open(manifest_dir / "manifest.json", "w") as file:
        json.dump(manifest, file, indent=2)
    with open(manifest_dir / "calibration.json", "w") as file:
        json.dump(calib_manifest, file, indent=2)
    with open(manifest_dir / "stats.json", "w") as file:
        json.dump(stats, file, indent=2)
    print("[SAVE]", manifest_dir / "manifest.json")
    print("[SAVE]", manifest_dir / "calibration.json")
    print("[SAVE]", manifest_dir / "stats.json")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zip", required=True, help="Path of the downloaded SA-3DAO archive.")
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Dataset directory to create (raw/ and benchmark_public/ go inside); pass it to the solver as --data_root.",
    )
    args = parser.parse_args()

    zip_path = Path(args.zip).resolve()
    out_dir = Path(args.out_dir).resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(zip_path)
    raw_dir = out_dir / "raw"
    benchmark_root = out_dir / "benchmark_public"

    extract_archive(zip_path, raw_dir)
    stats = build_manifests(raw_dir, benchmark_root)
    print(json.dumps(stats, indent=2))
    mismatch = {k: (stats[k], v) for k, v in EXPECTED.items() if stats[k] != v}
    if mismatch:
        print("[WARN] counts differ from the official release (got, expected):", mismatch)
    else:
        print("[OK] counts match the official SA-3DAO release (199 folders: 100 test + 99 calibration)")
    print("[DONE]", out_dir, "-> use it as --data_root")


if __name__ == "__main__":
    main()
