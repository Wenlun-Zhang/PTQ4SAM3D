"""Reproduce the ADT frame selection (``selection_layout40.json``).

    python ptq4sam3d/dataset/adt/build_selection.py \
        --sequences_root <DATA_ROOT>/adt/raw/sequences \
        --object_cdn <DTC_objects_ADT_download_urls.json> \
        --out <selection json>

Needs the ground-truth files (``main_groundtruth``: ``2d_bounding_box.csv``,
``instances.json``, ...) of every ADT sequence under --sequences_root; the
recordings themselves are not needed. Scans the RGB stream (214-1) of each
sequence and keeps, per frame, the rigid objects of the DTC object library
whose 2D box has visibility >= 0.7 and area >= 1000 px; environment and
skeleton prototypes are excluded. Frames are then ranked by (closeness to 26
objects, number of categories, summed box area) and the best frame of each
sequence is taken until 40 frames are selected (the test split, matching
the paper's "40 video frames"). The next 2 frames of the ranking that come
from further sequences form the calibration pool for post-training
quantization (``calibration_frames``), so calibration shares neither a frame
nor a sequence with the test split. The procedure is deterministic: with the
official release unchanged it reproduces the shipped
``selection_layout40.json`` exactly.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


STREAM_ID = "214-1"
NUM_FRAMES = 40
NUM_CALIBRATION_FRAMES = 2
TARGET_OBJECTS_PER_FRAME = 26
MAX_FRAMES_PER_SEQUENCE = 1
MIN_VISIBILITY = 0.7
MIN_BBOX_AREA = 1000.0
EXCLUDE_PROTOTYPES = ("ApartmentEnv", "KitchenEnv", "OfficeEnv", "Skeleton")


def load_json(path: Path):
    with open(path, "r") as file:
        return json.load(file)


def load_instances(sequence_dir: Path) -> dict[str, dict]:
    instances = load_json(sequence_dir / "instances.json")
    return {str(value.get("instance_id", key)): value for key, value in instances.items()}


def scan_sequence(sequence_dir: Path, valid_prototypes: set[str]) -> dict[str, list]:
    """Per-timestamp list of admissible object instances of one sequence."""
    instances = load_instances(sequence_dir)
    frames = defaultdict(list)
    with open(sequence_dir / "2d_bounding_box.csv", "r") as file:
        for row in csv.DictReader(file):
            if row["stream_id"] != STREAM_ID:
                continue
            inst = instances.get(row["object_uid"])
            if not inst or inst.get("instance_type") != "object" or inst.get("rigidity") != "rigid":
                continue
            prototype = inst.get("prototype_name")
            if prototype in EXCLUDE_PROTOTYPES or prototype not in valid_prototypes:
                continue
            x0, x1 = float(row["x_min[pixel]"]), float(row["x_max[pixel]"])
            y0, y1 = float(row["y_min[pixel]"]), float(row["y_max[pixel]"])
            area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
            visibility = float(row["visibility_ratio[%]"])
            if visibility < MIN_VISIBILITY or area < MIN_BBOX_AREA:
                continue
            frames[row["timestamp[ns]"]].append({
                "object_uid": row["object_uid"],
                "instance_name": inst.get("instance_name"),
                "prototype_name": prototype,
                "category": inst.get("category"),
                "bbox_xyxy": [x0, y0, x1, y1],
                "bbox_area": area,
                "visibility_ratio": visibility,
            })
    return frames


def select_frames(frame_records: list[dict]):
    scored = []
    for record in frame_records:
        objects = record["objects"]
        if not objects:
            continue
        score = (
            -abs(len(objects) - TARGET_OBJECTS_PER_FRAME),
            len({o["category"] for o in objects}),
            sum(o["bbox_area"] for o in objects),
        )
        scored.append((score, record))
    scored.sort(key=lambda item: item[0], reverse=True)

    selected, calibration, per_sequence = [], [], Counter()
    for _, record in scored:
        if len(selected) >= NUM_FRAMES and len(calibration) >= NUM_CALIBRATION_FRAMES:
            break
        if per_sequence[record["sequence_name"]] >= MAX_FRAMES_PER_SEQUENCE:
            continue
        (selected if len(selected) < NUM_FRAMES else calibration).append(record)
        per_sequence[record["sequence_name"]] += 1
    return selected, calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences_root", required=True, help="Directory with one sub-directory per ADT sequence (ground-truth files inside).")
    parser.add_argument("--object_cdn", required=True, help="DTC_objects_ADT_download_urls.json (defines the object library).")
    parser.add_argument("--out", default=str(Path(__file__).resolve().parent / "selection_layout40.json"), help="Output selection file.")
    args = parser.parse_args()

    sequences_root = Path(args.sequences_root).resolve()
    valid_prototypes = set(load_json(Path(args.object_cdn))["releases"]["ADT"]["objects"].keys())

    frame_records, scanned = [], []
    for sequence_dir in sorted(p for p in sequences_root.iterdir() if p.is_dir()):
        if not (sequence_dir / "instances.json").exists() or not (sequence_dir / "2d_bounding_box.csv").exists():
            continue
        scanned.append(sequence_dir.name)
        for timestamp_ns, objects in scan_sequence(sequence_dir, valid_prototypes).items():
            frame_records.append({
                "sequence_name": sequence_dir.name,
                "timestamp_ns": timestamp_ns,
                "stream_id": STREAM_ID,
                "num_objects": len(objects),
                "objects": objects,
            })
        print(f"[SCAN] {len(scanned)} {sequence_dir.name}: {len(frame_records)} candidate frames so far", flush=True)

    selected, calibration = select_frames(frame_records)
    output = {
        "name": "adt_layout40_paper_aligned_local",
        "note": "Paper-aligned local approximation: SAM 3D paper reports ADT layout on 40 video frames with about 30 objects/frame, but does not publish exact frame ids. 'frames' is the test split; 'calibration_frames' (next-ranked frames from other sequences) is the quantization calibration pool.",
        "settings": {
            "stream_id": STREAM_ID,
            "num_frames": NUM_FRAMES,
            "num_calibration_frames": NUM_CALIBRATION_FRAMES,
            "target_objects_per_frame": TARGET_OBJECTS_PER_FRAME,
            "max_frames_per_sequence": MAX_FRAMES_PER_SEQUENCE,
            "min_visibility": MIN_VISIBILITY,
            "min_bbox_area": MIN_BBOX_AREA,
            "exclude_prototypes": list(EXCLUDE_PROTOTYPES),
        },
        "num_scanned_sequences": len(scanned),
        "num_candidate_frames": len(frame_records),
        "num_selected_frames": len(selected),
        "num_selected_instances": sum(len(f["objects"]) for f in selected),
        "num_selected_sequences": len({f["sequence_name"] for f in selected}),
        "num_selected_object_prototypes": len({o["prototype_name"] for f in selected for o in f["objects"]}),
        "selected_sequences": sorted({f["sequence_name"] for f in selected}),
        "selected_object_prototypes": sorted({o["prototype_name"] for f in selected for o in f["objects"]}),
        "calibration_sequences": sorted({f["sequence_name"] for f in calibration}),
        "num_calibration_instances": sum(len(f["objects"]) for f in calibration),
        "frames": selected,
        "calibration_frames": calibration,
    }
    with open(args.out, "w") as file:
        json.dump(output, file, indent=2)
    print(json.dumps({k: output[k] for k in ["num_scanned_sequences", "num_candidate_frames", "num_selected_frames",
                                             "num_selected_instances", "num_selected_sequences", "num_selected_object_prototypes",
                                             "calibration_sequences", "num_calibration_instances"]}, indent=2))
    print("[SAVE]", args.out)


if __name__ == "__main__":
    main()
