from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if str(Path(__file__).resolve().parents[2]) not in sys.path:  # the directory that contains the ptq4sam3d package
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ptq4sam3d.utils.paths import PKG_ROOT  # noqa: E402

REPO_ROOT = PKG_ROOT  # command-line paths are relative to the ptq4sam3d directory

from ptq4sam3d.utils import layout_metrics as LAYOUT  # noqa: E402
from ptq4sam3d.utils import shape_metrics as SHAPE  # noqa: E402
from ptq4sam3d.utils.common import (  # noqa: E402
    DATASET_CHOICES,
    load_manifest,
    resolve_benchmark_root,
    resolve_cli_path,
)

METRIC_GROUPS = ("shape", "layout")
SHAPE_COLUMNS = ["F1@0.01", "vIoU", "Chamfer", "EMD"]
LAYOUT_COLUMNS = ["3D IoU", "ICP-Rot.", "ADD-S", "ADD-S@0.1"]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------

def summarize(rows, metric_columns):
    import pandas as pd

    frame = pd.DataFrame(rows)
    metrics = frame[metric_columns] if len(frame) else pd.DataFrame(columns=metric_columns)
    return frame, {
        "mean": metrics.mean(numeric_only=True).to_dict(),
        "median": metrics.median(numeric_only=True).to_dict(),
    }


def existing_sample_ids(exp_root: Path) -> set[str]:
    pred_root = exp_root / "predictions"
    if not pred_root.exists():
        return set()
    return {path.name for path in pred_root.iterdir() if path.is_dir()}


def prediction_ready(metric: str, sample: dict, exp_root: Path) -> bool:
    """Shape only needs an exported mesh; layout additionally needs the DONE
    marker and output_summary.json (the predicted pose)."""
    pred_dir = exp_root / "predictions" / sample["sample_id"]
    if metric == "layout" and not ((pred_dir / "DONE").exists() and (pred_dir / "output_summary.json").exists()):
        return False
    try:
        (SHAPE.find_pred_glb if metric == "shape" else LAYOUT.find_pred_mesh)(pred_dir)
        return True
    except FileNotFoundError:
        return False


def available_samples(metric: str, samples: list[dict], exp_root: Path):
    by_id = {sample["sample_id"]: sample for sample in samples}
    existing_ids = sorted(existing_sample_ids(exp_root) & by_id.keys())
    ready, incomplete = [], []
    for sample_id in existing_ids:
        if prediction_ready(metric, by_id[sample_id], exp_root):
            ready.append(by_id[sample_id])
        else:
            incomplete.append(sample_id)
    return ready, incomplete


def crashed_rows(incomplete: list[str], zero_columns: list[str], nan_columns: list[str]) -> list[dict]:
    """A sample whose inference crashed (no mesh / no DONE marker) counts as a
    failure, not as a missing sample: score 0 on the
    higher-is-better metrics, NaN (excluded from the mean) on the distance
    metrics, so a run cannot improve its mean by failing on hard samples."""
    rows = []
    for sample_id in incomplete:
        row = {"sample_id": sample_id}
        row.update({c: 0.0 for c in zero_columns})
        row.update({c: float("nan") for c in nan_columns})
        rows.append(row)
    return rows


def _save_group(eval_root: Path, name: str, frame, summary: dict) -> dict:
    csv_path = eval_root / f"{name}_metrics.csv"
    summary_path = eval_root / f"{name}_metrics_summary.json"
    frame.to_csv(csv_path, index=False)
    with open(summary_path, "w") as file:
        json.dump(summary, file, indent=2)
    print("[SAVE]", csv_path)
    print("[SAVE]", summary_path)
    print(json.dumps(summary, indent=2))
    return summary


# ----------------------------------------------------------------------------
# shape
# ----------------------------------------------------------------------------

def _partial_path(exp_root: Path, name: str) -> Path:
    return exp_root / "eval" / f"{name}_metrics_partial.jsonl"


def _load_partial(exp_root: Path, name: str) -> dict[str, dict]:
    """Per-sample rows of an interrupted run (one JSON object per line),
    sample_id -> row: a killed evaluation resumes instead of restarting."""
    path = _partial_path(exp_root, name)
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            rows[row["sample_id"]] = row
    return rows


def _append_partial(exp_root: Path, name: str, row: dict) -> None:
    path = _partial_path(exp_root, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as file:
        file.write(json.dumps(row) + "\n")


def evaluate_shape(dataset: str, benchmark_root: Path, exp_root: Path):
    settings = SHAPE.default_settings()
    manifest = load_manifest(benchmark_root)
    samples, incomplete = available_samples("shape", manifest["samples"], exp_root)
    rows, failed = [], []
    done = _load_partial(exp_root, "shape")
    if done:
        print(f"[RESUME] shape: {len(done)} sample(s) already scored in {_partial_path(exp_root, 'shape')}", flush=True)
    for index, sample in enumerate(samples):
        if sample["sample_id"] in done:
            rows.append(done[sample["sample_id"]])
            continue
        try:
            raw = SHAPE.evaluate_sample(sample, benchmark_root, exp_root, settings)
            row = {
                "sample_id": raw["sample_id"],
                "F1@0.01": raw["shape_fscore_0_01"],
                "vIoU": raw["shape_viou_64"],
                "Chamfer": raw["shape_chamfer"],
                "EMD": raw["shape_emd"],
                "icp_start_index": raw.get("icp_start_index"),
                "icp_start_angle_deg": raw.get("icp_start_angle_deg"),
            }
            rows.append(row)
            _append_partial(exp_root, "shape", row)
            print(
                "[SHAPE]", f"{index + 1}/{len(samples)}", row["sample_id"],
                f"F1={row['F1@0.01']:.4f}", f"vIoU={row['vIoU']:.4f}",
                f"Chamfer={row['Chamfer']:.4f}", f"EMD={row['EMD']:.4f}", flush=True,
            )
        except Exception as error:  # noqa: BLE001 - per-sample isolation by design
            failed.append({"sample_id": sample.get("sample_id"), "error": repr(error)})
            print("[FAILED]", sample.get("sample_id"), repr(error), flush=True)

    crashed = crashed_rows(incomplete, ["F1@0.01", "vIoU"], ["Chamfer", "EMD"])
    for row in crashed:
        row.update({"icp_start_index": None, "icp_start_angle_deg": None})
        print("[CRASHED]", row["sample_id"], "no prediction: F1=0 vIoU=0, Chamfer/EMD excluded", flush=True)
    rows.extend(crashed)
    frame, stats = summarize(rows, SHAPE_COLUMNS)
    summary = {
        "dataset": dataset,
        "metric_group": "shape",
        "num_samples": len(frame),
        "num_manifest_samples": len(manifest["samples"]),
        "num_existing_predictions": len(samples) + len(incomplete),
        "num_incomplete_predictions": len(incomplete),
        "incomplete_predictions": incomplete,
        "crashed_counted_as_zero": incomplete,
        "failed": failed,
        "metrics": SHAPE_COLUMNS,
        "settings": {
            "protocol": "sam3d_table2_sa3dao_shape" if dataset == "sa3dao" else "adt_shape_local_diagnostic",
            "protocol_doc": "dataset/dataset.md section 3",
            "normalization": SHAPE.NORMALIZATION,
            "num_points": SHAPE.NUM_POINTS,
            "f1_threshold": SHAPE.F1_THRESHOLD,
            "voxel_resolution": SHAPE.VOXEL_RESOLUTION,
            "chamfer_reduction": SHAPE.CHAMFER_REDUCTION,
            "emd_points": SHAPE.EMD_POINTS,
            "icp": {
                "multistart": SHAPE.ICP_MULTISTART,
                "search_points": SHAPE.ICP_SEARCH_POINTS,
                "max_iter": SHAPE.ICP_MAX_ITER,
                "refine_iter": SHAPE.ICP_REFINE_ITER,
                "refine_points": SHAPE.ICP_REFINE_POINTS,
                "tol": SHAPE.ICP_TOL,
            },
        },
        **stats,
    }
    if dataset != "sa3dao":
        summary["settings"]["note"] = (
            "ADT shape reuses the SA-3DAO shape protocol against ADT's gt_glb_path meshes; "
            "not reported by the SAM 3D paper, valid for relative comparisons only."
        )
    return frame, summary


# ----------------------------------------------------------------------------
# layout
# ----------------------------------------------------------------------------

def evaluate_layout(dataset: str, benchmark_root: Path, exp_root: Path, num_points: int):
    manifest = load_manifest(benchmark_root)
    candidates, incomplete = available_samples("layout", manifest["samples"], exp_root)
    rows, failed, missing_pose = [], [], []
    for index, sample in enumerate(candidates):
        sample_id = sample["sample_id"]
        try:
            if dataset == "sa3dao":
                if not sample.get("pose_path"):
                    missing_pose.append(sample_id)
                    continue
                raw = LAYOUT.evaluate_sample_sa3dao(sample, benchmark_root, exp_root, num_points)
            else:
                raw = LAYOUT.evaluate_sample(
                    sample, benchmark_root, exp_root, num_points, LAYOUT.ADD_S_NORMALIZATION, LAYOUT.IOU_MODE
                )
            row = {
                "sample_id": raw["sample_id"],
                "3D IoU": raw["layout_3d_iou"],
                "ICP-Rot.": raw["layout_icp_rot_deg"],
                "ADD-S": raw["layout_add_s"],
                "ADD-S@0.1": raw["layout_add_s_at_0_1"],
            }
            rows.append(row)
            print(
                "[LAYOUT]", f"{index + 1}/{len(candidates)}", sample_id,
                f"3D-IoU={row['3D IoU']:.4f}", f"ICP-Rot.={row['ICP-Rot.']:.2f}",
                f"ADD-S={row['ADD-S']:.4f}", f"ADD-S@0.1={row['ADD-S@0.1']:.0f}", flush=True,
            )
        except Exception as error:  # noqa: BLE001 - per-sample isolation by design
            failed.append({"sample_id": sample_id, "error": repr(error)})
            print("[FAILED]", sample_id, repr(error), flush=True)

    by_id = {s["sample_id"]: s for s in manifest["samples"]}
    crashed_ids = [i for i in incomplete if dataset != "sa3dao" or by_id.get(i, {}).get("pose_path")]
    crashed = crashed_rows(crashed_ids, ["3D IoU", "ADD-S@0.1"], ["ICP-Rot.", "ADD-S"])
    for row in crashed:
        print("[CRASHED]", row["sample_id"], "no prediction: 3D IoU=0 ADD-S@0.1=0, ICP-Rot./ADD-S excluded", flush=True)
    rows.extend(crashed)
    frame, stats = summarize(rows, LAYOUT_COLUMNS)
    summary = {
        "dataset": dataset,
        "metric_group": "layout",
        "num_samples": len(frame),
        "num_manifest_samples": len(manifest["samples"]),
        "num_existing_predictions": len(candidates) + len(incomplete),
        "num_incomplete_predictions": len(incomplete),
        "incomplete_predictions": incomplete,
        "crashed_counted_as_zero": crashed_ids,
        "failed": failed,
        "metrics": LAYOUT_COLUMNS,
        "settings": {
            "protocol": "sam3d_table3_layout",
            "protocol_doc": "dataset/dataset.md section 3",
            "num_points": num_points,
            "iou_mode": LAYOUT.IOU_MODE,
            "add_s_normalization": LAYOUT.ADD_S_NORMALIZATION,
            "add_s_threshold": LAYOUT.ADD_S_THRESHOLD,
            "icp_max_iter": LAYOUT.ICP_MAX_ITER,
            "icp_max_points": LAYOUT.ICP_MAX_POINTS,
            "gt_source": "pose.json RR/TT" if dataset == "sa3dao" else "manifest gt_transform_cam_obj",
        },
        **stats,
    }
    if dataset == "sa3dao":
        summary["num_manifest_samples_with_pose"] = sum(1 for s in manifest["samples"] if s.get("pose_path"))
        summary["missing_pose"] = missing_pose
    return frame, summary


# ----------------------------------------------------------------------------
# orchestration
# ----------------------------------------------------------------------------

def evaluate_dataset(dataset: str, benchmark_root: Path, exp_root: Path, groups: tuple[str, ...], layout_points: int) -> dict:
    eval_root = exp_root / "eval"
    eval_root.mkdir(parents=True, exist_ok=True)
    print(f"[EVAL] dataset={dataset} exp_root={exp_root} benchmark={benchmark_root} groups={','.join(groups)}", flush=True)

    summaries = {}
    if "shape" in groups:
        frame, summary = evaluate_shape(dataset, benchmark_root, exp_root)
        if summary["num_samples"] > 0:
            summaries["shape"] = _save_group(eval_root, "shape", frame, summary)
            _partial_path(exp_root, "shape").unlink(missing_ok=True)  # the final CSV supersedes the resume file
        else:
            print(f"[SKIP] shape: no ready predictions under {exp_root / 'predictions'}")
    if "layout" in groups:
        frame, summary = evaluate_layout(dataset, benchmark_root, exp_root, layout_points)
        if summary["num_samples"] > 0:
            summaries["layout"] = _save_group(eval_root, "layout", frame, summary)
        else:
            print(f"[SKIP] layout: no ready predictions under {exp_root / 'predictions'}")
    return summaries


def _print_table(summaries: dict) -> None:
    for dataset, groups in summaries.items():
        for group, summary in groups.items():
            cells = "  ".join(f"{k}={v:.4f}" for k, v in summary.get("mean", {}).items())
            print(f"[RESULT] {dataset}/{group} n={summary['num_samples']}  {cells}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="PTQ4SAM3D shape + layout evaluation (SA-3DAO / ADT).")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=list(DATASET_CHOICES) + ["all"],
        help="sa3dao: SA-3DAO public-100 (shape + layout); adt: ADT 40-frame layout benchmark; all: both.",
    )
    parser.add_argument("--exp_root", required=True, help="Prediction root containing predictions/ (or, with --dataset all, a parent holding sa3dao/ and adt/).")
    parser.add_argument(
        "--data_root",
        default=None,
        help=(
            "Dataset directory created by ptq4sam3d/dataset/<dataset>/prepare_dataset.py (single dataset). "
            "Default: ptq4sam3d/dataset/sa3dao or ptq4sam3d/dataset/adt."
        ),
    )
    parser.add_argument("--sa3dao_root", default=None, help="SA-3DAO dataset directory when --dataset all.")
    parser.add_argument("--adt_root", default=None, help="ADT dataset directory when --dataset all.")
    parser.add_argument("--groups", default="shape,layout", help="Comma-separated subset of: shape,layout (default: both).")
    parser.add_argument("--layout_points", type=int, default=LAYOUT.NUM_POINTS, help="Surface points per mesh for layout metrics (default 50000).")
    args = parser.parse_args()

    groups = tuple(g.strip() for g in args.groups.split(",") if g.strip())
    unknown = [g for g in groups if g not in METRIC_GROUPS]
    if unknown:
        raise SystemExit(f"unknown metric group(s): {unknown}; choose from {METRIC_GROUPS}")
    if args.data_root and args.dataset == "all":
        raise SystemExit("--data_root is only valid for a single dataset; use --sa3dao_root / --adt_root with --dataset all")

    selected = list(DATASET_CHOICES) if args.dataset == "all" else [args.dataset]
    exp_root = resolve_cli_path(REPO_ROOT, args.exp_root)
    summaries = {}
    for dataset in selected:
        override = {"sa3dao": args.sa3dao_root, "adt": args.adt_root}[dataset] or args.data_root
        _, benchmark_root = resolve_benchmark_root(REPO_ROOT, dataset, override)
        run_root = exp_root / dataset if args.dataset == "all" else exp_root
        summaries[dataset] = evaluate_dataset(dataset, benchmark_root, run_root, groups, args.layout_points)
    _print_table(summaries)

    if args.dataset == "all":
        output_path = exp_root / "evaluation_summary.json"
        with open(output_path, "w") as file:
            json.dump(summaries, file, indent=2)
        print("[SAVE]", output_path)


if __name__ == "__main__":
    main()
