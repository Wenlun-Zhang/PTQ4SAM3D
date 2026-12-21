# Dataset Preparation

This section explains how to obtain the benchmark data and build the dataset
directories the solver reads. Each dataset has its own script under
`dataset/`:

```text
dataset/
  dataset.md                 # this guide
  sa3dao/prepare_dataset.py  # SA-3DAO: archive -> dataset directory (test split + calibration pool)
  adt/prepare_dataset.py     # ADT: download links -> dataset directory (40-frame layout benchmark)
  adt/selection_layout40.json  # the fixed ADT frame selection (shipped)
  adt/build_selection.py     # how the selection was produced
```

Run every command from the PTQ4SAM3D directory (the clone of this repository,
as in the top-level README). `<DATA_ROOT>` below is any directory with enough
space. The solver's `--data_root` argument points at the dataset directory a
script creates; the default is `./dataset/<name>/` inside the repository, which
you can also make a symlink to your data directory.

Disk space:

| dataset | download | on disk after preparation |
|---|---|---|
| SA-3DAO | 3.4 GB archive | about 8 GB (archive + 4.8 GB unpacked; manifests are tiny) |
| ADT | about 380 GB for the 42 sequences (recordings 79 GB, segmentation 21 GB, depth 278 GB, ground truth 2.5 GB) + 1.2 GB object meshes | about 385 GB raw + 1 GB extracted benchmark; the downloader also needs up to about 8 GB of temporary space (one zip at a time) |
| ADT, optional selection rebuild (section 2.5) | about 10 GB (ground-truth files of all 236 sequences) | about 30 GB unpacked |

The ADT raw data can be deleted after the benchmark is extracted; only
`raw/object_library/` (meshes referenced by the manifests) must stay.

## 1. SA-3DAO (SAM 3D Artist Objects)

### 1.1 Download

Request and download the SA-3DAO archive from the official page:

```
https://ai.meta.com/datasets/sa-3dao-sam-3d-artist-objects/
```

The archive is a single zip (about 3.4 GB, file name is a long hash) that
contains 199 object folders:

```text
sa3dao_0001_rickshaw_1/
  image.jpg       RGB image
  mask.jpg        object mask (grayscale, >0 = object)
  mesh.glb        artist ground-truth mesh          folders 0001-0100 only
  pose.json       object-to-camera pose, intrinsics 93 of the 100 GT folders
  pointmap.ply    scene point map, half resolution  93 GT folders + 95 others
...
sa3dao_0199_puppet_1/
```

Folders 0001-0100 carry ground truth and form the public evaluation split.
Folders 0101-0199 ship only image, mask and (mostly) pointmap: they are the
inputs of the hidden leaderboard split and are used here exclusively as the
calibration pool for post-training quantization, so calibration never touches
a test sample.

### 1.2 Build the dataset directory

```
python ./dataset/sa3dao/prepare_dataset.py \
--zip <DOWNLOADED_ZIP> \
--out_dir <DATA_ROOT>/sa3dao
```

For example, with the data stored inside the repository:

```
python ./dataset/sa3dao/prepare_dataset.py \
--zip ~/Downloads/An9ZXr49GXr-CiKnIonNCxJQ2bNjpjPXL3Dfmu6EiNYwuHrvtt9u1tvwnP0s926Z3025AVUjbWNZA5q47CNTeywhXWqRtgBI5UjNWBXVN5auWv5DQFNaPQeouUGC.zip \
--out_dir ./dataset/sa3dao
```

The script extracts the archive (a few minutes; files already present are
skipped, so it can be re-run) and writes the manifests:

```text
<DATA_ROOT>/sa3dao/
  raw/
    sa3dao_0001_rickshaw_1/ ... sa3dao_0199_puppet_1/
  benchmark_public/manifests/
    manifest.json       test split: the 100 folders with mesh.glb
    calibration.json    calibration pool: the 99 folders without mesh.glb, in
                        folder order (the solver draws --sample_num of them
                        with its run seed)
    stats.json          counts and skipped folders
```

Each test entry looks like this (paths relative to `benchmark_public/`):

```json
{
  "sample_id": "sample_0000_sa3dao_0001_rickshaw_1",
  "object_uid": "sa3dao_0001_rickshaw_1",
  "rgb_path": "../raw/sa3dao_0001_rickshaw_1/image.jpg",
  "mask_path": "../raw/sa3dao_0001_rickshaw_1/mask.jpg",
  "gt_glb_path": "../raw/sa3dao_0001_rickshaw_1/mesh.glb",
  "pose_path": "../raw/sa3dao_0001_rickshaw_1/pose.json",
  "pointmap_path": "../raw/sa3dao_0001_rickshaw_1/pointmap.ply",
  "image_size": [1500, 2250],
  "pointmap_size": [750, 1125]
}
```

`pose_path`, `pointmap_path` and `pointmap_size` are absent for the 7 test
samples that ship without them; inference then falls back to the model's own
depth estimate and the layout metrics skip those samples.

### 1.3 Verify

The script prints the counts it found and compares them with the official
release; a correct preparation ends with:

```
[OK] counts match the official SA-3DAO release (199 folders: 100 test + 99 calibration)
[DONE] <DATA_ROOT>/sa3dao -> use it as --data_root
```

together with `num_test_with_pose: 93` and `num_calibration: 99` in
`stats.json`. If the counts differ, the archive is incomplete or was changed
by the release; `raw/` must contain all 199 `sa3dao_*` folders.


Notes on the data:

- `pointmap.ply` is a binary PLY with one vertex per pixel at half the image
  resolution (`pointmap_size`), in the same camera frame and scale as
  `pose.json` (OpenCV convention, x right / y down / z forward); invalid
  pixels are stored as infinities. The loader converts it to the convention
  the model expects (`utils/common.py::load_pointmap`).
- `pose.json` holds `RR` (3x3 object-to-camera linear map including the object
  scale), `TT` (translation), the intrinsics and `image_size` at the pointmap
  resolution (`image_resize_ratio` = 2).
- How these files are scored is described in Section 3.

## 2. ADT (Aria Digital Twin)

The paper evaluates layout on ADT with "a smaller set of 40 video frames,
with around 30 objects per scene" (1,027 instances in its ablation), using
the dataset's ground-truth point maps as input ("provided pointmaps"). The
frame ids are not public, so the frame selection is ours: 40 test frames
with 26 objects each (1,040 instances), plus 2 further frames from 2 other
sequences that serve as the calibration pool for post-training quantization.
The selection is shipped with the repository
(`dataset/adt/selection_layout40.json`) so that everyone builds
the same benchmark.

### 2.1 Download links

Request access on the ADT page and download the two link files it provides
(they are sent by e-mail; the links inside expire after a few days, so request
them again if a download returns 403):

```
https://www.projectaria.com/datasets/adt/
  -> ADT_download_urls.json              sequence links
  -> DTC_objects_ADT_download_urls.json  object-mesh links
```

### 2.2 Environment

The extraction reads the Aria `.vrs` recordings with `projectaria_tools`;
install it in any Python 3.9+ environment together with numpy, Pillow and
scipy (the SAM 3D environment is not needed for this step):

```
conda create -n aria_adt python=3.10 -y
conda activate aria_adt
pip install projectaria-tools numpy pillow scipy
```

### 2.3 Build the dataset directory

```
python ./dataset/adt/prepare_dataset.py \
--sequence_cdn <ADT_download_urls.json> \
--object_cdn <DTC_objects_ADT_download_urls.json> \
--out_dir <DATA_ROOT>/adt
```

The script downloads only what the 42 selected frames need (42 sequences:
recording, ground truth, segmentation and depth, about 380 GB in total; the
72 object meshes they contain, 1.2 GB), then extracts the frames with 4 worker processes
(`--workers`; about one hour). Every step skips what already exists, so the
command can simply be re-run after an interrupted download. Use
`--skip_download` to extract from raw data downloaded earlier.

Resulting layout:

```text
<DATA_ROOT>/adt/
  raw/
    sequences/<sequence>/           video.vrs, segmentations.vrs, depth_images.vrs, *.csv, instances.json
    object_library/<prototype>/     3d-asset.glb, metadata.json, CC_BY-SA.txt
  benchmark_layout40/
    images/<sequence>__<timestamp>.png                    1408 x 1408 RGB, upright
    masks/<sequence>__<timestamp>__<object_uid>.png       object mask
    pointmaps/<sequence>__<timestamp>.npy                 H x W x 3 float32 scene point map, NaN = invalid
    manifests/manifest.json      test split: 40 frames, 1040 instances
    manifests/calibration.json   calibration pool: 2 frames from 2 other sequences
    manifests/stats.json         counts and failed sequences
```

Each manifest entry (paths relative to `benchmark_layout40/`):

```json
{
  "sample_id": "Apartment_release_clean_seq131_M1292__13862050606462__3758151980953788",
  "object_uid": "3758151980953788",
  "prototype": "WoodenFork",
  "category": "fork",
  "rgb_path": "images/Apartment_release_clean_seq131_M1292__13862050606462.png",
  "mask_path": "masks/Apartment_release_clean_seq131_M1292__13862050606462__3758151980953788.png",
  "pointmap_path": "pointmaps/Apartment_release_clean_seq131_M1292__13862050606462.npy",
  "gt_glb_path": "../raw/object_library/WoodenFork/3d-asset.glb",
  "gt_transform_cam_obj": [[...], [...], [...], [0, 0, 0, 1]],
  "image_size": [1408, 1408],
  "bbox_xyxy": [239.0, 986.0, 409.0, 1235.0], "visibility_ratio": 1.0,
  "source_sequence": "Apartment_release_clean_seq131_M1292",
  "source_timestamp_ns": 13862050606462, "stream_id": "214-1", "aria_pose_nearest_dt_ns": 462
}
```

### 2.4 Verify

A correct build ends with:

```
[OK] 40 test frames / 1040 instances + 2 calibration frames / 52 instances
[DONE] <DATA_ROOT>/adt -> use it as --data_root
```

`stats.json` lists any sequence that failed (usually an incomplete download:
re-run the command).


Notes on the data:

- Aria RGB frames are recorded sideways; the script rotates image, mask and
  point map 90 degrees clockwise to upright and expresses the point map and
  `gt_transform_cam_obj` (object to camera, 4x4) in the rotated camera frame
  (OpenCV convention, x right / y down / z forward). Nothing downstream needs
  to undo the rotation.
- The point map is `unprojection ray (z = 1) * depth`: ADT depth images are
  z-depth in millimetres (verified against the posed ground-truth meshes).
  Pixels without depth or outside the fisheye image circle are NaN.
- Object poses come from `scene_objects.csv` at the record nearest to the
  frame timestamp (dynamic objects have per-frame records), device poses from
  the ground-truth `aria_trajectory.csv`.
- The calibration pool (`calibration_frames` in the selection file) is the
  next two frames of the selection ranking that come from sequences outside
  the 40 test sequences, so calibration shares neither an image nor a
  sequence with the test split.
- How these files are scored is described in Section 3.

### 2.5 Reproducing the frame selection (optional)

`selection_layout40.json` holds both the 40 test frames (`frames`) and the 2
calibration frames (`calibration_frames`); it is shipped so that the
benchmark is identical for everyone, and the steps above never need to
regenerate it. To verify or rebuild it (both splits come out of the same
run), download the ground-truth files of all 236 ADT sequences (data type
`main_groundtruth` only, about 10 GB to download, 30 GB unpacked; no
recordings) and run the selection script:

```
aria_dataset_downloader \
-c <ADT_download_urls.json> \
-o <DATA_ROOT>/adt/raw/sequences \
-l all \
-d 6

python ./dataset/adt/build_selection.py \
--sequences_root <DATA_ROOT>/adt/raw/sequences \
--object_cdn <DTC_objects_ADT_download_urls.json> \
--out ./selection_rebuilt.json
```

(`-d 6` is the index of `main_groundtruth` in the downloader's data-type
list; run the downloader without `-d` to print the list.) The selection rule:
for every frame of the RGB stream 214-1, keep the rigid objects of the DTC
object library whose 2D box has visibility >= 0.7 and area >= 1000 px
(environment and skeleton prototypes excluded); rank frames by closeness to
26 objects, then number of categories, then summed box area; take the best
frame of each sequence until 40 frames are selected (`frames`, the test
split); continue down the same ranking and take the next 2 frames whose
sequences are not among those 40 (`calibration_frames`: currently
`Apartment_release_meal_skeleton_seq139_M1292` and
`Apartment_release_multiuser_party_seq132_M1292`, 26 objects each). The two
counts are the constants `NUM_FRAMES` and `NUM_CALIBRATION_FRAMES` in
`build_selection.py`; a larger calibration pool is obtained by raising the
latter and rebuilding. The procedure is deterministic, so with the official
release unchanged the rebuilt file has the same frames and instances as the
shipped one:

```
python - <<'EOF'
import json
a = json.load(open("dataset/adt/selection_layout40.json"))
b = json.load(open("selection_rebuilt.json"))
key = lambda f: (f["sequence_name"], f["timestamp_ns"], sorted(o["object_uid"] for o in f["objects"]))
for split in ["frames", "calibration_frames"]:
    print(split, "identical:", sorted(map(key, a[split])) == sorted(map(key, b[split])))
EOF
```

## 3. Evaluation Metrics

`solver/evaluate_ptq4sam3d.py` scores a prediction directory (`<OUTPUT_ROOT>/predictions/<sample_id>/`, written by the floating-point run, a quantized run or a baseline alike) and writes per-sample rows to `<OUTPUT_ROOT>/eval/{shape,layout}_metrics.csv` and the means to `<OUTPUT_ROOT>/eval/*_summary.json`. Two metric groups:

| group | metrics | dataset | code |
|---|---|---|---|
| shape | F1@0.01, vIoU, Chamfer, EMD | SA-3DAO (100 samples), ADT (1,040 instances) | `utils/shape_metrics.py` |
| layout | 3D IoU, ICP-Rot., ADD-S, ADD-S@0.1 | SA-3DAO (the 93 samples with `pose.json`), ADT (1,040 instances) | `utils/layout_metrics.py` |

Reported numbers are means over the scored samples. A sample whose inference crashed (no mesh, or no `DONE` / `output_summary.json`) counts as a failure: 0 on the higher-is-better metrics (F1@0.01, vIoU, 3D IoU, ADD-S@0.1) and excluded (NaN) from the distance metrics, so a run cannot improve its mean by failing on hard samples. Every random choice below (surface sampling, ICP subsets) uses a fixed seed, so re-scoring the same predictions is bit-reproducible.

### 3.1 Shape metrics

Shape is compared independently of the predicted pose. Per sample:

1. Load the predicted `glb.glb` and the ground-truth mesh (`trimesh`, scene flattened to one mesh; no decimation or cleanup).
2. Sample 1,000,000 surface points from each mesh (area-weighted).
3. Normalise each point cloud independently to the unit cube: centre at the bounding-box centre, divide by half of the largest bounding-box extent, so every cloud fits [-1, 1]^3. Everything below is in these units.
4. Align the prediction to the ground truth with rigid multi-start ICP (rotation + translation, no scale): 28 initial rotations (the 24 rotations of the cube group plus 4 PCA-axis alignments), each run as point-to-point ICP on random 20,000-point subsets of both clouds for at most 200 iterations (stop when the mean nearest-neighbour distance changes by less than 1e-9); the start with the lowest bidirectional Chamfer distance on the subset is refined for at most 100 iterations on 200,000-point subsets, and the resulting rigid transform is applied to the full predicted cloud.
5. Metrics on the aligned clouds:
   - **F1@0.01**: precision = fraction of predicted points whose nearest ground-truth point is closer than 0.01, recall = the converse with the roles swapped; F1 = their harmonic mean.
   - **vIoU**: both clouds voxelised on a 64^3 grid over [-1, 1]^3; intersection over union of the occupied-voxel sets.
   - **Chamfer**: `0.5 * (mean over predicted points of the distance to the nearest ground-truth point + mean over ground-truth points of the distance to the nearest predicted point)`, L2 distances (not squared), on the full 1M-point clouds.
   - **EMD**: exact Hungarian matching (`scipy.optimize.linear_sum_assignment`) between random 2,048-point subsets of the two clouds; mean L2 distance of the matched pairs.

### 3.2 Layout metrics

Layout compares the predicted mesh **posed with the predicted pose** against the ground-truth mesh posed with the ground-truth pose, both in the camera frame of the input image.

Posing the prediction: `output_summary.json` holds the pose the pipeline predicted (quaternion `rotation` (w, x, y, z), `translation`, `scale`) in the model's native frame; the exported glb is that frame rotated from z-up to y-up, so the vertices are first rotated back (`v = v_glb @ M^T` with `M = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]`), then scaled, rotated and translated (`x = (v * s) @ R + t`, row-vector convention), and finally mapped from the model's PyTorch3D camera frame to the OpenCV camera frame of the datasets (`x @ diag(-1, -1, 1)`).

Posing the ground truth: SA-3DAO `pose.json` gives `RR` (3x3 object-to-camera map including the object scale) and `TT`, so `x = v @ RR^T + TT`; ADT manifests give the 4x4 object-to-camera transform `gt_transform_cam_obj` directly.

Per sample, with 50,000 surface points sampled from each posed mesh:

- **3D IoU**: intersection over union of the axis-aligned bounding boxes of the posed predicted and ground-truth vertices (all mesh vertices, camera frame).
- **ICP-Rot.**: point-to-point rigid ICP from the posed prediction to the posed ground truth (random 10,000-point subsets, at most 20 iterations, tolerance 1e-7); the reported value is the rotation angle in degrees of the accumulated ICP rotation, i.e. how far the predicted orientation is from the one that best fits the ground truth (0 = perfect).
- **ADD-S**: `0.5 * (mean over predicted points of the distance to the nearest ground-truth point + mean over ground-truth points of the distance to the nearest predicted point)`, divided by the diameter of the posed ground-truth point cloud (its largest pairwise distance).
- **ADD-S@0.1**: 1 if ADD-S < 0.1, else 0; reported as the fraction of samples.

A "full failure" in the result tables is a sample with 3D IoU <= 0.01, i.e. the posed prediction does not overlap the ground-truth box.
