<div align="center">

# PTQ4SAM3D: Post-Training Quantization for 3Dfying Anything Model

**Wenlun Zhang**<sup>1</sup> &emsp;
**Yunshan Zhong**<sup>2</sup> &emsp;
**Zihao Ding**<sup>1</sup> &emsp;
**Zhen Xu**<sup>1</sup> &emsp;
**Xinghao Lu**<sup>1</sup> &emsp;
**Kentaro Yoshioka**<sup>1</sup>

<sup>1</sup> **Keio University** <br>
<sup>2</sup> **Hainan University** <br>

<a href="https://arxiv.org/abs/2612.35145"><img src="https://img.shields.io/badge/Paper-arXiv-red"></a>

</div>

<div align="center">

![PTQ4SAM3D overview](asset/PTQ4SAM3D.png)

</div>

## 1. Abstract

Despite its remarkable 3D object reconstruction capabilities, SAM3D incurs substantial computational costs that hinder practical deployment. Post-Training Quantization (PTQ) offers a promising solution, yet existing methods exhibit considerable performance degradation. Our investigation reveals two distinctive quantization challenges: distributional heterogeneity within the Mixture-of-Transformers architecture and nonuniform geometric sensitivity to quantization errors. To address these challenges, we propose PTQ4SAM3D, an architecture- and geometry-aware PTQ framework. Cross-Stream Reparameterization (CSR) reconciles the distinct scaling requirements of the shape and pose streams and balances heterogeneous query and key distributions through equivalent transformations at no additional inference cost. Geometry-Preserving Reconstruction (GPR) incorporates geometric information into block-wise reconstruction to prioritize boundary feature fidelity and preserve local feature contrasts. Extensive experiments across two datasets demonstrate the consistent superiority of PTQ4SAM3D across varying quantization precisions and baselines. Our GPU acceleration engine further achieves up to 1.72x end-to-end speedup over FP16 inference on the NVIDIA RTX 5090.

## 2. Environment Settings

All experiments are conducted on NVIDIA A6000 GPUs (48GB VRAM each). Every stage runs on a single GPU; the reconstruction and inference stages can be split across several GPUs by running one process per GPU, as shown below. `<GPU_ID>` selects the GPU device through `CUDA_VISIBLE_DEVICES`. The inference engine of Section 4 and the floating-point baseline also run on the NVIDIA RTX 5090 (32GB VRAM) and the NVIDIA RTX 3090 (24GB VRAM).

PTQ4SAM3D is installed next to an unmodified checkout of [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects) and uses that repository's environment plus Triton 3.3.1 (on the RTX 5090 and RTX 3090, a CUDA 12.8 build of it). Please refer to the [Installation Guideline](installation/installation.md) for the complete setup (code, environment, checkpoints, datasets).

```
conda activate ptq4sam3d
```

All commands are run from the PTQ4SAM3D directory (the clone of this repository, which contains the `sam-3d-objects/` checkout). Every command is written for SA-3DAO; for ADT, replace `--dataset sa3dao` by `--dataset adt` and `<DATA_ROOT>` by the ADT dataset directory.

## 3. Dataset Preparation

Please follow [dataset/dataset.md](dataset/dataset.md) to download the data and build the dataset directories. Each dataset directory holds the test split and a calibration pool disjoint from it; its path is passed to every command below as `<DATA_ROOT>`. The default location is `./dataset/sa3dao` and `./dataset/adt`.

## 4. Deploy Quantized SAM3D Models on Inference Engine

This section is the shortest path to our quantized SAM 3D Objects: download one weight file, run it. Nothing from Sections 4–7 is needed. The quantized model is run by our inference engine under `./deploy`, which replaces every quantized linear layer by an INT4 / INT8 tensor-core GEMM and the dense attention by an INT8 Q·Kᵀ kernel inside the unmodified SAM 3D Objects pipeline; the engine, the Python API and the packing of your own runs are documented in [deploy/README.md](deploy/README.md).

### 4.1 Download the quantized weights

One file per configuration (safetensors). Each file holds the five quantized models as integer weight codes plus the trained parts of the condition embedders; the DINOv2 backbones and the MoGe depth model are downloaded by the code on first use, and the pipeline configs are part of this repository (`./deploy/config/`). The official FP checkpoints are **not** required to run a quantized model.

| configuration | file | size | SHA-256 | download |
|---|---|---|---|---|
| W4A4 (`./exp/w4a4.yaml`) | `sam3d_object_ptq4sam3d_w4a4.safetensors` | 1.93 GiB | `30c800834f2e0241fdffb7ee2957b6bc9deb0b193318c7442d773fa6a8cd9feb` | [Google Drive](https://drive.google.com/file/d/1kGmv7kzdHByrDmPZ0SMTzrWULWPD65wY/view?usp=drive_link) |
| W4A8 (`./exp/w4a8.yaml`) | `sam3d_object_ptq4sam3d_w4a8.safetensors` | 1.93 GiB | `1e43e25834e674a8e6ea5deabd74467f7944402b5942dff0c231b5c75636d3ae` | [Google Drive](https://drive.google.com/file/d/1r7jxKBypMMeIXcO7UDByV4NlZ-koDwtf/view?usp=drive_link) |
| W8A8 (`./exp/w8a8.yaml`) | `sam3d_object_ptq4sam3d_w8a8.safetensors` | 2.57 GiB | `fb730e57361dd756c15cb8274efbf18f32faf5fda6e5ae6c328a308739753a35` | [Google Drive](https://drive.google.com/file/d/1oK_7WGUTj_ELRdVwPjp4Ymt2-ke23h0S/view?usp=drive_link) |

Put the files under `./deploy/checkpoints/`. From the command line:

```
pip install gdown
gdown 1kGmv7kzdHByrDmPZ0SMTzrWULWPD65wY -O ./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors
gdown 1r7jxKBypMMeIXcO7UDByV4NlZ-koDwtf -O ./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a8.safetensors
gdown 1oK_7WGUTj_ELRdVwPjp4Ymt2-ke23h0S -O ./deploy/checkpoints/sam3d_object_ptq4sam3d_w8a8.safetensors
sha256sum ./deploy/checkpoints/*.safetensors
```

### 4.2 Quantized inference on a benchmark

Runs a quantized model on the test split of a dataset (Section 3) and writes the predictions to `--out_dir`, in the same layout as the floating-point baseline (Section 5). For example, the W4A4 model on SA-3DAO:

```
CUDA_VISIBLE_DEVICES=0 python ./deploy/infer/run.py \
--model ./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--out_dir ./run_quant_w4a4_sa3dao
```

`--dataset adt --data_root ./dataset/adt` runs ADT. The Python API is described in [deploy/README.md](deploy/README.md); the predictions are scored as in Section 7.

### 4.3 Inference speed

Mean wall time per sample on the SA-3DAO test split (100 samples after one warm-up sample, the whole pipeline from the input image to the decoded outputs, one GPU), and the speed-up over the floating-point model on the same GPU:

| **Model** | **RTX A6000: Time / Sample** | **RTX A6000: Speed-Up** | **RTX 3090: Time / Sample** | **RTX 3090: Speed-Up** | **RTX 5090: Time / Sample** | **RTX 5090: Speed-Up** |
|-----------|------------------------------|-------------------------|-----------------------------|------------------------|-----------------------------|------------------------|
| **FP16**  | 13.05 s                      | 1.00×                   | 15.34 s                     | 1.00×                  | 7.86 s                      | 1.00×                  |
| **W4A4**  | 8.29 s                       | 1.57×                   | 9.33 s                      | 1.64×                  | 4.56 s                      | 1.72×                  |
| **W4A8**  | 9.11 s                       | 1.43×                   | 9.94 s                      | 1.54×                  | 4.60 s                      | 1.71×                  |
| **W8A8**  | 9.19 s                       | 1.42×                   | 10.02 s                     | 1.53×                  | 4.59 s                      | 1.71×                  |

For GPU inference we recommend the W8A8 model: it is nearly lossless with respect to the floating-point model and gives a reasonable speed-up on every GPU we tested (1.42× on the RTX A6000, 1.53× on the RTX 3090, 1.71× on the RTX 5090). On GPUs the lower bit-widths add little speed on top of it: W4A4 is 7–11% faster than W8A8 on GPUs with INT4 tensor cores (the RTX A6000 and RTX 3090) and runs at INT8 speed on newer GPUs that have none (the RTX 5090). We expect the lower bit-widths to pay off more on hardware that executes low-bit arithmetic natively, such as FPGAs and other edge devices, and leave their further improvement and deployment there to future work.

## 5. Floating-Point Baseline

The baseline runs the original floating-point SAM 3D Objects on the test split. No quantization is involved; every quantized run is compared to it.

```
CUDA_VISIBLE_DEVICES=<GPU_ID> python ./solver/run_ptq4sam3d.py \
--stage fp \
--dataset <DATASET> \
--data_root <DATA_ROOT> \
--out_dir <OUTPUT_ROOT>
```

`<DATASET>` is `sa3dao` or `adt`. `<OUTPUT_ROOT>` is the run directory; predictions are written to `<OUTPUT_ROOT>/predictions/<sample_id>/` and the same directory is scored in Section 7. `--pointmap` (default `dataset`) feeds the benchmark's own scene pointmap to the model, the paper setting; samples without one fall back to MoGe, and `--pointmap moge` always uses the pipeline's MoGe estimate.

The test split can be divided across GPUs with `--num_shards <N>` and `--shard_idx <K>` (sample `i` goes to shard `i mod N`), all processes writing to the same `<OUTPUT_ROOT>`. Samples that already hold a `DONE` marker are skipped, so an interrupted run is simply re-launched with the same command.

For example, the SA-3DAO baseline on two GPUs:

```
CUDA_VISIBLE_DEVICES=0 python ./solver/run_ptq4sam3d.py \
--stage fp \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--out_dir ./run_fp_sa3dao \
--num_shards 2 \
--shard_idx 0

CUDA_VISIBLE_DEVICES=1 python ./solver/run_ptq4sam3d.py \
--stage fp \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--out_dir ./run_fp_sa3dao \
--num_shards 2 \
--shard_idx 1
```

## 6. Run PTQ4SAM3D Quantization

This section reproduces our quantized models from scratch (the released files of Section 4 are the result of these four stages, packed as in Section 8). A quantized run is four stages, executed in order, that use two directories: `<IO_CACHE>` holds the floating-point IO cache of a dataset, written once by the cache stage and shared by every quantization configuration; `<WORK_ROOT>` is the working directory of one configuration (its calibrated state and reconstruction checkpoints). `<Q_CONFIG>` is a quantization configuration from `./exp/`. Calibration data always come from the dataset's calibration pool (`manifests/calibration.json`, disjoint from the test split); the draw uses the run seed 42.

### 6.1 IO Cache

The cache stage draws calibration samples, runs the floating-point model on them and stores the inputs and outputs of every reconstruction unit. The cache depends only on the floating-point model, so it is built once per dataset and reused by every configuration.

```
CUDA_VISIBLE_DEVICES=<GPU_ID> python ./solver/run_ptq4sam3d.py \
--stage cache \
--dataset <DATASET> \
--data_root <DATA_ROOT> \
--q_config <Q_CONFIG> \
--io_cache_path <IO_CACHE> \
--sample_num <NUM_SAMPLES> \
--sample_steps <NUM_STEPS>
```

`<NUM_SAMPLES>` (default 8) is the number of pool samples drawn. `<NUM_STEPS>` (default 16) is the number of forward calls stored per sample per unit, spread evenly over the sample's diffusion trajectory with the first and last call always kept (an ss_generator block makes 44 calls per sample: 25 steps, 19 of them doubled by classifier-free guidance; a slat block makes 38). The cache therefore holds `NUM_SAMPLES x NUM_STEPS` entries per unit. `--q_config` is only used here to enumerate the units, which are the same for every configuration. The same runs record the boundary token masks the GPR loss uses (`boundary_masks.pt`); `--skip_masks` leaves them out. The stage writes `<IO_CACHE>/cache_samples.json` (the drawn ids and settings), `metadata.json`, `modules/` and `boundary_masks.pt`.

For example:

```
CUDA_VISIBLE_DEVICES=0 python ./solver/run_ptq4sam3d.py \
--stage cache \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./exp/w4a4.yaml \
--io_cache_path ./cache_sa3dao \
--sample_num 8 \
--sample_steps 16
```

### 6.2 Calibration

The calibration stage builds the quantized model from `<Q_CONFIG>` and calibrates it on the cache's samples and kept calls: when the configuration enables them, the CSR reparameterisations (AdaLN / RMS / LN) from full forward passes, then the weight-quantizer ranges and GPR's clip ratios from the IO cache. It writes `<WORK_ROOT>/calibrated_state.pt`, the calibrated ss_generator state plus every quantizer's parameters.

```
CUDA_VISIBLE_DEVICES=<GPU_ID> python ./solver/run_ptq4sam3d.py \
--stage calibrate \
--dataset <DATASET> \
--data_root <DATA_ROOT> \
--q_config <Q_CONFIG> \
--io_cache_path <IO_CACHE> \
--run_dir <WORK_ROOT>
```

For example:

```
CUDA_VISIBLE_DEVICES=0 python ./solver/run_ptq4sam3d.py \
--stage calibrate \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./exp/w4a4.yaml \
--io_cache_path ./cache_sa3dao \
--run_dir ./work_w4a4_sa3dao
```

### 6.3 Reconstruction

The reconstruction stage loads `calibrated_state.pt` and AdaRound-trains every quantized unit from the IO cache, saving one checkpoint per unit under `<WORK_ROOT>/recon_weights/`. It never runs inference.

```
CUDA_VISIBLE_DEVICES=<GPU_ID> python ./solver/run_ptq4sam3d.py \
--stage recon \
--dataset <DATASET> \
--data_root <DATA_ROOT> \
--q_config <Q_CONFIG> \
--io_cache_path <IO_CACHE> \
--run_dir <WORK_ROOT> \
--recon_module_shards <NUM_SHARDS> \
--recon_module_shard_idx <SHARD_ID>
```

`<NUM_SHARDS>` (default 1) splits the units into that many shards, balanced by cached-IO size, and `<SHARD_ID>` (0-based) selects the shard this process trains; run one process per GPU. Units that already have a checkpoint are skipped, so an interrupted stage is simply re-run with the same command.

For example, the first of four shards on GPU 0:

```
CUDA_VISIBLE_DEVICES=0 python ./solver/run_ptq4sam3d.py \
--stage recon \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./exp/w4a4.yaml \
--io_cache_path ./cache_sa3dao \
--run_dir ./work_w4a4_sa3dao \
--recon_module_shards 4 \
--recon_module_shard_idx 0
```

The other three shards run in parallel with the same command on their own GPUs, changing only `CUDA_VISIBLE_DEVICES` and `--recon_module_shard_idx` (1, 2, 3); all write to the same `recon_weights/`.

### 6.4 Quantized Inference (fake-quantized)

The inference stage loads `calibrated_state.pt` and every unit's checkpoint, then runs the fake-quantized model (every tensor rounded, clamped and dequantized; the GEMMs still in floating point) on the test split. The output options are the same as in Section 5. The real integer model of a run is obtained by packing it (Section 8) and running it with the engine (Section 4).

```
CUDA_VISIBLE_DEVICES=<GPU_ID> python ./solver/run_ptq4sam3d.py \
--stage infer \
--dataset <DATASET> \
--data_root <DATA_ROOT> \
--q_config <Q_CONFIG> \
--run_dir <WORK_ROOT> \
--out_dir <OUTPUT_ROOT> \
--num_shards <N> \
--shard_idx <K>
```

`--weights` (default `recon`) selects the weights: `recon` uses the calibrated state plus the reconstructed checkpoints, `calibrated` uses the calibrated state only (plain PTQ without reconstruction; Section 6.3 is then not needed). Every unit must have a checkpoint: an incomplete reconstruction is an error, so finish Section 6.3 first.

For example, on two GPUs:

```
CUDA_VISIBLE_DEVICES=0 python ./solver/run_ptq4sam3d.py \
--stage infer \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./exp/w4a4.yaml \
--run_dir ./work_w4a4_sa3dao \
--out_dir ./run_w4a4_sa3dao \
--num_shards 2 \
--shard_idx 0

CUDA_VISIBLE_DEVICES=1 python ./solver/run_ptq4sam3d.py \
--stage infer \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./exp/w4a4.yaml \
--run_dir ./work_w4a4_sa3dao \
--out_dir ./run_w4a4_sa3dao \
--num_shards 2 \
--shard_idx 1
```

## 7. Evaluation

After inference is complete, a run directory (the `<OUTPUT_ROOT>` of Section 4, 5 or 6.4) is scored with the metrics described in [dataset/dataset.md](dataset/dataset.md), Section 3:

```
python ./solver/evaluate_ptq4sam3d.py \
--dataset <DATASET> \
--data_root <DATA_ROOT> \
--exp_root <OUTPUT_ROOT> \
--groups <GROUPS>
```

`<GROUPS>` is a comma-separated subset of `shape,layout` (default both; ADT only has layout ground truth). `--layout_points` (default 50000) is the number of surface points per mesh for the layout metrics. `--dataset all` scores both datasets at once, with `--sa3dao_root` / `--adt_root` as the dataset directories and `<OUTPUT_ROOT>` a parent holding `sa3dao/` and `adt/`. The scoring is CPU-bound; run one experiment at a time.

For example:

```
python ./solver/evaluate_ptq4sam3d.py \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--exp_root ./run_w4a4_sa3dao \
--groups shape,layout
```

This writes `<OUTPUT_ROOT>/eval/shape_metrics{.csv,_summary.json}` (F1@0.01, vIoU, Chamfer, EMD) and `<OUTPUT_ROOT>/eval/layout_metrics{.csv,_summary.json}` (3D IoU, ICP-Rot., ADD-S, ADD-S@0.1).

## 8. Deployment: Packing Your Own Quantization Models

The released weight files of Section 4 are produced from finished quantized runs (Section 6) by `./deploy/infer/pack.py`. A run (`<WORK_ROOT>`: `calibrated_state.pt` + `recon_weights/`) is packed once into ONE safetensors file:

```
CUDA_VISIBLE_DEVICES=<GPU_ID> python ./deploy/infer/pack.py \
--run_dir <WORK_ROOT> \
--q_config <Q_CONFIG> \
--out ./deploy/checkpoints/sam3d_object_ptq4sam3d_<NAME>.safetensors
```

The script loads the run as the inference stage does, folds the reparameterisations, exports every quantized linear layer to integer codes and writes the file (about 4 minutes on one GPU; it prints a size table). Packing needs the official FP checkpoints under `./sam-3d-objects/checkpoints/hf` (Installation Guideline, section 4) for the trained parts of the condition embedders; the DINOv2 backbones are left out after verifying that they are identical to the public torch.hub weights, which the code loads at run time. For example:

```
CUDA_VISIBLE_DEVICES=0 python ./deploy/infer/pack.py \
--run_dir ./work_w4a4_sa3dao \
--q_config ./exp/w4a4.yaml \
--out ./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors
```

The file is then run exactly as in Section 4.2. The engine itself (kernels, integer attention, fused producers, CUDA graphs, tests) is documented in [deploy/README.md](deploy/README.md).

## License

PTQ4SAM3D builds on [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects): it contains modified SAM 3D Objects configuration files (`deploy/config/`), and the released quantized weights (Section 4.1) are derived from the SAM 3D Objects checkpoints. This repository and the released weights are therefore distributed under the [SAM License](LICENSE), the license of SAM 3D Objects. SAM 3D Objects, its checkpoints and the third-party packages installed by the [Installation Guideline](installation/installation.md) are not part of this repository and keep their own licenses.

## Acknowledgement

This work uses [SAM 3D Objects](https://github.com/facebookresearch/sam-3d-objects), including its model code and trained model weights, released by Meta under the SAM License. The quantized models presented in this repository are derived from the SAM 3D Objects checkpoints.

## Citation

If you find this repo is useful, please cite our paper. Thanks.

```bibtex
@article{zhang2026ptq4sam3d,
  title={PTQ4SAM3D: Post-Training Quantization for 3Dfying Anything Model},
  author={Zhang, Wenlun and Zhong, Yunshan and Ding, Zihao and Xu, Zhen and Lu, Xinghao and Yoshioka, Kentaro},
  journal={arXiv preprint arXiv:2612.35145},
  year={2026}
}
```
