# SVDQuant

SVDQuant (Li et al., *SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models*, ICLR 2025) on SAM 3D Objects: after SmoothQuant-style scaling, every weight is split into a 16-bit low-rank branch `L1 L2` that absorbs the outliers and a residual `R` that is quantized with GPTQ. For a fair comparison with PTQ4SAM3D the low-rank branch is added only where PTQ4SAM3D reparameterizes (`ss_generator`'s attention and MLP input projections); this coverage is fixed in `quantization/svdquant.py`, not in the yaml.

## Config

```text
./baseline/svdquant/exp/w4a4.yaml
./baseline/svdquant/exp/w4a8.yaml
./baseline/svdquant/exp/w8a8.yaml
```

`svdquant` fields:

- `rank`: rank of the low-rank branch (32).
- `alpha`: SmoothQuant migration strength of the preceding scaling (0.5).
- `residual`: `gptq` (default) or `rtn` for the residual weights.
- `gptq`: `block_size`, `damp`, `act_order` of the GPTQ solver.
- `smooth_out_proj`: also scale the attention output projections.
- `lowrank_dtype`: storage dtype of the low-rank factors (`fp16`).

## Run

The example below reproduces SVDQuant W4A4 on SA-3DAO. `./dataset/sa3dao` is the dataset directory, `./work_svdquant` the working directory of the baseline, `./run_svdquant_w4a4_sa3dao` the prediction directory. The other bit configurations only change the yaml and the per-bit directories; ADT only changes `--dataset adt --data_root ./dataset/adt`.

Step 1, decomposition. Computes the smoothing scales and the rank-32 low-rank branch of every covered weight and writes them to `./work_svdquant/svd_factors.pt`. This does not depend on the bit-width and runs once.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/svdquant/solver/run_svdquant.py \
--stage svd \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/svdquant/exp/w4a4.yaml \
--run_dir ./work_svdquant
```

Step 2 (optional), verification. Rebuilds the FP model with the low-rank branches attached and checks on one sample that it reproduces the original model.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/svdquant/solver/run_svdquant.py \
--stage verify \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/svdquant/exp/w4a4.yaml \
--run_dir ./work_svdquant
```

Step 3, calibration. Quantizes the residual weights with GPTQ (`residual: gptq`) and calibrates the activation quantizers; writes `./work_svdquant/w4a4/calibrated_state.pt`.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/svdquant/solver/run_svdquant.py \
--stage calibrate \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/svdquant/exp/w4a4.yaml \
--run_dir ./work_svdquant/w4a4 \
--factors ./work_svdquant/svd_factors.pt
```

Step 4, inference. Runs the calibrated model on the test split; predictions go to `./run_svdquant_w4a4_sa3dao/predictions/` (`--num_shards` / `--shard_idx` split the split across GPUs).

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/svdquant/solver/run_svdquant.py \
--stage infer \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/svdquant/exp/w4a4.yaml \
--run_dir ./work_svdquant/w4a4 \
--factors ./work_svdquant/svd_factors.pt \
--out_dir ./run_svdquant_w4a4_sa3dao
```

Step 5, evaluation, with the main evaluator:

```bash
python ./solver/evaluate_ptq4sam3d.py \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--exp_root ./run_svdquant_w4a4_sa3dao
```
