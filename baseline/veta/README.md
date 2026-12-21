# VETA-DiT

VETA-DiT (Xu et al., *VETA-DiT: Variance-Equalized and Temporally Adaptive Quantization for Efficient 4-bit Diffusion Transformers*, NeurIPS 2025) on SAM 3D Objects: per-channel variance-equalizing scales `m` and a Hadamard rotation `T` are folded into the weights and applied to the inputs at run time, then the weights are quantized with GPTQ. As for SVDQuant, the scaling and rotation are applied only where PTQ4SAM3D reparameterizes (`ss_generator`'s attention and MLP input projections); this coverage is fixed in `quantization/veta.py`.

## Config

```text
./baseline/veta/exp/w4a4.yaml
./baseline/veta/exp/w4a8.yaml
./baseline/veta/exp/w8a8.yaml
```

`veta` fields:

- `alpha`: strength of the variance-equalizing scales (0.5).
- `kappa`: temperature of the incoherence weights over calibration calls (1.0).
- `weights`: `gptq` (default) or `rtn`.
- `gptq`: `block_size`, `damp`, `act_order` of the GPTQ solver.
- `hadamard_seed`: seed of the random Hadamard rotation.
- `factor_dtype`: storage dtype of `T` (`fp16`).
- `buffer_gb`: GPU budget of the transform stage's statistics buffers (`--buffer_gb` overrides it).

## Run

The example below reproduces VETA-DiT W4A4 on SA-3DAO. `./dataset/sa3dao` is the dataset directory, `./work_veta` the working directory of the baseline, `./run_veta_w4a4_sa3dao` the prediction directory. The other bit configurations only change the yaml and the per-bit directories; ADT only changes `--dataset adt --data_root ./dataset/adt`.

Step 1, transform. Collects the activation statistics over the calibration pool, computes the variance-equalizing scales and the Hadamard rotation of every covered weight and writes them to `./work_veta/veta_factors.pt`. This does not depend on the bit-width and runs once.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/veta/solver/run_veta.py \
--stage transform \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/veta/exp/w4a4.yaml \
--run_dir ./work_veta
```

Step 2 (optional), verification. Rebuilds the FP model with the transform folded in and checks on one sample that it reproduces the original model.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/veta/solver/run_veta.py \
--stage verify \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/veta/exp/w4a4.yaml \
--run_dir ./work_veta
```

Step 3, calibration. Quantizes the transformed weights with GPTQ (`weights: gptq`) and calibrates the activation quantizers; writes `./work_veta/w4a4/calibrated_state.pt`.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/veta/solver/run_veta.py \
--stage calibrate \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/veta/exp/w4a4.yaml \
--run_dir ./work_veta/w4a4 \
--factors ./work_veta/veta_factors.pt
```

Step 4, inference. Runs the calibrated model on the test split; predictions go to `./run_veta_w4a4_sa3dao/predictions/` (`--num_shards` / `--shard_idx` split the split across GPUs).

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/veta/solver/run_veta.py \
--stage infer \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/veta/exp/w4a4.yaml \
--run_dir ./work_veta/w4a4 \
--factors ./work_veta/veta_factors.pt \
--out_dir ./run_veta_w4a4_sa3dao
```

Step 5, evaluation, with the main evaluator:

```bash
python ./solver/evaluate_ptq4sam3d.py \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--exp_root ./run_veta_w4a4_sa3dao
```
