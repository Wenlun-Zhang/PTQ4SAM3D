# PTQ4DiT

PTQ4DiT (Wu et al., *PTQ4DiT: Post-training Quantization for Diffusion Transformers*, NeurIPS 2024) on SAM 3D Objects: channel-wise salience balancing (`s_j = (max|X_j| / max|W_j|)^½`, folded into the weights and divided out of the inputs) with Spearman-ρ-guided salience calibration over the calibration calls, followed by AdaRound reconstruction with the main pipeline's settings. The balancing is applied to the shape stream of `ss_generator` only; this coverage is fixed in `quantization/ptq4dit.py`.

## Config

```text
./baseline/ptq4dit/exp/w4a4.yaml
./baseline/ptq4dit/exp/w4a8.yaml
./baseline/ptq4dit/exp/w8a8.yaml
```

Besides `a_qconfig` / `w_qconfig` the yamls carry the main pipeline's `recon` section (AdaRound). `ptq4dit` fields:

- `roles`: the balanced linears, from `qkv`, `proj`, `fc1`, `cross_kv`.
- `ssc`: Spearman-guided salience calibration (`false` = plain max over the calibration calls).

## Run

The example below reproduces PTQ4DiT W4A4 on SA-3DAO. `./dataset/sa3dao` is the dataset directory, `./work_ptq4dit` the working directory of the baseline, `./run_ptq4dit_w4a4_sa3dao` the prediction directory. The other bit configurations only change the yaml and the per-bit directories; ADT only changes `--dataset adt --data_root ./dataset/adt`.

Step 1, balancing scales. Computes the channel-wise salience-balancing scales from the calibration pool and writes them to `./work_ptq4dit/ptq4dit_factors.pt`. The scales do not depend on the bit-width and run once.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/ptq4dit/solver/run_ptq4dit.py \
--stage balance \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/ptq4dit/exp/w4a4.yaml \
--run_dir ./work_ptq4dit
```

Step 2 (optional), verification. Rebuilds the FP model with the scales folded in and checks on one sample that it reproduces the original model.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/ptq4dit/solver/run_ptq4dit.py \
--stage verify \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/ptq4dit/exp/w4a4.yaml \
--run_dir ./work_ptq4dit
```

Step 3, calibration. Quantizes the balanced model with the W4A4 configuration and calibrates the quantizer ranges; writes `./work_ptq4dit/w4a4/calibrated_state.pt`.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/ptq4dit/solver/run_ptq4dit.py \
--stage calibrate \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/ptq4dit/exp/w4a4.yaml \
--run_dir ./work_ptq4dit/w4a4 \
--factors ./work_ptq4dit/ptq4dit_factors.pt
```

Step 4, reconstruction. AdaRound-trains every quantized unit. The training data is the FP IO cache written by the main pipeline's cache stage: the cache is a property of the floating-point model, independent of the bit-width and of the baseline, so it is reused as is through `--io_cache_path`. Checkpoints go to `./work_ptq4dit/w4a4/recon_weights/`; split the units across GPUs with `--recon_module_shards` / `--recon_module_shard_idx` as in the top-level README.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/ptq4dit/solver/run_ptq4dit.py \
--stage recon \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/ptq4dit/exp/w4a4.yaml \
--run_dir ./work_ptq4dit/w4a4 \
--factors ./work_ptq4dit/ptq4dit_factors.pt \
--io_cache_path ./cache_sa3dao
```

Step 5, inference. Loads the calibrated state and the reconstructed checkpoints (checked against the same cache) and runs the model on the test split; predictions go to `./run_ptq4dit_w4a4_sa3dao/predictions/` (`--num_shards` / `--shard_idx` split the split across GPUs; `--weights calibrated` would skip the reconstruction).

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/ptq4dit/solver/run_ptq4dit.py \
--stage infer \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/ptq4dit/exp/w4a4.yaml \
--run_dir ./work_ptq4dit/w4a4 \
--factors ./work_ptq4dit/ptq4dit_factors.pt \
--io_cache_path ./cache_sa3dao \
--out_dir ./run_ptq4dit_w4a4_sa3dao
```

Step 6, evaluation, with the main evaluator:

```bash
python ./solver/evaluate_ptq4sam3d.py \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--exp_root ./run_ptq4dit_w4a4_sa3dao
```
