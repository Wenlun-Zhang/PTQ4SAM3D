# SmoothQuant

SmoothQuant (Xiao et al., *SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models*, ICML 2023) on SAM 3D Objects: per-channel scales `s = max|X|^α / max|W|^(1-α)` from calibration activations are folded into the weights (`W diag(s)`) and divided out of the inputs at run time; the scaled model is then calibrated by the main pipeline. Calibration only, no reconstruction.

## Config

```text
./baseline/smoothquant/exp/w4a4.yaml
./baseline/smoothquant/exp/w4a8.yaml
./baseline/smoothquant/exp/w8a8.yaml
```

`smoothquant` fields:

- `alpha`: migration strength α (0.5).
- `scope`: `all`, or a list of the models to smooth (`ss_generator`, `slat_generator`, `slat_decoder_gs`, `slat_decoder_mesh`).

## Run

The example below reproduces SmoothQuant W4A4 on SA-3DAO. `./dataset/sa3dao` is the dataset directory, `./work_smoothquant` the working directory of the baseline, `./run_smoothquant_w4a4_sa3dao` the prediction directory. The other bit configurations only change the yaml and the per-bit directories; ADT only changes `--dataset adt --data_root ./dataset/adt`.

Step 1, smoothing factors. Computes the per-channel scales from the calibration pool and writes them to `./work_smoothquant/smooth_factors.pt`. The scales do not depend on the bit-width, so this step runs once for all three configurations.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/smoothquant/solver/run_smoothquant.py \
--stage smooth \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/smoothquant/exp/w4a4.yaml \
--run_dir ./work_smoothquant
```

Step 2 (optional), verification. Rebuilds the FP model with the scales folded in and checks on one sample that it reproduces the original model.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/smoothquant/solver/run_smoothquant.py \
--stage verify \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/smoothquant/exp/w4a4.yaml \
--run_dir ./work_smoothquant
```

Step 3, calibration. Quantizes the smoothed model with the W4A4 configuration and calibrates the quantizer ranges; writes `./work_smoothquant/w4a4/calibrated_state.pt`.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/smoothquant/solver/run_smoothquant.py \
--stage calibrate \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/smoothquant/exp/w4a4.yaml \
--run_dir ./work_smoothquant/w4a4 \
--factors ./work_smoothquant/smooth_factors.pt
```

Step 4, inference. Runs the calibrated model on the test split; predictions go to `./run_smoothquant_w4a4_sa3dao/predictions/`. Split the split across GPUs with `--num_shards` / `--shard_idx` as in the top-level README.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/smoothquant/solver/run_smoothquant.py \
--stage infer \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/smoothquant/exp/w4a4.yaml \
--run_dir ./work_smoothquant/w4a4 \
--factors ./work_smoothquant/smooth_factors.pt \
--out_dir ./run_smoothquant_w4a4_sa3dao
```

Step 5, evaluation, with the main evaluator:

```bash
python ./solver/evaluate_ptq4sam3d.py \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--exp_root ./run_smoothquant_w4a4_sa3dao
```
