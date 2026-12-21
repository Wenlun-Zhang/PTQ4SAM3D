# RepQ-ViT

RepQ-ViT (Li et al., *RepQ-ViT: Scale Reparameterization for Post-Training Quantization of Vision Transformers*, ICCV 2023) on SAM 3D Objects: the per-channel scale and shift that the bit-width calls for at the inputs of the LayerNorm- / adaLN-fed linears are reparameterized into the norm's affine parameters and the following weights, so that the activation quantizer only needs one per-tensor range. Calibration only, no reconstruction.

## Config

```text
./baseline/repq/exp/w4a4.yaml
./baseline/repq/exp/w4a8.yaml
./baseline/repq/exp/w8a8.yaml
```

`repq` fields:

- `scope`: `all`, or a list of the models to reparameterize.

## Run

The example below reproduces RepQ-ViT W4A4 on SA-3DAO. `./dataset/sa3dao` is the dataset directory, `./work_repq/w4a4` the working directory of this bit configuration, `./run_repq_w4a4_sa3dao` the prediction directory. The reparameterization depends on the bit-width, so every step is per bit configuration. ADT only changes `--dataset adt --data_root ./dataset/adt`.

Step 1, reparameterization factors. Collects the per-channel ranges at the inputs of the LayerNorm- / adaLN-fed linears over the calibration pool, derives the W4A4 scale / shift and writes them to `./work_repq/w4a4/repq_factors.pt`.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/repq/solver/run_repq.py \
--stage factors \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/repq/exp/w4a4.yaml \
--run_dir ./work_repq/w4a4
```

Step 2 (optional), verification. Rebuilds the FP model with the factors folded in and checks on one sample that it reproduces the original model.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/repq/solver/run_repq.py \
--stage verify \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/repq/exp/w4a4.yaml \
--run_dir ./work_repq/w4a4
```

Step 3, calibration. Quantizes the reparameterized model and calibrates the quantizer ranges; writes `./work_repq/w4a4/calibrated_state.pt`.

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/repq/solver/run_repq.py \
--stage calibrate \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/repq/exp/w4a4.yaml \
--run_dir ./work_repq/w4a4
```

Step 4, inference. Runs the calibrated model on the test split; predictions go to `./run_repq_w4a4_sa3dao/predictions/` (`--num_shards` / `--shard_idx` split the split across GPUs).

```bash
CUDA_VISIBLE_DEVICES=0 python ./baseline/repq/solver/run_repq.py \
--stage infer \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--q_config ./baseline/repq/exp/w4a4.yaml \
--run_dir ./work_repq/w4a4 \
--out_dir ./run_repq_w4a4_sa3dao
```

Step 5, evaluation, with the main evaluator:

```bash
python ./solver/evaluate_ptq4sam3d.py \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--exp_root ./run_repq_w4a4_sa3dao
```
