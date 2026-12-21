# Baselines

Post-training quantization baselines compared against PTQ4SAM3D on SAM 3D Objects, one directory per method. Every baseline quantizes the same modules at the same granularity as PTQ4SAM3D (per-token activations, per-channel weights, the main pipeline's quantizers), runs on the same SA-3DAO / ADT splits with the same calibration pool, and writes predictions that are scored by the main evaluator, so all numbers share one protocol.

All baselines use the `ptq4sam3d` environment and are run from the PTQ4SAM3D directory:

```bash
conda activate ptq4sam3d
cd /path/to/ptq4sam3d
```

- `smoothquant/`: SmoothQuant (Xiao et al., ICML 2023). Offline activation-to-weight scale migration, calibration only.
- `repq/`: RepQ-ViT (Li et al., ICCV 2023). Scale reparameterization of LayerNorm / softmax outputs, calibration only.
- `svdquant/`: SVDQuant (Li et al., ICLR 2025). Low-rank branch absorbing weight outliers + GPTQ on the residual.
- `veta/`: VETA-DiT (Xu et al., NeurIPS 2025). Variance-equalizing scaling + Hadamard rotation, GPTQ weights.
- `ptq4dit/`: PTQ4DiT (Wu et al., NeurIPS 2024). Channel-wise salience balancing with Spearman-guided calibration + AdaRound reconstruction.

Each directory holds `exp/w4a4.yaml`, `w4a8.yaml`, `w8a8.yaml` (the main pipeline's `a_qconfig` / `w_qconfig` plus the method's own block), `quantization/` (the method) and `solver/run_<method>.py` (the stage runner). The methods never modify the main code: they rewrite a freshly built FP model offline and hand it to the unmodified PTQ4SAM3D pipeline with every CSR / GPR switch off. The plain-PTQ baseline of the paper needs no code of its own: it is the main pipeline with the `ptq4sam3d:` block removed from the quantization yaml.

Every runner takes `--stage`, `--dataset sa3dao|adt`, `--data_root <DATA_ROOT>`, `--q_config <yaml>`, `--run_dir <WORK_ROOT>`; the `infer` stage adds `--out_dir <OUTPUT_ROOT>` and the `--num_shards` / `--shard_idx` split of the top-level README. Score a finished run with:

```bash
python ./solver/evaluate_ptq4sam3d.py --dataset sa3dao --data_root <DATA_ROOT> --exp_root <OUTPUT_ROOT>
```
