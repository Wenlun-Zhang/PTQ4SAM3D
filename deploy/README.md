# The Acceleration Inference Engine (`deploy/`)

The quantized SAM 3D Objects runs as a real integer model: every quantized linear layer is an INT4 / INT8 tensor-core GEMM (CUTLASS), the dense self-attention of the sparse-structure generator uses an INT8 Q·Kᵀ kernel, quantization is fused into the producing LayerNorm / adaLN / GELU kernels, and the two generators replay as CUDA graphs. Everything else of the SAM 3D Objects pipeline (condition embedders, depth model, sparse convolutions, decoders) runs unmodified. A deployed model is one safetensors file per bit-width (top-level README, Section 4.1), loaded through the pipeline's own `Inference` entry point.

All commands below are run from the root of this repository in the `ptq4sam3d` environment (`installation/installation.md`); one process uses one GPU (`CUDA_VISIBLE_DEVICES`).

The CUTLASS extension is compiled the first time a deployed layer is created (about one minute, cached under `~/.cache/ptq4sam3d_cutlass_int4`); DINOv2 (torch.hub) and MoGe (Hugging Face hub) are downloaded on first use. The FP checkpoints of SAM 3D Objects are needed only to pack a run (Section 3), not to run a deployed file.

Supported GPUs: the engine is validated on the RTX A6000 (`sm_86`), the RTX 3090 (`sm_86`) and the RTX 5090 (`sm_120`); the environment of the latter two is in `installation/installation.md`, section 3.2. On GPUs with INT4 tensor cores (`sm_80` / `sm_86` / `sm_89`) the W4A4 layers run CUTLASS's INT4 × INT4 instance; on `sm_90` and newer, which have none, they run its INT8 × INT8 instance with the same integer results, and the W4A4 model then keeps its int8 weight codes on the GPU instead of the packed 4-bit ones (about 0.6 GiB more). The choice is automatic. The first run of the Triton kernels compiles their autotuning configurations, so the first call of a deployed model, and the first run of `test_int8_attn.py`, take longer.

## 1. Run a deployed file on a benchmark

Download the quantized weights into `./deploy/checkpoints/` as described in the top-level README, Section 4.1, then:

```bash
CUDA_VISIBLE_DEVICES=0 python ./deploy/infer/run.py \
--model ./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors \
--dataset sa3dao \
--data_root ./dataset/sa3dao \
--out_dir ./run_quant_w4a4_sa3dao
```

`--dataset adt --data_root ./dataset/adt` runs the ADT benchmark. Predictions are written per sample to `<out_dir>/predictions/<sample_id>/` (`glb.glb`, `splat.ply`, `output_summary.json` with rotation / translation / scale, `run_info.json`, `DONE`); samples with a `DONE` marker are skipped on a re-run. `--num_shards <N> --shard_idx <K>` split the test split across processes (sample `i` goes to shard `i mod N`), all writing to the same `--out_dir`; `--pointmap dataset|moge` (default `dataset`) feeds the dataset's point map or lets the pipeline estimate it. The defaults run the deployed model as evaluated; `python ./deploy/infer/run.py --help` lists the engine switches.

A quick one-sample check (`--num_shards 100 --shard_idx 1` selects the second test sample; the floating-point model on the same sample for comparison):

```bash
CUDA_VISIBLE_DEVICES=0 python ./deploy/infer/run.py \
--model ./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors \
--dataset sa3dao --data_root ./dataset/sa3dao --out_dir ./check_quant --num_shards 100 --shard_idx 1
CUDA_VISIBLE_DEVICES=0 python ./solver/run_ptq4sam3d.py \
--stage fp --dataset sa3dao --data_root ./dataset/sa3dao --out_dir ./check_fp --num_shards 100 --shard_idx 1
```

The deployed model agrees with the fake-quantized model of the solver bit for bit or to fp16 noise layer by layer, unit by unit and over a whole backbone call (Section 4), but a full pipeline run is not bit-identical to it: the integer attention kernel and the GEMM accumulation order differ, and the 25 diffusion steps amplify the difference. The accuracy numbers of the paper are those of the fake-quantized model (top-level README, Section 6.4). Stage 2 (the sparse latent) is not bit-reproducible from run to run, for the FP and the deployed model alike.

## 2. Python API

The loaded model exposes the SAM 3D Objects `Inference` API unchanged, so it drops into any code written for the original pipeline:

```python
import sys; sys.path.insert(0, "..")          # the directory that contains ptq4sam3d/
from ptq4sam3d.deploy.infer import load_packed

inference, meta = load_packed("./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors")
output = inference(image, mask, seed=42, pointmap=pointmap)   # image: RGB array, mask: binary mask; pointmap optional (MoGe otherwise)
```

`load_packed(file, backend="cutlass", attention="int8", fusion=True, graph=True, release_reference_weights=True, config=None)` takes the same switches as `run.py` (the defaults are the deployed model as evaluated); `config` overrides the pipeline yaml (default `deploy/config/pipeline.yaml`); `meta` is the file's metadata (the quantization configuration, the source run, the layer tables). The pipeline is built from the configs under `deploy/config/`: every checkpoint it asks for is served from the file, the condition embedders' trained parts load into the modules the pipeline requests (their DINOv2 backbones come from torch.hub), and the five quantized models are instantiated from their yaml with the file's quantization structure, fitted with integer layers, loaded strictly and completed with the integer attention ops, fused blocks and CUDA graphs. Loading takes one to two minutes (imports, model construction, DINOv2 / MoGe from their caches, graph capture on the first call). The attention backends are read from the environment when `sam3d_objects` is imported (`ATTN_BACKEND`, `SPARSE_ATTN_BACKEND`); `run.py` sets them from `--fp_attention` / `--sparse_attention`.

## 3. Pack your own run

A finished quantization run (top-level README, Section 6: `calibrated_state.pt` + `recon_weights/` with every unit's checkpoint) is packed once into one safetensors file; packing needs the FP checkpoints under `sam-3d-objects/checkpoints/hf` for the condition embedders' trained parts.

```bash
CUDA_VISIBLE_DEVICES=0 python ./deploy/infer/pack.py \
--run_dir ./work_w4a4_sa3dao \
--q_config ./exp/w4a4.yaml \
--out ./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors
```

The script loads the run as the solver's inference stage does, converts the five quantized models (reparameterisations folded, weights exported to integer codes) and writes the file (about 4 minutes on one GPU; it prints a size table). The three released files (top-level README, Section 4.1) were packed this way from the final runs of the paper (CSR + GPR + AdaRound, `./exp/w4a4.yaml` / `w4a8.yaml` / `w8a8.yaml`); their results are the "Final" rows of the result tables. The file holds, per model, the integer weight codes (4-bit packed two per byte, 8-bit as int8), per-channel scales / zero points / column sums, biases, folded input scales, clip ratios and the model's FP tensors (fp16 where lossless) under `<model>/<key>`, plus the condition embedders' trained parts under `<model>/@ckpt/<key>`; the header carries the quantization yaml, the source run and the layer tables. Not in the file: the DINOv2 backbones (byte-identical to the public torch.hub weights, verified at packing time), MoGe, and the configs (`deploy/config/`). Sizes: 1.93 GiB (W4A4, W4A8), 2.57 GiB (W8A8) against 11.60 GiB of original checkpoints.

## 4. Tests

All on one GPU, from the repository root. They pin the fake-quant arithmetic bit-exactly: run them after any change to the quantizers, kernels or converter.

| command | checks | time |
|---|---|---|
| `python ./deploy/tests/test_numerics.py --quick` | every GEMM backend vs the fake-quant layer and an fp64 oracle, all bit pairs | ~2 min |
| `python ./deploy/tests/test_qk_quant.py` | fused Q/K quantizer bit-exact vs the fake quantizer (fp16 / bf16 / fp32, 4 / 8 bit, clip ratio) | <1 min |
| `python ./deploy/tests/test_int8_attn.py` | integer attention: Q/K codes bit-exact, output vs fp64 and vs the simulated path, latency vs fp16 flash | ~3 min |
| `python ./deploy/tests/test_fused_producers.py` | fused LayerNorm / adaLN / GELU producers vs the separate ops + quantizer | ~1 min |
| `python ./deploy/tests/test_units_on_cache.py --q_config ./exp/w4a4.yaml --io_cache_path <IO_CACHE> --calibrated_state_path <WORK_ROOT>/calibrated_state.pt --recon_weights_path <WORK_ROOT>/recon_weights` | representative units on real cached activations: deployed vs fake-quant, unit latency | ~10 min |
| `python ./deploy/tests/test_backbone.py --q_config ./exp/w4a4.yaml --io_cache_path <WORK_ROOT> --recon_weights_path <WORK_ROOT>/recon_weights` | the whole ss backbone on captured denoising inputs: FP / fake-quant / deployed agreement, graph vs eager, ms per call | ~5 min |
| `python ./deploy/tests/test_pipeline_e2e.py --model ./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors --models fp,deployed --repeats 3` | one sample through the pipeline: wall time per stage, best of N | ~5 min |
| `python ./deploy/bench.py --bits 4,4` | layer latency at the model's (M, K, N) shapes, every backend | ~3 min |
