"""Pack a finished quantization run into ONE deployed checkpoint file.

    CUDA_VISIBLE_DEVICES=0 python ./deploy/infer/pack.py \
        --run_dir <WORK_ROOT> --q_config ./exp/w4a4.yaml \
        --out ./deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors

The file is a safetensors archive: the tensors of the five deployed models
plus a JSON metadata header. `deploy/infer/load.py` turns it back into the
runnable pipeline; the pipeline / model configs live in `deploy/config/`,
not in the file.

Tensor keys
    <model>/<key>            the deployed model's state after conversion
                             (IntLinear weight codes -- 4-bit packed two per
                             byte as `weight_q4`, 8-bit as int8 `weight_q` --
                             per-channel scales / zero points / column sums,
                             biases, folded input scales, clip ratios, every
                             FP tensor of the model, fp16 where lossless)
    <model>/@ckpt/<key>      tensors of the original checkpoint file that the
                             pipeline loads from the model's file besides the
                             model itself: the condition embedders' trained
                             parts (projection nets, pointmap embedder, ...)

Metadata header (strings; JSON where structured)
    format, version, created, source (run_dir, q_config, original checkpoints),
    qconfig (the run's quantization yaml), models (per deployed model: the
    IntLinear table, the integer-attention table, sizes), checkpoint (per
    model: the prefix of the model itself, the kept prefixes, the hub
    backbones that were left out and where they come from, the prefixes
    dropped as unused), not_included (what the file deliberately omits).

Not in the file (downloaded or built by the code at run time)
    * the DINOv2 backbones of the two condition embedders (4 x 1.13 GiB fp32
      in the original files): byte-identical to the public torch.hub weights
      `facebookresearch/dinov2 dinov2_vitl14_reg`, which `Dino.__init__`
      loads anyway; pack.py verifies the identity before leaving them out.
    * MoGe (depth): an HF hub download for the original and the deployed
      pipeline alike.
    * the ss_decoder copy stored in the original ss_generator.ckpt under
      `_base_models.decoder.` (no pipeline code reads it) and
      slat_decoder_gs_4 (only the `gaussian_4` decode format, never used).
    * the configs: `deploy/config/pipeline.yaml` + one yaml per model.

The run directory is loaded exactly as the solver's inference stage loads
it (quantized structure -> calibrated state -> reconstructed checkpoints),
the five quantized models are converted with `convert_quantized_layers`
(live D reparameterizations folded, weights exported to integer codes) and
their state is written out.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptq4sam3d.deploy import qparams as qp  # noqa: E402
from ptq4sam3d.deploy.convert import convert_quantized_layers  # noqa: E402
from ptq4sam3d.deploy.int_linear import IntLinear  # noqa: E402
from ptq4sam3d.quantization.utils_quant import quant_bounds  # noqa: E402

FILE_FORMAT = "ptq4sam3d-deployed-file"
VERSION = 2
DEPLOYED_MODELS = ("ss_generator", "slat_generator", "ss_decoder", "slat_decoder_gs", "slat_decoder_mesh")
CKPT_SEP = "/@ckpt/"
# the generators' files hold the generator under this prefix; the pipeline also
# loads the condition embedder from the same file (init_ss_condition_embedder)
MODEL_PREFIX = {"ss_generator": "_base_models.generator.", "slat_generator": "_base_models.generator."}
KEPT_PREFIXES = {"ss_generator": ("_base_models.condition_embedder.",), "slat_generator": ("_base_models.condition_embedder.",)}
# IntLinear buffers rebuilt by load.py (backend-specific layouts); not stored
_REBUILT_BUFFERS = ("weight_packed", "weight_int8_t", "weight_packed_cutlass")
_ATTENTION_QUANTIZERS = ("q_post_act_fake_quantize", "k_post_act_fake_quantize")
GiB = float(1 << 30)


def build_deployed_from_run(run_dir: Path, q_config: Path, backend: str = "cutlass"):
    """The fake-quant inference stage's loading path + conversion: returns
    (inference with the five deployed models, qconfig)."""
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference
    from ptq4sam3d.solver import recon as R
    from ptq4sam3d.solver.run_ptq4sam3d import build_inference, load_calibrated_state

    with open(q_config) as f:
        qconfig = yaml.safe_load(f)
    inference = build_inference()
    quantize_sam3d_inference(inference, qconfig)
    load_calibrated_state(inference, run_dir / "calibrated_state.pt")
    R.run_reconstruction(quant_inference=inference, qconfig=qconfig, io_cache_path=run_dir, module_names=None,
                         recon_weights_path=run_dir / "recon_weights", train_missing=False)
    for name in DEPLOYED_MODELS:
        print(f"[PACK] {name}:", end=" ", flush=True)
        convert_quantized_layers(inference._pipeline.models[name], backend=backend, verbose=True, attention="none", fuse_producers=False)
    return inference, qconfig


def _attention_config(module: nn.Module) -> dict | None:
    """Integer attention config of a dense attention wrapper (a module with
    the Q/K post quantizers and an `attention_op` slot), or None."""
    q_fq = getattr(module, _ATTENTION_QUANTIZERS[0], None)
    k_fq = getattr(module, _ATTENTION_QUANTIZERS[1], None)
    if q_fq is None or k_fq is None or not hasattr(module, "attention_op"):
        return None
    pairs = {s: (q_fq[s], k_fq[s]) for s in q_fq} if isinstance(q_fq, nn.ModuleDict) else {None: (q_fq, k_fq)}
    spec = None
    rho = {}
    for stream, (qf, kf) in pairs.items():
        sq, sk = qp.activation_quantizer_spec(qf), qp.activation_quantizer_spec(kf)
        this = (sq["bit"], sq["symmetric"])
        if this != (sk["bit"], sk["symmetric"]) or (spec is not None and this != spec):
            raise ValueError(f"Q / K quantizers of {type(module).__name__} differ in (bit, symmetric)")
        spec = this
        rho[stream] = (float(sq["rho"]), float(sk["rho"]))
    quant_min, quant_max = quant_bounds(*spec)
    return {"quant_min": int(quant_min), "quant_max": int(quant_max), "symmetric": bool(spec[1]), "rho": rho}


def serialize_model(model: nn.Module, name: str) -> tuple[dict[str, torch.Tensor], dict]:
    """(tensors, metadata) of one deployed model: its state after conversion
    and the tables load.py needs to rebuild it."""
    int_meta: dict[str, dict] = {}
    attn_meta: dict[str, dict] = {}
    for path, m in model.named_modules():
        if isinstance(m, IntLinear):
            if m.activation is not None:
                raise NotImplementedError(f"{name}.{path}: IntLinear with an activation module is not packed")
            int_meta[path] = {"w_bit": m.w_bit, "a_bit": m.a_bit, "a_symmetric": bool(m.a_symmetric), "a_rho": float(m.a_rho),
                              "in_features": m.in_features, "out_features": m.out_features,
                              "has_bias": m.bias is not None, "has_input_scale": m.input_scale is not None}
        cfg = _attention_config(m)
        if cfg is not None:
            attn_meta[path] = cfg
    state: dict[str, torch.Tensor] = {}
    int_bytes = fp_bytes = 0
    for key, t in model.state_dict().items():
        path, _, leaf = key.rpartition(".")
        t = t.detach().cpu().contiguous()
        if path in int_meta:
            if leaf in _REBUILT_BUFFERS:
                continue
            if leaf == "weight_q" and int_meta[path]["w_bit"] == 4 and t.shape[1] % 2 == 0:
                key, t = f"{path}.weight_q4", qp.pack_int4_halves(t).contiguous()
            int_bytes += t.numel() * t.element_size()
        else:
            if t.dtype == torch.float32 and torch.equal(t.half().float(), t):
                t = t.half()  # lossless: cast back by load_state_dict
            fp_bytes += t.numel() * t.element_size()
        state[key] = t.clone()
    meta = {"int_linear": int_meta, "attention": attn_meta,
            "sizes": {"integer_layers": int_bytes, "float_tensors": fp_bytes, "n_int_linear": len(int_meta), "n_attention": len(attn_meta)}}
    return state, meta


def _hub_backbones(config_path: Path) -> list[dict]:
    """The condition embedder's torch.hub backbones from a generator yaml:
    [{prefix (in the checkpoint file), repo, model, source}]."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    out = []
    embedders = cfg["module"]["condition_embedder"]["backbone"]["embedder_list"]
    for i, (spec, _) in enumerate(embedders):
        if str(spec.get("_target_", "")).endswith(".Dino"):
            out.append({"prefix": f"_base_models.condition_embedder.module_list.{i}.backbone.",
                        "repo": spec.get("repo_or_dir", "facebookresearch/dinov2"), "model": spec.get("dino_model", "dinov2_vitb14"),
                        "source": spec.get("source", "github")})
    return out


def _load_hub_state(hub: dict) -> dict:
    print(f"[PACK] torch.hub {hub['repo']} {hub['model']} (reference for the left-out backbone) ...", flush=True)
    m = torch.hub.load(repo_or_dir=hub["repo"], model=hub["model"], source=hub["source"], verbose=False)
    return {k: v.detach().cpu() for k, v in m.state_dict().items()}


def _checkpoint_tensors(name: str, original_ckpt: Path, config_path: Path, hub_cache: dict) -> tuple[dict[str, torch.Tensor], dict]:
    """The original file's tensors the pipeline loads besides the model
    itself, minus the torch.hub backbones (verified identical to the hub
    weights). Returns (tensors, checkpoint metadata)."""
    ck = torch.load(original_ckpt, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    sd = {k: v for k, v in sd.items() if torch.is_tensor(v)}
    model_prefix = MODEL_PREFIX.get(name)
    kept = KEPT_PREFIXES.get(name, ())
    hubs = _hub_backbones(config_path) if name in KEPT_PREFIXES else []
    tensors: dict[str, torch.Tensor] = {}
    dropped: dict[str, int] = {}
    hub_bytes = 0
    for key, t in sd.items():
        if model_prefix is not None and key.startswith(model_prefix):
            continue  # the deployed model itself
        hub = next((h for h in hubs if key.startswith(h["prefix"])), None)
        if hub is not None:
            hub_id = (hub["repo"], hub["model"], hub["source"])
            if hub_id not in hub_cache:
                hub_cache[hub_id] = _load_hub_state(hub)
            ref = hub_cache[hub_id]
            sub = key[len(hub["prefix"]):]
            if sub not in ref or ref[sub].shape != t.shape or not torch.equal(ref[sub].to(t.dtype), t):
                raise RuntimeError(f"{original_ckpt.name}: {key} differs from torch.hub {hub['model']} -- cannot leave the backbone out")
            hub_bytes += t.numel() * t.element_size()
            continue
        if any(key.startswith(p) for p in kept):
            tensors[key] = t.detach().cpu().contiguous().clone()
        else:
            top = ".".join(key.split(".")[:2]) + "."
            dropped[top] = dropped.get(top, 0) + t.numel() * t.element_size()
    for h in hubs:
        h["bytes_left_out"] = sum(v.numel() * v.element_size() for k, v in sd.items() if k.startswith(h["prefix"]))
    meta = {"model_prefix": model_prefix, "kept_prefixes": list(kept), "hub_backbones": hubs, "dropped_unused": dropped,
            "kept_bytes": sum(t.numel() * t.element_size() for t in tensors.values()), "hub_bytes": hub_bytes, "original_bytes": original_ckpt.stat().st_size}
    return tensors, meta


def pack_run(run_dir: Path, q_config: Path, out: Path, backend: str = "cutlass", original: Path | None = None) -> dict:
    from safetensors.torch import save_file

    from ptq4sam3d.solver.run_ptq4sam3d import TAG
    from ptq4sam3d.utils.paths import CHECKPOINTS_DIR

    original = original or CHECKPOINTS_DIR / TAG
    config_dir = Path(__file__).resolve().parents[1] / "config"
    with open(original / "pipeline.yaml") as f:
        pipeline_cfg = yaml.safe_load(f)
    files = {k[: -len("_ckpt_path")]: v for k, v in pipeline_cfg.items() if k.endswith("_ckpt_path") and v}
    missing = [n for n in DEPLOYED_MODELS if n not in files]
    if missing:
        raise RuntimeError(f"{original / 'pipeline.yaml'} does not reference {missing}")
    inference, qconfig = build_deployed_from_run(run_dir, q_config, backend=backend)

    tensors: dict[str, torch.Tensor] = {}
    models_meta: dict[str, dict] = {}
    ckpt_meta: dict[str, dict] = {}
    hub_cache: dict = {}
    rows = []
    for name in DEPLOYED_MODELS:
        state, meta = serialize_model(inference._pipeline.models[name], name)
        for k, t in state.items():
            tensors[f"{name}/{k}"] = t
        extra, cmeta = _checkpoint_tensors(name, original / files[name], config_dir / f"{name}.yaml", hub_cache)
        for k, t in extra.items():
            tensors[f"{name}{CKPT_SEP}{k}"] = t
        models_meta[name] = meta
        ckpt_meta[name] = cmeta
        s = meta["sizes"]
        rows.append((name, s["integer_layers"], s["float_tensors"], cmeta["kept_bytes"], cmeta["hub_bytes"], sum(cmeta["dropped_unused"].values()),
                     cmeta["original_bytes"], s["n_int_linear"], s["n_attention"]))
        del state, extra
    hubs = sorted({f"{h['repo']} {h['model']}" for c in ckpt_meta.values() for h in c["hub_backbones"]})
    not_included = [
        f"DINOv2 condition-embedder backbones: torch.hub {', '.join(hubs)} (loaded by Dino.__init__)",
        "MoGe depth model: HF hub Ruicheng/moge-vitl (loaded by the pipeline)",
        "slat_decoder_gs_4 (only the 'gaussian_4' decode format) and the ss_decoder copy of ss_generator.ckpt (unread)",
        "configs: deploy/config/pipeline.yaml + <model>.yaml",
    ]
    source = {"run_dir": str(run_dir), "q_config": str(q_config), "original_checkpoints": str(original)}
    metadata = {
        "format": FILE_FORMAT, "version": str(VERSION), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": json.dumps(source), "qconfig": json.dumps(qconfig), "deployed_models": json.dumps(list(DEPLOYED_MODELS)),
        "models": json.dumps(models_meta), "checkpoint": json.dumps(ckpt_meta), "not_included": json.dumps(not_included),
        "config": "deploy/config/pipeline.yaml",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out), metadata=metadata)
    report = report_sizes(rows, out, original)
    print(report)
    print(f"[PACK] wrote {out}", flush=True)
    return metadata


def report_sizes(rows, out: Path, original: Path) -> str:
    lines = [f"# {out.name} vs original `{original}`", "",
             "| model | integer layers | model FP tensors | checkpoint extras kept | hub backbones left out | unused dropped | original file | n IntLinear | n attention |",
             "|---|---|---|---|---|---|---|---|---|"]
    tot = [0] * 6
    for name, ib, fb, kb, hb, db, ob, nl, na in rows:
        lines.append(f"| {name} | {ib / GiB:.3f} GiB | {fb / GiB:.3f} GiB | {kb / GiB:.3f} GiB | {hb / GiB:.3f} GiB | {db / GiB:.3f} GiB | {ob / GiB:.3f} GiB | {nl} | {na} |")
        for i, v in enumerate((ib, fb, kb, hb, db, ob)):
            tot[i] += v
    size = out.stat().st_size
    gs4 = original / "slat_decoder_gs_4.ckpt"
    orig_total = tot[5] + (gs4.stat().st_size if gs4.exists() else 0)
    lines.append(f"| **file** | {tot[0] / GiB:.3f} GiB | {tot[1] / GiB:.3f} GiB | {tot[2] / GiB:.3f} GiB | {tot[3] / GiB:.3f} GiB | {tot[4] / GiB:.3f} GiB | {tot[5] / GiB:.3f} GiB | | |")
    lines.append("")
    lines.append(f"File size {size / GiB:.3f} GiB = {100 * size / orig_total:.1f} % of the original checkpoint directory ({orig_total / GiB:.3f} GiB incl. slat_decoder_gs_4); "
                 f"the hub backbones ({tot[3] / GiB:.2f} GiB) are downloaded by the code at run time.")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", required=True, help="quantization run directory (calibrated_state.pt, recon_weights/)")
    parser.add_argument("--q_config", required=True, help="the run's quantization yaml (exp/*.yaml)")
    parser.add_argument("--out", default=None, help="output file (default deploy/checkpoints/sam3d_object_ptq4sam3d_<yaml stem>.safetensors)")
    parser.add_argument("--original", default=None, help="original checkpoint directory to take the condition embedders from (default <SAM3D_ROOT>/checkpoints/hf)")
    parser.add_argument("--backend", default="cutlass", help="GEMM backend used while converting (weight export does not depend on it)")
    args = parser.parse_args()
    q_config = Path(args.q_config)
    out = Path(args.out) if args.out else Path(__file__).resolve().parents[1] / "checkpoints" / f"sam3d_object_ptq4sam3d_{q_config.stem}.safetensors"
    pack_run(Path(args.run_dir), q_config, out, backend=args.backend, original=Path(args.original) if args.original else None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
