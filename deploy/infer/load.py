"""Load a deployed checkpoint file (pack.py) into a runnable pipeline.

    inference, meta = load_packed("deploy/checkpoints/sam3d_object_ptq4sam3d_w4a4.safetensors")
    out = inference(image, mask, seed=42, pointmap=pointmap)

The file (one safetensors archive per bit-width) holds the five deployed
models' tensors and a JSON metadata header; the pipeline and model configs
are `deploy/config/pipeline.yaml` + `<model>.yaml` (the upstream configs,
with model names in place of checkpoint files). The pipeline is built
through the same `Inference(pipeline.yaml)` entry point as the original:
every `instantiate_and_load_from_pretrained` call is served from the file
instead of a checkpoint on disk --

* the tensors a model's original file carried besides the model itself
  (`<model>/@ckpt/<key>`: the condition embedders' trained parts) load into
  the module the pipeline asks for; the DINOv2 backbones are not in the
  file -- `Dino.__init__` has already loaded them from torch.hub, and the
  loader checks that nothing else is missing;
* a deployed model is only instantiated here; its state is installed
  afterwards from `<model>/<key>`.

Per deployed model: the quantized module structure of the file's qconfig
is built (`quantize_sam3d_inference`: structure only), every module listed
under `int_linear` is replaced by an IntLinear shell of the recorded shape
and config, the stored state is loaded strictly (4-bit weight codes
unpacked, per-channel quantizer buffers resized), the integer backend
layouts are packed, q/k/v projections share one input quantization, and the
integer attention ops, the fused blocks and the CUDA graphs are installed as
`convert_quantized_layers` + `graph_pipeline` would. Quantizers that are not
deployed (the FP units) stay disabled, i.e. FP. Nothing is read from the
original checkpoints or from the quantization run.

`attention`: "int8" (the deployed model), "simulated" (fused Q/K fake
quantizers + FP attention kernel) or "fp" (Q/K unquantized; speed ablation).
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from ptq4sam3d.deploy import qparams as qp  # noqa: E402
from ptq4sam3d.deploy.block import install_deployed_blocks  # noqa: E402
from ptq4sam3d.deploy.convert import _flags_to_host, _set_by_path, share_input_quantization  # noqa: E402
from ptq4sam3d.deploy.int_linear import IntLinear  # noqa: E402
from ptq4sam3d.deploy.qk_quant import ATTENTION_MODES, Int8QKAttention, convert_attention  # noqa: E402

FILE_FORMAT = "ptq4sam3d-deployed-file"
CKPT_SEP = "/@ckpt/"
CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
_JSON_FIELDS = ("source", "qconfig", "deployed_models", "models", "checkpoint", "not_included")


def read_package(path: str | Path) -> tuple[Path, dict]:
    """(file, metadata) of a deployed file; the JSON fields decoded."""
    from safetensors import safe_open

    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"{file} is not a deployed checkpoint file (pack.py writes one .safetensors per bit-width)")
    with safe_open(str(file), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
    if meta.get("format") != FILE_FORMAT:
        raise ValueError(f"{file} is not a {FILE_FORMAT} (metadata missing or foreign)")
    for k in _JSON_FIELDS:
        if k in meta:
            meta[k] = json.loads(meta[k])
    meta["version"] = int(meta["version"])
    return file, meta


class _FileTensors:
    """Lazy access to the file's tensors by model."""

    def __init__(self, file: Path):
        from safetensors import safe_open

        self.file = file
        self._open = safe_open(str(file), framework="pt", device="cpu")
        self.keys = list(self._open.keys())

    def model_state(self, name: str) -> dict[str, torch.Tensor]:
        p = f"{name}/"
        return {k[len(p):]: self._open.get_tensor(k) for k in self.keys if k.startswith(p) and CKPT_SEP not in k}

    def checkpoint_state(self, name: str) -> dict[str, torch.Tensor]:
        p = f"{name}{CKPT_SEP}"
        return {k[len(p):]: self._open.get_tensor(k) for k in self.keys if k.startswith(p)}


def _allowed_missing(hub_backbones: list[dict], state_dict_fn) -> list[str]:
    """The hub backbones' key prefixes as the model sees them (after the
    pipeline's prefix filter): probe the filter with a sentinel key."""
    out = []
    for h in hub_backbones:
        probe = {h["prefix"] + "@": torch.zeros(0)}
        probed = state_dict_fn(probe) if state_dict_fn is not None else probe
        if probed:
            out.append(next(iter(probed))[:-1])
    return out


@contextmanager
def _file_loader(tensors: _FileTensors, meta: dict):
    """While building the pipeline, serve every model's checkpoint from the
    file: the parts the pipeline loads besides the model itself (through
    `state_dict_fn`) load into the requested module -- the hub backbones are
    the only keys allowed to be missing -- and a deployed model is only
    instantiated (its state is installed afterwards)."""
    from hydra.utils import instantiate

    from sam3d_objects.pipeline.inference_pipeline import InferencePipeline

    original = InferencePipeline.instantiate_and_load_from_pretrained
    models = set(meta["deployed_models"])

    def patched(self, config, ckpt_path, state_dict_fn=None, state_dict_key="state_dict", device="cuda"):
        name = os.path.basename(str(ckpt_path))
        if name not in models:
            raise ValueError(f"the pipeline asks for checkpoint {ckpt_path!r}, which {tensors.file.name} does not hold "
                             f"(models: {sorted(models)}); check {CONFIG_DIR / 'pipeline.yaml'}")
        rest = tensors.checkpoint_state(name)
        state = state_dict_fn(rest) if state_dict_fn is not None else dict(rest)
        model = instantiate(config)
        if state:
            allowed = _allowed_missing(meta["checkpoint"][name]["hub_backbones"], state_dict_fn)
            result = model.load_state_dict(state, strict=False)
            bad = [k for k in result.missing_keys if not any(k.startswith(p) for p in allowed)]
            if bad or result.unexpected_keys:
                raise RuntimeError(f"{name}: state mismatch loading from {tensors.file.name}: missing {bad[:5]}, unexpected {result.unexpected_keys[:5]}")
        model = model.eval().to(device)
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    InferencePipeline.instantiate_and_load_from_pretrained = patched
    try:
        yield
    finally:
        InferencePipeline.instantiate_and_load_from_pretrained = original


def _int_linear_shell(meta: dict, device) -> IntLinear:
    N, K = meta["out_features"], meta["in_features"]
    return IntLinear(
        torch.zeros(N, K, dtype=torch.int8), torch.ones(N), torch.zeros(N, dtype=torch.int32), meta["a_bit"], meta["a_symmetric"],
        bias=torch.zeros(N) if meta["has_bias"] else None, input_scale=torch.ones(K) if meta["has_input_scale"] else None,
        backend="reference", a_rho=meta["a_rho"], w_bit=meta["w_bit"],
    ).to(device)


def _enable_attention_quantizers(module: nn.Module) -> None:
    for attr in ("q_post_act_fake_quantize", "k_post_act_fake_quantize"):
        fq = getattr(module, attr)
        for sub in (fq.values() if isinstance(fq, nn.ModuleDict) else [fq]):
            sub.disable_observer()
            sub.enable_fake_quant()


def install_model(model: nn.Module, state: dict[str, torch.Tensor], tables: dict, backend: str = "cutlass", attention: str = "int8", fusion: bool = True,
                  release_reference_weights: bool = True) -> dict:
    """Turn one freshly quantized (structure-only) model into the deployed
    model: `state` = the model's tensors from the file, `tables` = its
    int_linear / attention metadata. `release_reference_weights`: after the
    backend layouts are packed, move the int8 reference copy of the weights
    (`IntLinear.weight_q`) to the host wherever the running backend does not
    read it (W4A4 on CUTLASS: ~1.3 GiB of GPU memory; no effect on the
    numerics; W4A8 / W8A8 keep it, their GEMM reads it). Returns a small
    summary."""
    from ptq4sam3d.quantization.state import disable_all

    if attention not in ATTENTION_MODES:
        raise ValueError(f"attention mode {attention!r} not in {ATTENTION_MODES}")
    disable_all(model)
    device = next(model.parameters()).device
    for path, m in tables["int_linear"].items():
        _set_by_path(model, path, _int_linear_shell(m, device))
    loaded = {}
    for key, t in state.items():
        if key.endswith(".weight_q4"):
            key, t = key[: -len("weight_q4")] + "weight_q", qp.unpack_int4_halves(t, signed=True)
        loaded[key] = t
    with torch.no_grad():  # per-channel quantizer buffers only take their real shape once calibrated
        for name, buf in model.named_buffers():
            if name in loaded and buf.shape != loaded[name].shape:
                buf.resize_(loaded[name].shape)
    model.load_state_dict(loaded, strict=True)
    for path in tables["int_linear"]:
        model.get_submodule(path).set_backend(backend)
    groups = share_input_quantization(model)
    if attention == "int8":
        for path, cfg in tables["attention"].items():
            rho = {(None if k == "null" else k): tuple(v) for k, v in cfg["rho"].items()}
            model.get_submodule(path).attention_op = Int8QKAttention(cfg["quant_min"], cfg["quant_max"], cfg["symmetric"], rho=rho)
        attn = list(tables["attention"])
    elif attention == "simulated":
        for path in tables["attention"]:
            _enable_attention_quantizers(model.get_submodule(path))
        attn, _ = convert_attention(model, "simulated")
    else:  # fp: the quantizers stay disabled
        attn = []
    blocks = install_deployed_blocks(model)[0] if fusion else []
    _flags_to_host(model)
    released = sum(m.release_reference_weights() for m in model.modules() if isinstance(m, IntLinear)) if release_reference_weights else 0
    return {"int_linear": len(tables["int_linear"]), "shared_input_groups": groups, "attention": len(attn), "fused_blocks": len(blocks),
            "released_bytes": released}


def load_packed(path: str | Path, backend: str = "cutlass", attention: str = "int8", fusion: bool = True, graph: bool = True, verbose: bool = True,
                config: str | Path | None = None, release_reference_weights: bool = True):
    """Build the deployed pipeline from a deployed checkpoint file. Returns
    (inference, file metadata). `config`: the pipeline yaml (default
    deploy/config/pipeline.yaml). `release_reference_weights` (default on):
    drop the int8 reference copy of the 4-bit weights from the GPU once the
    packed layouts exist (W4A4: -1.3 GiB, bit-identical outputs); pass False
    to keep it, e.g. to switch backends afterwards without the copy being
    re-uploaded."""
    from ptq4sam3d.quantization.quant_model import quantize_sam3d_inference
    from ptq4sam3d.utils.paths import check_sam3d_root, ensure_import_paths

    file, meta = read_package(path)
    config = Path(config) if config else CONFIG_DIR / "pipeline.yaml"
    if not config.is_file():
        raise FileNotFoundError(f"pipeline config {config} not found")
    check_sam3d_root()
    ensure_import_paths()
    from inference import Inference

    tensors = _FileTensors(file)
    with _file_loader(tensors, meta):
        inference = Inference(str(config), compile=False)
    quantize_sam3d_inference(inference, meta["qconfig"])  # module structure only
    for name in meta["deployed_models"]:
        summary = install_model(inference._pipeline.models[name], tensors.model_state(name), meta["models"][name],
                                backend=backend, attention=attention, fusion=fusion, release_reference_weights=release_reference_weights)
        if verbose:
            rel = f", reference weights released: {summary['released_bytes'] / 2**30:.2f} GiB" if summary["released_bytes"] else ""
            print(f"[DEPLOY] {name} <- {file.name}: {summary['int_linear']} IntLinear ({backend}), {summary['shared_input_groups']} shared-input group(s), "
                  f"{summary['attention']} attention op(s) ({attention}), {summary['fused_blocks']} fused block(s){rel}", flush=True)
    if release_reference_weights:
        torch.cuda.empty_cache()  # hand the released blocks back to the driver (nvidia-smi view); the allocator would reuse them anyway
    if graph:
        from ptq4sam3d.deploy.graph import graph_pipeline

        graphed = graph_pipeline(inference)
        if verbose:
            print(f"[DEPLOY] CUDA graph replay: {', '.join(graphed)}", flush=True)
    return inference, meta
