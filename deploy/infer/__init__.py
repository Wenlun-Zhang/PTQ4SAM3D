"""Deployed inference: one checkpoint file in, predictions out.

    pack.py   a finished quantization run (calibrated_state.pt + recon_weights/
              + its yaml) -> ONE deployed checkpoint file
              (deploy/checkpoints/sam3d_object_ptq4sam3d_<bits>.safetensors:
              the five quantized models as integer codes + the condition
              embedders' trained parts; DINOv2 / MoGe come from their hubs at
              run time, the configs from deploy/config/)
    load.py   that file -> the deployed pipeline (integer linears, integer
              attention, fused blocks, CUDA graphs), through the pipeline's own
              Inference(pipeline.yaml) entry point
    run.py    command line: --model <file> --dataset sa3dao|adt -> predictions/
              for evaluate_ptq4sam3d.py
"""

from .load import load_packed, read_package
from .pack import DEPLOYED_MODELS, pack_run, serialize_model

__all__ = ["DEPLOYED_MODELS", "load_packed", "read_package", "pack_run", "serialize_model"]
