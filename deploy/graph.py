"""CUDA-graph replay of the deployed ss_generator backbone.

The deployed backbone call is launch-bound on the A6000: one call enqueues
~1500 kernels whose GPU time (~100 ms) is less than the host time it takes
to enqueue them (~140 ms), so the GPU
idles ~30 % of stage 1. The backbone's shapes are static for a given sample
(4096 shape tokens, 4 pose tokens, one image condition), so the whole call
can be captured once and replayed: `GraphedForward` replaces the backbone's
bound `forward`, captures a graph the first time it sees an input signature
(pytree structure, tensor shapes / dtypes, non-tensor values) and afterwards
copies the inputs into the captured static buffers and replays. The
conditional and unconditional CFG calls share one graph (same shapes,
zeroed condition). The backbone object itself is untouched (the pipeline
reads its `latent_mapping`, `isinstance` checks keep working).

Preconditions, all met by the deployed model after `convert_quantized_layers`:
no host synchronization inside the call (the units' bool switch buffers are
moved to the CPU by the converter for that reason; the timestep embedders'
frequency tables are cached on the device here), every kernel launched on
the current stream (CUTLASS extension, Triton), Triton autotuning warmed up
(`warmup` eager calls on a side stream before capturing). Autocast is
captured with `cache_enabled=False` so every cast happens inside the graph.
Bit-identical to the eager deployed call (tests/test_backbone.py --graph on).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils._pytree as pytree


def _reset_input_caches(module: nn.Module) -> None:
    """Drop every InputQuantCache entry under `module`. The warm-up calls
    before a capture fill the caches (keyed on tensor identity) with codes
    allocated outside the graph; a capture that hit such an entry would bake
    those addresses in -- stale for the next input and freed once the entry
    is replaced. Emptied, the capture quantizes everything in-graph."""
    from .int_linear import IntLinear

    for m in module.modules():
        if isinstance(m, IntLinear) and m.input_cache is not None:
            m.input_cache.key = None
            m.input_cache.value = None
            m.input_cache.strict = False


class GraphedForward:
    """Callable standing in for `module.forward`; one CUDA graph per input
    signature. Outputs are cloned out of the static buffers so the caller
    may keep them across replays."""

    def __init__(self, module: nn.Module, warmup: int = 2):
        self.module = module
        self.eager_forward = module.forward  # bound original (class method)
        self.warmup = int(warmup)
        self.enabled = True
        self._graphs: dict = {}
        self.captures = 0

    @staticmethod
    def _signature(leaves, spec):
        sig = [repr(spec)]
        for leaf in leaves:
            if torch.is_tensor(leaf):
                sig.append(("T", tuple(leaf.shape), str(leaf.dtype), str(leaf.device)))
            else:
                sig.append(("V", repr(leaf)))
        return tuple(sig)

    def _capture(self, leaves, spec):
        static_in = [leaf.detach().clone() if torch.is_tensor(leaf) else leaf for leaf in leaves]
        args, kwargs = pytree.tree_unflatten(static_in, spec)
        autocast = torch.autocast("cuda", dtype=torch.get_autocast_dtype("cuda"), enabled=torch.is_autocast_enabled(), cache_enabled=False)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad(), autocast:
            for _ in range(self.warmup):
                self.eager_forward(*args, **kwargs)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        _reset_input_caches(self.module)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), autocast, torch.cuda.graph(graph):
            out = self.eager_forward(*args, **kwargs)
        out_leaves, out_spec = pytree.tree_flatten(out)
        self.captures += 1
        return graph, [t for t in static_in if torch.is_tensor(t)], out_leaves, out_spec

    def __call__(self, *args, **kwargs):
        if not self.enabled or torch.is_grad_enabled():
            return self.eager_forward(*args, **kwargs)
        leaves, spec = pytree.tree_flatten((args, kwargs))
        sig = self._signature(leaves, spec)
        entry = self._graphs.get(sig)
        if entry is None:
            entry = self._graphs[sig] = self._capture(leaves, spec)
        graph, static_in, out_leaves, out_spec = entry
        for dst, src in zip(static_in, (leaf for leaf in leaves if torch.is_tensor(leaf))):
            if dst is not src:
                dst.copy_(src)
        graph.replay()
        return pytree.tree_unflatten([o.clone() if torch.is_tensor(o) else o for o in out_leaves], out_spec)

    def __repr__(self) -> str:
        return f"GraphedForward({type(self.module).__name__}, enabled={self.enabled}, warmup={self.warmup}, graphs={len(self._graphs)})"


def _cache_timestep_freqs(embedder: nn.Module) -> None:
    """TimestepEmbedder.timestep_embedding builds its frequency table on the
    CPU and copies it to the device at every call -- a pageable host-to-device
    copy, not permitted during capture. Bind an instance method that computes
    the table exactly as the original (same CPU formula) once per (dim,
    max_period, device) and reuses it."""
    import numpy as np

    cache: dict = {}

    def timestep_embedding(t, dim, max_period=10000):
        key = (int(dim), max_period, t.device)
        freqs = cache.get(key)
        if freqs is None:
            half = dim // 2
            freqs = torch.exp(-np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(device=t.device)
            cache[key] = freqs
        t = t[:, None].float()
        args = t * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    embedder.timestep_embedding = timestep_embedding


def graph_module(module: nn.Module, warmup: int = 2) -> GraphedForward:
    """Give `module` a graphed forward (instance attribute shadowing the
    class method; `ungraph_module` removes it). Returns the callable."""
    if isinstance(module.__dict__.get("forward"), GraphedForward):
        return module.__dict__["forward"]
    for m in module.modules():  # t_embedder, d_embedder, ...
        if hasattr(m, "timestep_embedding") and hasattr(m, "frequency_embedding_size"):
            _cache_timestep_freqs(m)
    graphed = GraphedForward(module, warmup=warmup)
    module.forward = graphed
    return graphed


def ungraph_module(module: nn.Module) -> None:
    if isinstance(module.__dict__.get("forward"), GraphedForward):
        del module.forward


def graph_backbone(generator: nn.Module, warmup: int = 2) -> GraphedForward:
    """Graph `generator.reverse_fn.backbone`, the module the CFG wrapper
    calls once or twice per denoising step."""
    return graph_module(generator.reverse_fn.backbone, warmup=warmup)


class GraphedSparseBlocks(nn.ModuleList):
    """slat_generator's `blocks` (SLatFlowModel.forward iterates them as
    `for block in self.blocks: h = block(h, t_emb, cond)`) replayed as one
    CUDA graph per sample: iterating this list yields a single step that
    runs all blocks. The token count changes with the sample, so the graph
    is captured on the first denoising call of a sample (after `warmup`
    eager calls) and replayed for the remaining 37; only the latest graph
    is kept. The sparse res-blocks around the loop (spconv, up / down
    sampling: they synchronize) stay eager. The SparseTensor structure
    (coords, layout, spconv data) is fixed over a sample's calls, so the
    graph works on a template `h.replace(static_feats)` and the replay
    returns `h.replace(out)`. Parameters keep their `blocks.<i>` names."""

    def __init__(self, blocks: nn.ModuleList, warmup: int = 1):
        super().__init__(list(blocks))
        self.warmup = int(warmup)
        self.enabled = True
        self._entry: dict | None = None
        self.captures = 0

    def __iter__(self):
        yield self.step

    def _eager(self, h, t_emb, cond):
        for block in super().__iter__():
            h = block(h, t_emb, cond)
        return h

    @staticmethod
    def _signature(h, t_emb, cond):
        return (tuple(h.coords.shape), repr(h.layout), tuple(h.feats.shape), str(h.feats.dtype),
                tuple(t_emb.shape), str(t_emb.dtype), tuple(cond.shape), str(cond.dtype))

    def _same_sample(self, h, sig) -> bool:
        # the backbone wrapper rebuilds the coords tensor at every call, so
        # identity cannot tell samples apart: compare the content (one small
        # device compare per call)
        e = self._entry
        return e is not None and e["sig"] == sig and torch.equal(h.coords, e["template"].coords)

    def _capture(self, h, t_emb, cond, sig):
        feats, t_s, c_s = (x.detach().clone() for x in (h.feats, t_emb, cond))
        template = h.replace(feats)  # shares coords / layout / spconv data with h (kept alive by the entry)
        autocast = torch.autocast("cuda", dtype=torch.get_autocast_dtype("cuda"), enabled=torch.is_autocast_enabled(), cache_enabled=False)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad(), autocast:
            for _ in range(self.warmup):
                self._eager(template, t_s, c_s)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        _reset_input_caches(self)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), autocast, torch.cuda.graph(graph):
            out = self._eager(template, t_s, c_s).feats
        self.captures += 1
        return {"sig": sig, "graph": graph, "feats": feats, "t_emb": t_s, "cond": c_s, "out": out, "template": template}

    def step(self, h, t_emb, cond):
        if not self.enabled or torch.is_grad_enabled():
            return self._eager(h, t_emb, cond)
        sig = self._signature(h, t_emb, cond)
        if not self._same_sample(h, sig):
            self._entry = None  # free the previous sample's graph before capturing the next
            self._entry = self._capture(h, t_emb, cond, sig)
        e = self._entry
        e["feats"].copy_(h.feats)
        e["t_emb"].copy_(t_emb)
        e["cond"].copy_(cond)
        e["graph"].replay()
        return h.replace(e["out"].clone())


def graph_slat_blocks(generator: nn.Module, warmup: int = 1) -> GraphedSparseBlocks:
    model = generator.reverse_fn.backbone
    if not isinstance(model.blocks, GraphedSparseBlocks):
        model.blocks = GraphedSparseBlocks(model.blocks, warmup=warmup)
    return model.blocks


def graph_pipeline(inference) -> dict:
    """Graph both generators of a deployed inference pipeline: ss_generator's
    backbone (one graph per process) and slat_generator's block loop (one
    graph per sample). Returns {model name: graphed object}."""
    models = inference._pipeline.models
    out = {}
    if "ss_generator" in models:
        out["ss_generator"] = graph_backbone(models["ss_generator"])
    if "slat_generator" in models:
        out["slat_generator"] = graph_slat_blocks(models["slat_generator"])
    return out
