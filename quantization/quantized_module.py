from __future__ import annotations

from collections.abc import Mapping
import os
from types import SimpleNamespace

os.environ.setdefault("LIDRA_SKIP_INIT", "true")

import torch
import torch.nn as nn
import torch.nn.functional as F
from sam3d_objects.model.backbone.tdfy_dit.modules.sparse.linear import SparseLinear

from .fake_quant import FakeQuantizeDict
from .observer import ObserverDict


def to_namespace(value):
    if isinstance(value, SimpleNamespace):
        return value
    if isinstance(value, Mapping):
        return SimpleNamespace(**{k: to_namespace(v) for k, v in value.items()})
    return value


def ActivationQuantizer(a_qconfig):
    a_qconfig = to_namespace(a_qconfig)
    return FakeQuantizeDict[a_qconfig.quantizer](
        ObserverDict[a_qconfig.observer],
        bit=a_qconfig.bit,
        symmetric=a_qconfig.symmetric,
        ch_axis=a_qconfig.ch_axis,
    )


def WeightQuantizer(w_qconfig):
    w_qconfig = to_namespace(w_qconfig)
    return FakeQuantizeDict[w_qconfig.quantizer](
        ObserverDict[w_qconfig.observer],
        bit=w_qconfig.bit,
        symmetric=w_qconfig.symmetric,
        ch_axis=w_qconfig.ch_axis,
    )


make_quantizer = ActivationQuantizer


class QuantizedOperator:
    pass


def _same_dtype_as_input(tensor: torch.Tensor | None, input):
    if tensor is None:
        return None
    if torch.is_tensor(input):
        return tensor.to(dtype=input.dtype)
    if hasattr(input, "feats") and torch.is_tensor(input.feats):
        return tensor.to(dtype=input.feats.dtype)
    return tensor




class QLinear(QuantizedOperator, nn.Linear):
    def __init__(self, in_features, out_features, bias, w_qconfig):
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
        )
        self.weight_fake_quant = WeightQuantizer(w_qconfig)

    def forward(self, input):
        weight = _same_dtype_as_input(self.weight_fake_quant(self.weight), input)
        bias = _same_dtype_as_input(self.bias, input)
        return F.linear(input, weight, bias)


class QSparseLinear(QuantizedOperator, SparseLinear):
    def __init__(self, in_features, out_features, bias, w_qconfig):
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            bias=bias,
        )
        self.weight_fake_quant = WeightQuantizer(w_qconfig)

    def forward(self, input):
        weight = _same_dtype_as_input(self.weight_fake_quant(self.weight), input)
        bias = _same_dtype_as_input(self.bias, input)
        return input.replace(F.linear(input.feats, weight, bias))



class QEmbedding(QuantizedOperator, nn.Embedding):
    def __init__(
        self,
        num_embeddings,
        embedding_dim,
        padding_idx,
        max_norm,
        norm_type,
        scale_grad_by_freq,
        sparse,
        _weight,
        w_qconfig,
    ):
        super().__init__(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            padding_idx=padding_idx,
            max_norm=max_norm,
            norm_type=norm_type,
            scale_grad_by_freq=scale_grad_by_freq,
            sparse=sparse,
            _weight=_weight,
        )
        self.weight_fake_quant = WeightQuantizer(w_qconfig)

    def forward(self, input):
        return F.embedding(
            input,
            self.weight_fake_quant(self.weight),
            self.padding_idx,
            self.max_norm,
            self.norm_type,
            self.scale_grad_by_freq,
            self.sparse,
        )


module_type_to_quant_weight = {
    SparseLinear: QSparseLinear,
    nn.Linear: QLinear,
    nn.Embedding: QEmbedding,
}


def get_module_args(module):
    if isinstance(module, SparseLinear):
        return dict(
            in_features=module.in_features,
            out_features=module.out_features,
            bias=module.bias is not None,
        )
    if isinstance(module, nn.Linear):
        return dict(
            in_features=module.in_features,
            out_features=module.out_features,
            bias=module.bias is not None,
        )
    if isinstance(module, nn.Embedding):
        return dict(
            num_embeddings=module.num_embeddings,
            embedding_dim=module.embedding_dim,
            padding_idx=module.padding_idx,
            max_norm=module.max_norm,
            norm_type=module.norm_type,
            scale_grad_by_freq=module.scale_grad_by_freq,
            sparse=module.sparse,
            _weight=None,
        )
    raise NotImplementedError


def Quantizer(module, config):
    if module is None:
        return ActivationQuantizer(a_qconfig=config)
    module_type = type(module)
    if module_type in module_type_to_quant_weight:
        kwargs = get_module_args(module)
        qmodule = module_type_to_quant_weight[module_type](**kwargs, w_qconfig=config)
        src_weight = getattr(module, "weight", None)
        if src_weight is not None:
            qmodule.weight.data = src_weight.data.clone()
        src_bias = getattr(module, "bias", None)
        if src_bias is not None:
            qmodule.bias.data = src_bias.data.clone()
        return qmodule
    return module


class QuantizedModule(nn.Module):
    def __init__(self):
        super().__init__()


class QuantizedLayer(QuantizedModule):
    def __init__(
        self,
        module,
        activation=None,
        w_qconfig=None,
        a_qconfig=None,
    ):
        super().__init__()
        if a_qconfig is None:
            a_qconfig = w_qconfig
            w_qconfig = activation
            activation = None
        self.layer_pre_act_fake_quantize = Quantizer(None, a_qconfig)
        self.module = Quantizer(module, w_qconfig)
        self.activation = activation
        self.branch = None

    def _quantize_input(self, x):
        if hasattr(x, "feats") and hasattr(x, "replace"):
            return x.replace(self.layer_pre_act_fake_quantize(x.feats))
        return self.layer_pre_act_fake_quantize(x)

    def forward(self, x):
        x = self._quantize_input(x)
        x = self.module(x)
        if self.activation is not None:
            x = self.activation(x)
        return x


class QuantizedBlock(QuantizedModule):
    def __init__(self):
        super().__init__()
        self.branch = None

QUANTIZABLE_TYPES = tuple(module_type_to_quant_weight)
