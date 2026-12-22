"""Weight-only INT8 for CodeMind, the same format as the VS Code worker and quant/quantize_int8.py.

Symmetric INT8 weights with one fp32 scale per 64 input weights, for the attention and FFN
projections of every decoder layer (including the shared FFN of MoE layers). Routers,
adapters, Engram, embeddings and norms stay 16/32-bit. Runs on CUDA/ROCm and CPU without
bitsandbytes. Quantize after all weights (MoE, Engram) are loaded.
"""

import math
import re

DECODER_LINEAR = re.compile(r"^model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(base\.)?(gate|up|down)_proj)$")
INT8_GROUP = 64


def int8_dtype(device):
    """Compute dtype used with INT8 weights: fp16 on GPU (as the worker), fp32 on CPU."""
    import torch

    return torch.float16 if device == "cuda" else torch.float32


def make_int8_linear():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Int8Linear(nn.Module):
        """Weight-only INT8 linear layer in quant/quantize_int8.py's format (symmetric, one fp32
        scale per `group_size` input weights of each output row).

        The weights are kept as (groups, group_size, out) INT8. With few tokens (typing, one
        token per step) the input is multiplied group by group and the scales are applied to
        the small per-group results, so no full-size dequantized weight is written. With many
        tokens (prompt chunks, compute-bound) the weight is dequantized once for the call."""

        def __init__(self, in_features: int, out_features: int, bias: bool, group_size: int, device=None):
            super().__init__()
            self.in_features, self.out_features, self.group_size = in_features, out_features, group_size
            self.groups = math.ceil(in_features / group_size)
            # Saved layout (out, groups * group_size); prepare() turns it into the compute layout.
            self.register_buffer("qweight", torch.empty(out_features, self.groups * group_size,
                                                        dtype=torch.int8, device=device))
            self.register_buffer("scales", torch.empty(out_features, self.groups, dtype=torch.float32,
                                                       device=device))
            self.bias = nn.Parameter(torch.empty(out_features, device=device), requires_grad=False) if bias else None
            self.ready = False

        @classmethod
        def from_linear(cls, linear: nn.Linear, group_size: int = INT8_GROUP) -> "Int8Linear":
            module = cls(linear.in_features, linear.out_features, linear.bias is not None, group_size,
                         device=linear.weight.device)
            weight = linear.weight.detach().float()
            pad = (-linear.in_features) % group_size
            w = F.pad(weight, (0, pad)).view(linear.out_features, -1, group_size)
            scales = w.abs().amax(dim=-1, keepdim=True) / 127.0
            scales = torch.where(scales == 0, torch.ones_like(scales), scales)
            module.qweight.copy_(torch.round(w / scales).clamp_(-127, 127).to(torch.int8).view(linear.out_features, -1))
            module.scales.copy_(scales.squeeze(-1))
            if linear.bias is not None:
                module.bias.data = linear.bias.detach().float().clone()
            return module

        def prepare(self, dtype) -> None:
            """Re-lay the INT8 weights as (groups, group_size, out) and the scales as
            (groups, 1, out) in the compute dtype. Call once after loading and moving to the device."""
            groups = self.qweight.view(self.out_features, self.groups, self.group_size)
            self.register_buffer("qgroups", groups.permute(1, 2, 0).contiguous())
            self.register_buffer("gscales", self.scales.t().contiguous().to(dtype).unsqueeze(1))
            del self.qweight, self.scales
            if self.bias is not None:
                self.bias = nn.Parameter(self.bias.data.to(dtype), requires_grad=False)
            self.ready = True

        def forward(self, x):
            shape = x.shape
            x = x.reshape(-1, shape[-1])
            pad = self.groups * self.group_size - self.in_features
            if pad:
                x = F.pad(x, (0, pad))
            weights = self.qgroups.to(x.dtype)                           # (groups, group_size, out)
            if x.shape[0] <= 16:
                parts = torch.bmm(x.view(-1, self.groups, self.group_size).transpose(0, 1), weights)
                y = (parts * self.gscales).sum(dim=0)                    # (tokens, out)
            else:
                y = x @ (weights * self.gscales).view(-1, self.out_features)
            if self.bias is not None:
                y = y + self.bias
            return y.view(*shape[:-1], self.out_features)

        def extra_repr(self) -> str:
            return f"in={self.in_features}, out={self.out_features}, group={self.group_size}, int8"

    return Int8Linear


def set_module(model, name: str, module) -> None:
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, module)


def quantize_linears(model, dtype, device: str) -> int:
    """Turn the decoder projections (including the shared FFN of MoE layers) into INT8."""
    import torch

    Int8Linear = make_int8_linear()
    count = 0
    for name, module in list(model.named_modules()):
        if DECODER_LINEAR.match(name) and isinstance(module, torch.nn.Linear):
            set_module(model, name, Int8Linear.from_linear(module))
            count += 1
    if count == 0:
        raise RuntimeError("No decoder projections found to quantize; is this a Qwen2 model?")
    model.to(device)
    for module in model.modules():
        if isinstance(module, Int8Linear):
            module.prepare(dtype)
    return count
