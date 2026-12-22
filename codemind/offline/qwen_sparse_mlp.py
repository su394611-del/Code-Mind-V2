"""Replace selected Qwen2 decoder MLPs with token-routed copies."""

from copy import deepcopy

import torch
from torch import nn


class SparseQwenMLP(nn.Module):
    """Route each token through only its top-k feed-forward experts."""

    def __init__(self, dense_mlp, num_experts=4, top_k=2):
        super().__init__()
        if not 1 <= top_k <= num_experts:
            raise ValueError("Require 1 <= top_k <= num_experts.")

        self.top_k = top_k
        weight = dense_mlp.gate_proj.weight
        self.router = nn.Linear(
            weight.shape[1], num_experts, bias=False,
            device=weight.device, dtype=weight.dtype,
        )
        self.experts = nn.ModuleList(
            deepcopy(dense_mlp) for _ in range(num_experts)
        )

    def forward(self, hidden_states):
        tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
        scores, choices = self.router(tokens).float().topk(self.top_k, dim=-1)
        mixing_weights = scores.softmax(dim=-1).to(tokens.dtype)

        output = torch.zeros_like(tokens)
        for expert_index, expert in enumerate(self.experts):
            token_indices, slots = torch.where(choices == expert_index)
            if token_indices.numel() == 0:
                continue
            values = expert(tokens.index_select(0, token_indices))
            weights = mixing_weights[token_indices, slots].unsqueeze(-1)
            output.index_add_(0, token_indices, values * weights)

        return output.reshape_as(hidden_states)


class SparseQwenAdapterMLP(nn.Module):
    """Share a frozen projection and route tokens to separate low-rank updates."""

    def __init__(self, dense_mlp, num_experts, top_k, rank, train_base=False):
        super().__init__()
        if not 1 <= top_k <= num_experts or rank < 1:
            raise ValueError("Require 1 <= top_k <= num_experts and rank >= 1.")
        # The shared FFN is frozen unless train_base=True (then it is fine-tuned with the adapters).
        self.base = dense_mlp.requires_grad_(train_base)
        self.top_k = top_k
        hidden = dense_mlp.gate_proj.in_features
        intermediate = dense_mlp.gate_proj.out_features
        device = dense_mlp.gate_proj.weight.device
        self.router = nn.Linear(hidden, num_experts, bias=False, device=device)
        self.adapters = nn.ModuleList(
            nn.Sequential(
                nn.Linear(intermediate, rank, bias=False, device=device),
                nn.Linear(rank, hidden, bias=False, device=device),
            ) for _ in range(num_experts)
        )
        for adapter in self.adapters:
            nn.init.zeros_(adapter[1].weight)

    def forward(self, hidden_states):
        tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
        intermediate = self.base.act_fn(self.base.gate_proj(tokens)) * self.base.up_proj(tokens)
        output = self.base.down_proj(intermediate)
        scores, choices = self.router(tokens.float()).topk(self.top_k, dim=-1)
        weights = scores.softmax(dim=-1)
        # Run every low-rank update on every token and give unselected experts
        # zero weight. The updates are tiny, and unlike gathering tokens per
        # expert this never waits for the GPU to report group sizes.
        experts = len(self.adapters)
        routing = weights.new_zeros(tokens.shape[0], experts).scatter(1, choices, weights)
        down = torch.cat([adapter[0].weight for adapter in self.adapters])
        up = torch.cat([adapter[1].weight for adapter in self.adapters], dim=1)
        low = intermediate.float() @ down.t()
        low = (low.view(tokens.shape[0], experts, -1) * routing.unsqueeze(-1)).flatten(1)
        correction = low @ up.t()
        return (output.float() + correction).to(output.dtype).reshape_as(hidden_states)


def resolve_layers(spec, layer_count):
    """Which decoder layers get a sparse MLP.
    'last2' (the original CodeMind layout), 'last16', 'all', 'first8', '12-27', '0,4,8',
    or 'every2' (every second layer, ending with the last one)."""
    spec = str(spec).strip().lower()
    if spec == "all":
        indices = range(layer_count)
    elif spec.startswith("last"):
        indices = range(layer_count - int(spec[4:]), layer_count)
    elif spec.startswith("first"):
        indices = range(int(spec[5:]))
    elif spec.startswith("every"):
        step = int(spec[5:])
        indices = range(layer_count - 1, -1, -step)
    elif "-" in spec and "," not in spec:
        start, stop = (int(part) for part in spec.split("-"))
        indices = range(start, stop + 1)
    else:
        indices = (int(part) for part in spec.split(","))
    indices = sorted(set(indices))
    if not indices or indices[0] < 0 or indices[-1] >= layer_count:
        raise ValueError(f"--moe-layers {spec!r} does not fit a {layer_count}-layer model.")
    return tuple(indices)


def install_sparse_mlps(model, layer_indices=None, num_experts=4, top_k=2, adapter_rank=None,
                        train_base=False):
    """Modify a loaded PyTorch Qwen2ForCausalLM in place. layer_indices=None keeps the
    original layout (the last two layers); pass resolve_layers(...) for more."""
    layers = model.model.layers
    if layer_indices is None:
        layer_indices = (len(layers) - 2, len(layers) - 1)
    indices = tuple(dict.fromkeys(layer_indices))
    if any(index < 0 or index >= len(layers) for index in indices):
        raise ValueError(f"Layer indices must be between 0 and {len(layers) - 1}.")
    if any(isinstance(layers[index].mlp, (SparseQwenMLP, SparseQwenAdapterMLP)) for index in indices):
        raise ValueError("A selected layer already has a sparse MLP.")

    for index in indices:
        layer = layers[index]
        if adapter_rank is None:
            sparse_mlp = SparseQwenMLP(layer.mlp, num_experts, top_k)
        else:
            sparse_mlp = SparseQwenAdapterMLP(layer.mlp, num_experts, top_k, adapter_rank, train_base)
        layer.mlp = sparse_mlp.train(layer.training)
    return model


def sparse_layer_indices(model):
    return tuple(i for i, layer in enumerate(model.model.layers)
                 if isinstance(layer.mlp, (SparseQwenMLP, SparseQwenAdapterMLP)))


def moe_layout(shapes):
    """Read the layout back from a moe.safetensors file: {tensor name: shape} ->
    dict(layers, num_experts, adapter_rank, train_base). Lets loaders install exactly
    what was trained instead of assuming the last two layers."""
    import re

    layers, experts, rank, base = set(), set(), None, False
    for name, shape in shapes.items():
        match = re.match(r"model\.layers\.(\d+)\.mlp\.(router|adapters|experts|base)\.(\d+)?", name)
        if not match:
            continue
        layers.add(int(match.group(1)))
        kind = match.group(2)
        if kind == "router":
            experts.add(shape[0])
        elif kind == "adapters" and name.endswith(".0.weight"):
            rank = shape[0]
        elif kind == "base" or (kind == "experts" and not name.endswith(".down_proj.weight")):
            base = True
    if not layers or len(experts) != 1:
        raise ValueError("Not a CodeMind MoE file (no routers found, or routers of different sizes).")
    return {"layers": tuple(sorted(layers)), "num_experts": experts.pop(), "adapter_rank": rank,
            "train_base": base}


def install_from_moe_file(model, path, top_k=2):
    """Install sparse MLPs matching a saved moe.safetensors (any layers, experts, rank)."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as checkpoint:
        layout = moe_layout({name: checkpoint.get_slice(name).get_shape() for name in checkpoint.keys()})
    install_sparse_mlps(model, layout["layers"], num_experts=layout["num_experts"], top_k=top_k,
                        adapter_rank=layout["adapter_rank"])
    return layout


def moe_training_parameters(model, include_base=False):
    """Yield the parameters updated and saved by the router trainers. include_base=True also
    trains (and saves) the FFN weights that are otherwise frozen: the shared FFN of adapter
    layers, and gate_proj/up_proj of full-copy experts."""
    for name, parameter in model.named_parameters():
        if ".mlp.router." in name or ".mlp.adapters." in name or (
            ".mlp.experts." in name and (include_base or name.endswith(".down_proj.weight"))
        ) or (include_base and ".mlp.base." in name):
            yield name, parameter


def file_has_ffn(names):
    """True if a saved MoE file also carries trained FFN weights (see include_base)."""
    return any(".mlp.base." in n or (".mlp.experts." in n and not n.endswith(".down_proj.weight"))
               for n in names)
