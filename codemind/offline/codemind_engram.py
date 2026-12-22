"""Engram conditional memory for CodeMind (Qwen2.5-Coder-1.5B).

Implements the Engram module from DeepSeek-AI and Peking University, "Conditional Memory via
Scalable Lookup: A New Axis of Sparsity for Large Language Models" (arXiv:2601.07372, Jan 2026),
following the paper and the official demo (github.com/deepseek-ai/Engram, engram_demo_v1.py):

1. Tokenizer compression. Token ids are mapped to canonical ids (NFKC, NFD, accents stripped,
   lowercase, whitespace runs collapsed), so "Foo"/"foo"/" foo" share N-gram memory.
2. Suffix N-grams of orders 2..max_ngram over the compressed ids.
3. Multi-head hashing. Each order has K heads; head k hashes the N-gram with a
   multiplicative-XOR hash modulo its own prime-sized table and reads a D/K-dim embedding.
   All heads and orders are concatenated into the memory vector e_t.
4. Context-aware gating. k = RMSNorm(W_K e), q = RMSNorm(h); a = sigmoid(signed_sqrt(q.k / sqrt(d)));
   v = a * W_V e.
5. Short depthwise causal convolution: Y = v + SiLU(Conv1D(RMSNorm(v))), kernel 4, dilation = max_ngram.
6. Residual: h <- h + Y at the start of the chosen decoder layers, before attention and the FFN/MoE.

CodeMind-specific choices (not in the paper, which pretrains from scratch):
* hc_mult = 1. Qwen2 has a single residual stream, not DeepSeek's 4-branch mHC, so there is one
  W_K and one gate per layer.
* W_V and the convolution start at zero, so an Engram-augmented model computes exactly the same
  function as the checkpoint it was installed into until training moves it.
* Default placement is two modules, at decoder layers 1 and 5 (0-indexed: the 2nd and 6th
  blocks). The paper's 3B ablation found the 2nd block best for one module and a split
  across blocks 2 and 6 better still.
* Default size: 2-grams and 3-grams, 8 heads each, 32 dims per head, about 262K rows per
  table: about 134M parameters per layer, 268M in total (about 18% of 1.5B). The paper's
  sweep puts the best memory share of the sparse budget at about 20-25%.
* Incremental decoding (any call with use_cache) keeps every position's compressed token and
  convolution input, indexed by position. Each call reads the cache length, so a cache that is
  cropped back (the VS Code worker's KV-cache reuse) or filled in chunks still matches a full
  forward pass. Beam search, which reorders the cache, is not supported.

Weights are saved apart from the Qwen2 checkpoint: engram.safetensors holds the tables,
projections, hash constants and token map, and its metadata holds the config.
"""

import json
import math
from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ENGRAM_METADATA = "codemind_engram_v1_config"
ENGRAM_FILE = "engram.safetensors"
TOKEN_MAP_NAME = "model.engram_tokens.token_map"
PRIME_1 = 10007                      # per-layer seed stride, as in the official demo


@dataclass
class EngramConfig:
    layer_ids: List[int] = field(default_factory=lambda: [1, 5])
    max_ngram: int = 3
    heads_per_ngram: int = 8
    embed_per_ngram: int = 256        # split across the heads: 32 dims per head
    table_size: int = 262_144         # each head's table is the next unused prime above this
    kernel_size: int = 4
    seed: int = 0
    compress_tokens: bool = True

    def validate(self, num_layers):
        if self.max_ngram < 2:
            raise ValueError("Engram needs max_ngram >= 2.")
        if self.heads_per_ngram < 1 or self.embed_per_ngram % self.heads_per_ngram:
            raise ValueError("embed_per_ngram must be a positive multiple of heads_per_ngram.")
        if self.table_size < 2 or self.kernel_size < 1:
            raise ValueError("table_size and kernel_size must be positive.")
        if not self.layer_ids or len(set(self.layer_ids)) != len(self.layer_ids):
            raise ValueError("Give one or more distinct Engram layers.")
        if any(not 0 <= layer < num_layers for layer in self.layer_ids):
            raise ValueError(f"Engram layers must be in 0..{num_layers - 1}.")

    @property
    def memory_dim(self):
        return (self.max_ngram - 1) * self.embed_per_ngram

    @property
    def head_dim(self):
        return self.embed_per_ngram // self.heads_per_ngram

    def to_json(self):
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text):
        return cls(**json.loads(text))


def parse_layers(text):
    return [int(part) for part in str(text).replace(" ", "").split(",") if part]


# ------------------------------------------------------------------ tokenizer compression

def build_token_map(tokenizer, vocab_size, compress=True):
    """Canonical id for every model token id (the paper's surjective map P). Ids the tokenizer
    does not cover (Qwen pads its 151,665 tokens to 151,936 rows) keep their own canonical ids."""
    if not compress:
        return np.arange(vocab_size, dtype=np.int64)
    from tokenizers import Regex, normalizers

    sentinel = "\uE000"
    normalizer = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
        normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(),
        normalizers.Replace(sentinel, " "),
    ])
    keys, mapping = {}, np.empty(vocab_size, dtype=np.int64)
    covered = len(tokenizer)
    for token_id in range(vocab_size):
        if token_id < covered:
            text = tokenizer.decode([token_id], skip_special_tokens=False)
            if "\ufffd" in text:                   # a partial UTF-8 byte: keep the raw token
                key = ("raw", tokenizer.convert_ids_to_tokens(token_id))
            else:
                normalized = normalizer.normalize_str(text)
                key = ("text", normalized if normalized else text)
        else:
            key = ("unused", token_id)
        mapping[token_id] = keys.setdefault(key, len(keys))
    return mapping


# ------------------------------------------------------------------------- hashing

def _is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    divisor = 3
    while divisor * divisor <= n:
        if n % divisor == 0:
            return False
        divisor += 2
    return True


def table_primes(config):
    """Distinct prime table sizes for every (layer, order, head), as in the demo."""
    seen, primes = set(), {}
    for layer in config.layer_ids:
        per_layer = []
        for _order in range(2, config.max_ngram + 1):
            start, heads = config.table_size - 1, []
            for _head in range(config.heads_per_ngram):
                candidate = start + 1
                while not _is_prime(candidate) or candidate in seen:
                    candidate += 1
                seen.add(candidate)
                heads.append(candidate)
                start = candidate
            per_layer.append(heads)
        primes[layer] = per_layer
    return primes


def layer_multipliers(config, layer, compressed_vocab):
    """Odd random multipliers small enough that token * multiplier never overflows int64."""
    bound = max(1, (np.iinfo(np.int64).max // max(1, compressed_vocab)) // 2)
    generator = np.random.default_rng(int(config.seed + PRIME_1 * int(layer)))
    return generator.integers(0, bound, size=(config.max_ngram,), dtype=np.int64) * 2 + 1


def ngram_hashes(ids, multipliers, primes, pad_id, history=None):
    """ids: (B, T) compressed ids. history: (B, max_ngram-1) earlier tokens or None (pad).
    Returns (B, T, orders * heads) row indices, each below its head's prime."""
    max_ngram = multipliers.shape[0]
    batch, length = ids.shape
    if history is None:
        history = ids.new_full((batch, max_ngram - 1), pad_id)
    full = torch.cat([history, ids], dim=1)                       # (B, max_ngram-1 + T)
    start = max_ngram - 1
    shifted = [full[:, start - k:start - k + length] for k in range(max_ngram)]
    hashes = []
    for order in range(2, max_ngram + 1):
        mix = shifted[0] * multipliers[0]
        for k in range(1, order):
            mix = torch.bitwise_xor(mix, shifted[k] * multipliers[k])
        hashes.append(mix.unsqueeze(-1) % primes[order - 2])      # (B, T, heads)
    return torch.cat(hashes, dim=-1)


# -------------------------------------------------------------------------- modules

class EngramTokenMap(nn.Module):
    """Holds the compressed-id map once per model (saved with the Engram weights)."""

    def __init__(self, token_map, pad_id):
        super().__init__()
        self.register_buffer("token_map", torch.as_tensor(token_map, dtype=torch.long))
        self.pad_id = int(pad_id)

    def forward(self, input_ids):
        return self.token_map[input_ids.clamp(0, self.token_map.shape[0] - 1)]


class EngramLayer(nn.Module):
    def __init__(self, config, layer_id, hidden_size, primes, compressed_vocab, eps=1e-6):
        super().__init__()
        self.layer_id = layer_id
        self.max_ngram = config.max_ngram
        self.kernel_size = config.kernel_size
        self.dilation = config.max_ngram
        self.hidden_size = hidden_size
        sizes = [size for order in primes for size in order]
        offsets = np.cumsum([0] + sizes[:-1])
        self.register_buffer("multipliers", torch.as_tensor(
            layer_multipliers(config, layer_id, compressed_vocab), dtype=torch.long))
        self.register_buffer("primes", torch.as_tensor(primes, dtype=torch.long))       # (orders, heads)
        self.register_buffer("offsets", torch.as_tensor(offsets, dtype=torch.long))     # (orders*heads,)
        self.table = nn.Embedding(sum(sizes), config.head_dim)
        nn.init.normal_(self.table.weight, std=hidden_size ** -0.5)
        self.key_proj = nn.Linear(config.memory_dim, hidden_size, bias=False)
        self.value_proj = nn.Linear(config.memory_dim, hidden_size, bias=False)
        nn.init.zeros_(self.value_proj.weight)                   # start as an exact no-op
        self.key_norm = nn.RMSNorm(hidden_size, eps=eps)
        self.query_norm = nn.RMSNorm(hidden_size, eps=eps)
        self.conv_norm = nn.RMSNorm(hidden_size, eps=eps)
        self.conv_weight = nn.Parameter(torch.zeros(hidden_size, 1, config.kernel_size))   # paper: zero init
        self.state = None                         # decode: convolution input of every cached position

    @property
    def conv_context(self):
        return (self.kernel_size - 1) * self.dilation

    def memory(self, hashes):
        rows = self.table(hashes + self.offsets)                  # (B, T, orders*heads, head_dim)
        return rows.flatten(-2)                                   # (B, T, memory_dim)

    def forward(self, hidden_states, hashes, decoding=None, past=0):
        """decoding: None (no cache) or "cached" (positions past.. of a run whose first `past`
        positions are already in the KV cache)."""
        dtype = hidden_states.dtype
        memory = self.memory(hashes).to(self.key_proj.weight.dtype)
        key = self.key_norm(self.key_proj(memory)).float()
        query = self.query_norm(hidden_states.to(self.query_norm.weight.dtype)).float()
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = torch.sigmoid(gate.abs().clamp_min(1e-6).sqrt() * gate.sign())
        value = gate * self.value_proj(memory).float()            # (B, T, hidden)

        normed = self.conv_norm(value.to(self.conv_norm.weight.dtype)).float()
        context = self.conv_context
        batch = normed.shape[0]
        if decoding is not None and past > 0:
            if self.state is None or self.state.shape[0] != batch or self.state.shape[1] < past:
                raise RuntimeError("Engram decode state is missing; start generation with an empty cache.")
            previous = self.state[:, max(0, past - context):past].to(normed)
        else:
            previous = normed.new_zeros(batch, 0, normed.shape[-1])
        if previous.shape[1] < context:                               # zero padding before position 0
            previous = torch.cat([normed.new_zeros(batch, context - previous.shape[1], normed.shape[-1]),
                                  previous], dim=1)
        window = torch.cat([previous, normed], dim=1)                 # causal left context
        if decoding is not None:
            kept = self.state[:, :past] if past > 0 else normed.new_zeros(batch, 0, normed.shape[-1]).to(dtype)
            self.state = torch.cat([kept, normed.detach().to(dtype)], dim=1)
        conv = F.conv1d(window.transpose(1, 2), self.conv_weight.float(), groups=self.hidden_size,
                        dilation=self.dilation).transpose(1, 2)
        return (value + F.silu(conv)).to(dtype)


class _EngramRuntime:
    """Per-forward state shared by the model-level hook and the layer hooks."""

    def __init__(self, max_ngram):
        self.max_ngram = max_ngram
        self.hashes = {}
        self.decoding = None
        self.past = 0
        self.tokens = None               # compressed id of every cached position (decode only)


# ------------------------------------------------------------------------ installing

def _cache_length(kwargs):
    cache = kwargs.get("cache")                          # Transformers >= 5.2x
    if cache is None:
        cache = kwargs.get("past_key_values")            # earlier releases
    if cache is None:
        return None
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    return int(cache[0][0].shape[-2]) if len(cache) else 0


def install_engram(model, config, token_map, pad_token_id):
    """Add Engram modules to a Qwen2ForCausalLM in place. Parameter names:
    model.layers.<i>.engram.*  and  model.engram_tokens.token_map."""
    backbone = model.model
    layers = backbone.layers
    config.validate(len(layers))
    if getattr(backbone, "engram_tokens", None) is not None:
        raise RuntimeError("Engram is already installed in this model.")
    reference = backbone.embed_tokens.weight
    token_map = np.asarray(token_map, dtype=np.int64)
    if token_map.shape[0] < reference.shape[0]:
        raise ValueError("The Engram token map is shorter than the model vocabulary.")
    compressed_vocab = int(token_map.max()) + 1
    backbone.engram_tokens = EngramTokenMap(token_map, int(token_map[pad_token_id]))
    backbone.engram_tokens.to(reference.device)
    primes = table_primes(config)
    hidden = model.config.hidden_size
    eps = getattr(model.config, "rms_norm_eps", 1e-6)
    runtime = _EngramRuntime(config.max_ngram)
    model._engram_runtime = runtime
    model._engram_config = config

    def model_hook(_module, args, kwargs):
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if input_ids is None:
            raise RuntimeError("Engram needs input_ids (inputs_embeds alone has no tokens to hash).")
        compressed = backbone.engram_tokens(input_ids)
        use_cache = kwargs.get("use_cache")
        if use_cache is None:
            use_cache = getattr(model.config, "use_cache", False)
        past = _cache_length(kwargs) or 0
        pad = backbone.engram_tokens.pad_id
        history = None
        if not use_cache:                                  # training / plain forward: stateless
            runtime.decoding, runtime.past = None, 0
        else:
            runtime.decoding, runtime.past = "cached", past
            if past > 0:
                tokens = runtime.tokens
                if tokens is None or tokens.shape[0] != compressed.shape[0] or tokens.shape[1] < past:
                    raise RuntimeError("Engram token history is missing; start generation with an empty cache.")
                history = tokens[:, max(0, past - (config.max_ngram - 1)):past]
                if history.shape[1] < config.max_ngram - 1:
                    history = torch.cat([history.new_full(
                        (history.shape[0], config.max_ngram - 1 - history.shape[1]), pad), history], dim=1)
                runtime.tokens = torch.cat([tokens[:, :past], compressed], dim=1)
            else:
                runtime.tokens = compressed
        runtime.hashes = {
            layer_id: ngram_hashes(compressed, layers[layer_id].engram.multipliers,
                                   layers[layer_id].engram.primes, pad, history)
            for layer_id in config.layer_ids
        }

    def layer_hook(module, args, kwargs):
        if args:
            hidden_states, rest = args[0], args[1:]
        else:
            hidden_states, rest = kwargs["hidden_states"], ()
        update = module.engram(hidden_states, runtime.hashes[module.engram.layer_id], runtime.decoding, runtime.past)
        hidden_states = hidden_states + update
        if args:
            return (hidden_states, *rest), kwargs
        kwargs["hidden_states"] = hidden_states
        return args, kwargs

    for layer_id in config.layer_ids:
        engram = EngramLayer(config, layer_id, hidden, primes[layer_id], compressed_vocab, eps)
        layers[layer_id].engram = engram.to(device=reference.device)
        layers[layer_id].register_forward_pre_hook(layer_hook, with_kwargs=True)
    backbone.register_forward_pre_hook(model_hook, with_kwargs=True)
    return model


def install_engram_from_tokenizer(model, config, tokenizer):
    token_map = build_token_map(tokenizer, model.config.vocab_size, config.compress_tokens)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    return install_engram(model, config, token_map, pad)


# ---------------------------------------------------------------------- parameters

def is_engram(name):
    return ".engram." in name or "engram_tokens." in name


def is_engram_table(name):
    return ".engram.table." in name


def engram_parameter_count(model):
    return sum(p.numel() for name, p in model.named_parameters() if is_engram(name))


# --------------------------------------------------------------------- save / load

def engram_state(state_dict):
    return {name: tensor for name, tensor in state_dict.items() if is_engram(name)}


def save_engram(tensors, config, path):
    from safetensors.torch import save_file

    tensors = {name: tensor.detach().cpu().contiguous() for name, tensor in tensors.items()}
    tensors = {name: (tensor.float() if tensor.is_floating_point() else tensor) for name, tensor in tensors.items()}
    if TOKEN_MAP_NAME not in tensors:
        raise RuntimeError("Engram export is missing the token map.")
    save_file(tensors, str(path), metadata={ENGRAM_METADATA: config.to_json()})


def read_engram_config(path):
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        text = (handle.metadata() or {}).get(ENGRAM_METADATA)
    if text is None:
        raise ValueError(f"{path} is not a CodeMind Engram file.")
    return EngramConfig.from_json(text)


def load_engram(model, path, pad_token_id, dtype=None):
    """Install Engram from engram.safetensors (no tokenizer pass needed: the map is stored)."""
    from safetensors.torch import load_file

    config = read_engram_config(path)
    tensors = load_file(str(path))
    install_engram(model, config, tensors[TOKEN_MAP_NAME].numpy(), pad_token_id)
    expected = {name: p for name, p in model.state_dict().items() if is_engram(name)}
    if tensors.keys() != expected.keys() or any(tensors[n].shape != expected[n].shape for n in expected):
        raise ValueError("Engram weights do not match the Engram layout in their own config.")
    model.load_state_dict(tensors, strict=False)
    if dtype is not None:
        for layer_id in config.layer_ids:
            model.model.layers[layer_id].engram.to(dtype=dtype)
    return config
