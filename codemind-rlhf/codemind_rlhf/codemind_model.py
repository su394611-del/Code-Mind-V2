"""Load and save CodeMind training exports (base/ + moe.safetensors + engram.safetensors).

The SFT stage (codemind/offline/sft_deepspeed.py) writes

    final/base/               plain Qwen2 checkpoint (full attention) + tokenizer
    final/moe.safetensors     routers and rank-8 expert adapters (and trained FFN weights)
    final/engram.safetensors  Engram conditional memory (only with --engram)

A plain AutoModelForCausalLM.from_pretrained(final/base) silently drops the MoE adapters and
Engram. This module loads the whole model for candidate generation, the DPO policy, the frozen
DPO reference and the eval, and writes the DPO result back in the same three-part layout, so
the VS Code worker, run_moe_fim.py and eval_codegen.py load it unchanged.

A plain Qwen2 folder (config.json, no moe/engram files) still loads as before.

The MoE and Engram code comes from the codemind project's offline/ folder, found at
$CODEMIND_OFFLINE, ../codemind/offline (next to this repo) or the laptop path.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
OFFLINE_CANDIDATES = (
    REPO.parent / "codemind" / "offline",
    Path(r"C:\HF_Projects\1\2\7\codemind\offline"),
)


def offline_dir() -> Path:
    override = os.environ.get("CODEMIND_OFFLINE")
    candidates = ((Path(override),) if override else ()) + OFFLINE_CANDIDATES
    for candidate in candidates:
        if (candidate / "qwen_sparse_mlp.py").is_file() and (candidate / "codemind_engram.py").is_file():
            if str(candidate) not in sys.path:
                sys.path.insert(0, str(candidate))
            return candidate
    raise SystemExit("CodeMind offline/ folder (qwen_sparse_mlp.py, codemind_engram.py) not found. "
                     "Put codemind/ next to codemind-rlhf/ or set CODEMIND_OFFLINE.")


def resolve(path: str | Path) -> Tuple[Path, Optional[Path], Optional[Path]]:
    """(base folder, moe.safetensors or None, engram.safetensors or None)."""
    path = Path(path)
    base = path / "base" if (path / "base" / "config.json").is_file() else path
    moe = next((p for p in (path / "moe.safetensors", base / "moe.safetensors") if p.is_file()), None)
    engram = next((p for p in (path / "engram.safetensors", base / "engram.safetensors") if p.is_file()), None)
    return base, moe, engram


def is_codemind_export(path: str | Path) -> bool:
    _, moe, engram = resolve(path)
    return moe is not None or engram is not None


def _full_attention_config(base: Path):
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(base)
    windowed = sum(kind == "sliding_attention" for kind in (getattr(config, "layer_types", None) or []))
    if getattr(config, "use_sliding_window", False) or windowed:
        print(f"[codemind_model] {base}: switching {windowed or 'all'} sliding-window layers to full attention",
              flush=True)
        config.use_sliding_window = False
        config.sliding_window = None
        if getattr(config, "layer_types", None):
            config.layer_types = ["full_attention"] * config.num_hidden_layers
    return config


def load_model(path: str | Path, dtype, attn_implementation: Optional[str] = None):
    """Qwen2 + MoE adapters + Engram from a CodeMind export, or a plain HF model folder."""
    import torch
    from transformers import AutoModelForCausalLM

    base, moe, engram = resolve(path)
    kwargs = {"dtype": dtype}
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
    if moe is None and engram is None:
        return AutoModelForCausalLM.from_pretrained(path, **kwargs)

    offline_dir()
    from codemind_engram import load_engram
    from qwen_sparse_mlp import SparseQwenAdapterMLP, file_has_ffn, install_from_moe_file, moe_training_parameters
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(base, config=_full_attention_config(base), **kwargs)
    if getattr(model.config, "tie_word_embeddings", False):
        model.lm_head.weight = model.model.embed_tokens.weight
    notes = []
    if moe is not None:
        tensors = load_file(str(moe))
        layout = install_from_moe_file(model, moe)
        expected = dict(moe_training_parameters(model, include_base=file_has_ffn(tensors)))
        if tensors.keys() != expected.keys() or any(tensors[n].shape != p.shape for n, p in expected.items()):
            raise SystemExit(f"{moe} does not match the MoE layout it describes.")
        with torch.no_grad():
            for name, parameter in expected.items():
                parameter.copy_(tensors[name].to(parameter.dtype))
        for module in model.modules():                  # explicit casts: bf16 reference / autocast safe
            if type(module) is SparseQwenAdapterMLP:
                module.__class__ = __getattr__("CastSafeAdapterMLP")
        model.to(dtype)
        notes.append(f"MoE layers {layout['layers'][0]}-{layout['layers'][-1]} ({len(layout['layers'])})")
    if engram is not None:
        tokenizer = AutoTokenizer.from_pretrained(base)
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        config = load_engram(model, engram, pad, dtype=dtype)
        notes.append(f"Engram layers {config.layer_ids}")
    model.requires_grad_(True)
    model._codemind_source = str(base)
    print(f"[codemind_model] loaded {path}: Qwen2 + {', '.join(notes)}", flush=True)
    return model


def _cast_safe_class():
    import torch
    offline_dir()
    from qwen_sparse_mlp import SparseQwenAdapterMLP

    class _CastSafeAdapterMLP(SparseQwenAdapterMLP):
        """SparseQwenAdapterMLP with explicit casts (same math as sft_tpu.XlaFriendlyAdapterMLP),
        so a bf16 reference model and fp32-policy autocast both run."""

        def forward(self, hidden_states):
            tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
            intermediate = self.base.act_fn(self.base.gate_proj(tokens)) * self.base.up_proj(tokens)
            output = self.base.down_proj(intermediate)
            scores, choices = self.router(tokens.to(self.router.weight.dtype)).float().topk(self.top_k, dim=-1)
            weights = scores.softmax(dim=-1)
            experts = len(self.adapters)
            routing = weights.new_zeros(tokens.shape[0], experts).scatter(1, choices, weights)
            down = torch.cat([adapter[0].weight for adapter in self.adapters])
            up = torch.cat([adapter[1].weight for adapter in self.adapters], dim=1)
            low = (intermediate.to(down.dtype) @ down.t()).float()
            low = (low.view(tokens.shape[0], experts, -1) * routing.unsqueeze(-1)).flatten(1)
            correction = (low.to(up.dtype) @ up.t()).float()
            return (output.float() + correction).to(output.dtype).reshape_as(hidden_states)

    return _CastSafeAdapterMLP


class _Lazy:
    cls = None


def __getattr__(name):            # CastSafeAdapterMLP is built on first use (needs offline/ on sys.path)
    if name == "CastSafeAdapterMLP":
        if _Lazy.cls is None:
            _Lazy.cls = _cast_safe_class()
        return _Lazy.cls
    raise AttributeError(name)


def has_codemind_parts(model) -> bool:
    return any(".mlp.router." in n or ".engram." in n for n, _ in model.named_parameters())


def save_model(model, tokenizer, out_dir: str | Path, fp32: bool = True) -> Path:
    """Write base/ (plain Qwen2, full attention), moe.safetensors and engram.safetensors."""
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    offline_dir()
    from codemind_engram import ENGRAM_FILE, engram_state, save_engram

    out_dir = Path(out_dir)
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    engram = engram_state(state)
    state = {n: t for n, t in state.items() if n not in engram}
    is_moe = lambda n: ".mlp.router." in n or ".mlp.adapters." in n   # noqa: E731
    moe = {n: t.float().contiguous() for n, t in state.items() if is_moe(n)}
    base = {n.replace(".mlp.base.", ".mlp."): t.float() for n, t in state.items() if not is_moe(n)}
    plain = AutoModelForCausalLM.from_config(_full_attention_config(Path(model._codemind_source)),
                                             dtype=torch.float32)
    missing, unexpected = plain.load_state_dict(base, strict=False)
    missing = [n for n in missing if n != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(f"DPO export mismatch. Missing: {missing[:5]} Unexpected: {unexpected[:5]}")
    plain.tie_weights()
    plain.config.use_cache = True                      # the export is for inference
    plain.generation_config.use_cache = True
    (out_dir / "base").mkdir(parents=True, exist_ok=True)
    (plain if fp32 else plain.to(torch.bfloat16)).save_pretrained(out_dir / "base", safe_serialization=True)
    tokenizer.save_pretrained(out_dir / "base")
    if moe:
        save_file(moe, str(out_dir / "moe.safetensors"))
    if engram:
        save_engram(engram, model._engram_config, out_dir / ENGRAM_FILE)
    print(f"[codemind_model] saved {out_dir}: base/ ({'fp32' if fp32 else 'bf16'})"
          + (", moe.safetensors" if moe else "") + (", engram.safetensors" if engram else ""), flush=True)
    return out_dir


def tokenizer_path(path: str | Path) -> str:
    return str(resolve(path)[0])
