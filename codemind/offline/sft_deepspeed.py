"""Long-context FIM SFT for CodeMind on AMD (ROCm) or NVIDIA GPUs with DeepSpeed ZeRO.

The GPU counterpart of sft_tpu.py, for 12K-token training on MI300X:

* Starts from the RLHF/DPO model (codemind-all) and switches its 96-token sliding window to
  full attention, on load and in the export.
* MoE: 4 routed rank-8 adapters (top-2) on the last 16 of 28 decoder layers.
* What is trained (--train):
      moe-ffn  (default) routers + rank-8 adapters + the FFN of those 16 layers, about 665M
               parameters; attention, embeddings and the first 12 layers stay frozen
      full     all 1.5B parameters plus the MoE (as sft_tpu.py)
      adapters routers and adapters only (about 5M)
* 12,288 tokens per example by default (repo context + file + gap), PyTorch SDPA attention
  (flash / memory-efficient kernels on ROCm and CUDA) and gradient checkpointing.
* Only the scored positions (the middle and EOS, at most --score-tokens per example) go
  through the 151,936-word output layer: about 1 GB of logits instead of 12 GB per example.
* Batches are padded to their longest example (rounded up to 256), not to --max-length.
* DeepSpeed ZeRO (--zero-stage 2 by default) shards the optimizer state and gradients over the
  GPUs; bf16 compute with fp32 master weights. --offload-optimizer keeps the optimizer in CPU RAM.
  Data parallel: every GPU reads its own slice of the FIM shards.

On one MI300X (192 GB) the default run needs about 25-40 GB; ZeRO matters when you train
--train full on several GPUs, or a larger model.

Launch from the project root (codemind/):

    pip install deepspeed            # ROCm: use the ROCm build of PyTorch first
    deepspeed --num_gpus 1 offline/sft_deepspeed.py --data data/fim-editor-v2/train \\
        --eval-data data/fim-editor-v2/validation --output-dir checkpoints/codemind_sft_12k --steps 20000
    deepspeed --num_gpus 8 offline/sft_deepspeed.py ...        (8 x MI300X: 8x the examples per step)
    torchrun --nproc_per_node 8 offline/sft_deepspeed.py ...   (also works)

Engram conditional memory (--engram, DeepSeek arXiv:2601.07372; see codemind_engram.py):
    hashed 2-/3-gram embedding tables with context-aware gating, added before decoder layers
    1 and 5 by default (about 272M new parameters). They start as an exact no-op and are always
    trained: tables at --engram-lr (default 5x --moe-lr, no weight decay, as in the paper),
    projections at --moe-lr.

    deepspeed --num_gpus 1 offline/sft_deepspeed.py --engram --data ... --output-dir checkpoints/codemind_sft_engram ...

Outputs in --output-dir/final (the same layout as sft_tpu.py):
    base/               the fine-tuned Qwen2 checkpoint, full attention (bf16 safetensors + tokenizer)
    moe.safetensors     routers and expert adapters
    engram.safetensors  Engram tables, projections and token map (only with --engram)
The VS Code worker loads that folder directly (codemind.modelPath = .../final), in 8-bit too.
"""

import argparse
import json
import os
import shutil
import sys
from itertools import islice
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F

from codemind_engram import (ENGRAM_FILE, EngramConfig, engram_state,
                             install_engram_from_tokenizer, is_engram, is_engram_table, parse_layers,
                             save_engram)
from fim_training_state import FIMShards, checkpoint_identity
from qwen_sparse_mlp import SparseQwenAdapterMLP, install_sparse_mlps, resolve_layers
from sft_tpu import (XlaFriendlyAdapterMLP, attention_config, check_base_checkpoint, clean_name,
                     default_base_checkpoint, encode_rows, is_moe, lr_factor, make_batch)
from run_moe_fim import FIM_TOKENS

PAD_MULTIPLE = 256
TRAIN_CHOICES = ("moe-ffn", "full", "adapters")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=default_base_checkpoint(),
                        help="Starting model. Default: the previous RLHF/DPO model, codemind-all.")
    parser.add_argument("--allow-plain-qwen", action="store_true",
                        help="Allow starting from the original Qwen2.5-Coder-1.5B Base instead of codemind-all.")
    parser.add_argument("--data", type=Path, required=True, help="FIM JSONL file or directory of part-*.jsonl.")
    parser.add_argument("--eval-data", type=Path, help="Validation JSONL file or directory (optional).")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True, help="Total optimizer steps.")
    parser.add_argument("--train", choices=TRAIN_CHOICES, default="moe-ffn",
                        help="moe-ffn: rank-8 adapters + FFN of the MoE layers (~665M, default); "
                             "full: every parameter; adapters: routers and adapters only.")
    parser.add_argument("--batch-size", type=int, default=2, help="Examples per GPU per micro-step.")
    parser.add_argument("--grad-accum", type=int, default=8, help="Micro-steps per optimizer step.")
    parser.add_argument("--max-length", type=int, default=12288,
                        help="Tokens per example including repo context (sft_tpu.py: 4096).")
    parser.add_argument("--score-tokens", type=int, default=1024,
                        help="Most scored positions (middle + EOS) per example sent through the output layer.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Peak learning rate for the FFN / Base weights.")
    parser.add_argument("--moe-lr", type=float, default=1e-4, help="Peak learning rate for routers and adapters.")
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine decay floor as a share of peak.")
    parser.add_argument("--balance-weight", type=float, default=0.01)
    parser.add_argument("--adapter-rank", type=int, default=8)
    parser.add_argument("--moe-layers", default="last16",
                        help="Decoder layers with routed adapters: last16 (default), last2, all, 12-27, 0,4,8, every2.")
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--attn", choices=("sdpa", "flash_attention_2", "eager"), default="sdpa",
                        help="Attention kernels. eager stores a full 12K x 12K score matrix per head: avoid.")
    parser.add_argument("--zero-stage", type=int, choices=(0, 1, 2, 3), default=2)
    parser.add_argument("--offload-optimizer", action="store_true", help="Keep the optimizer state in CPU RAM.")
    parser.add_argument("--no-gradient-checkpointing", action="store_true",
                        help="Keep all activations (faster, much more memory at 12K tokens).")
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--eval-batches", type=int, default=8, help="Validation batches per GPU per evaluation.")
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--resume", action="store_true", help="Continue from --output-dir/ckpt (latest).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--engram", action="store_true",
                        help="Add Engram conditional memory (hashed N-gram tables with context-aware gating).")
    parser.add_argument("--engram-layers", default="1,5",
                        help="0-indexed decoder layers that get an Engram module (paper: early layers, split 2+6).")
    parser.add_argument("--engram-max-ngram", type=int, default=3, help="Largest N-gram order (orders 2..N).")
    parser.add_argument("--engram-heads", type=int, default=8, help="Hash heads per N-gram order.")
    parser.add_argument("--engram-dim", type=int, default=256, help="Embedding size per N-gram order (all heads).")
    parser.add_argument("--engram-table-size", type=int, default=262_144,
                        help="Rows per hash head (rounded up to a distinct prime).")
    parser.add_argument("--engram-lr", type=float,
                        help="Peak learning rate for the Engram tables. Default: 5x --moe-lr (the paper's multiplier).")
    parser.add_argument("--engram-no-compress", action="store_true",
                        help="Hash raw token ids instead of the paper's compressed (lowercased, normalized) ids.")
    parser.add_argument("--local_rank", "--local-rank", type=int, default=-1, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.engram_lr is None:
        args.engram_lr = 5 * args.moe_lr
    args.engram_config = EngramConfig(
        layer_ids=parse_layers(args.engram_layers), max_ngram=args.engram_max_ngram,
        heads_per_ngram=args.engram_heads, embed_per_ngram=args.engram_dim,
        table_size=args.engram_table_size, seed=args.seed, compress_tokens=not args.engram_no_compress,
    ) if args.engram else None
    if min(args.steps, args.batch_size, args.grad_accum, args.max_length, args.score_tokens, args.log_every) < 1:
        parser.error("Steps, batch size, accumulation, token limits and log interval must be positive.")
    if (args.output_dir / "final").exists():
        parser.error(f"{args.output_dir / 'final'} already exists; choose a new --output-dir.")
    if args.resume and not (args.output_dir / "ckpt" / "latest").is_file():
        parser.error(f"No checkpoint to resume in {args.output_dir / 'ckpt'}.")
    return args


# --------------------------------------------------------------------------- model

def build_model(args, checkpoint, tokenizer):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, use_safetensors=True, dtype=torch.float32,
        attn_implementation=args.attn, config=attention_config(checkpoint, None),   # full attention
    )
    if model.config.model_type != "qwen2":
        raise SystemExit("Expected a Qwen2 checkpoint.")
    if getattr(model.config, "tie_word_embeddings", False):
        model.lm_head.weight = model.model.embed_tokens.weight
    layers = resolve_layers(args.moe_layers, len(model.model.layers))
    install_sparse_mlps(model, layers, num_experts=args.num_experts, top_k=args.top_k,
                        adapter_rank=args.adapter_rank, train_base=args.train != "adapters")
    for module in model.modules():
        if type(module) is SparseQwenAdapterMLP:
            module.__class__ = XlaFriendlyAdapterMLP       # explicit casts: runs in bf16
    if args.engram_config is not None:
        args.engram_config.validate(len(model.model.layers))
        install_engram_from_tokenizer(model, args.engram_config, tokenizer)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(trainable(name, args.train))
    model.config.use_cache = False
    if not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.train(), layers


def trainable(name, mode):
    if is_engram(name):
        return True                                       # new modules: always trained
    if mode == "full":
        return True
    if mode == "adapters":
        return is_moe(name)
    return is_moe(name) or ".mlp.base." in name          # moe-ffn: adapters + FFN of the MoE layers


def keep_scored_positions(model):
    """Forward hook on the final norm: only the gathered positions reach lm_head. The index
    (batch, score_tokens) is set before every forward; None keeps every position."""
    state = {"index": None}

    def hook(_module, _inputs, output):
        index = state["index"]
        if index is None:
            return output
        return output.gather(1, index.unsqueeze(-1).expand(-1, -1, output.shape[-1]))

    model.model.norm.register_forward_hook(hook)
    return state


def scored_targets(labels, score_tokens):
    """Hidden-state positions whose next token is scored, and those tokens: (index, targets),
    both (batch, score_tokens), padded with position 0 / -100. Returns the count cut off."""
    batch = labels.shape[0]
    index = torch.zeros(batch, score_tokens, dtype=torch.long)
    targets = torch.full((batch, score_tokens), -100, dtype=torch.long)
    cut = 0
    for row in range(batch):
        positions = (labels[row, 1:] != -100).nonzero().flatten()
        cut += max(0, len(positions) - score_tokens)
        positions = positions[:score_tokens]
        index[row, :len(positions)] = positions
        targets[row, :len(positions)] = labels[row, positions + 1]
    return index, targets, cut


def batch_length(encoded, max_length):
    longest = max((len(item[0]) for item in encoded if item is not None), default=PAD_MULTIPLE)
    return min(max_length, -(-longest // PAD_MULTIPLE) * PAD_MULTIPLE)


# --------------------------------------------------------------------- export

def write_export(checkpoint, state, target, engram_config=None):
    """A plain Qwen2 checkpoint (trained FFN merged back) plus moe.safetensors, as sft_tpu.py writes,
    and engram.safetensors when Engram was trained."""
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    state = {clean_name(name): tensor.detach().cpu() for name, tensor in state.items()}
    engram = engram_state(state)
    if bool(engram) != (engram_config is not None):
        raise RuntimeError("Engram weights and the Engram config do not agree.")
    state = {name: tensor for name, tensor in state.items() if name not in engram}
    moe = {name: tensor.float().contiguous() for name, tensor in state.items() if is_moe(name)}
    base = {name.replace(".mlp.base.", ".mlp."): tensor.float() for name, tensor in state.items() if not is_moe(name)}
    plain = AutoModelForCausalLM.from_config(attention_config(checkpoint, None), dtype=torch.float32)
    missing, unexpected = plain.load_state_dict(base, strict=False)
    missing = [name for name in missing if name != "lm_head.weight"]
    if missing or unexpected:
        raise RuntimeError(f"Export mismatch. Missing: {missing[:5]} Unexpected: {unexpected[:5]}")
    plain.tie_weights()
    (target / "base").mkdir(parents=True, exist_ok=True)
    plain.to(torch.bfloat16).save_pretrained(target / "base", safe_serialization=True)
    AutoTokenizer.from_pretrained(checkpoint, local_files_only=True).save_pretrained(target / "base")
    save_file(moe, str(target / "moe.safetensors"))
    if engram_config is not None:
        save_engram(engram, engram_config, target / ENGRAM_FILE)


# --------------------------------------------------------------------------- train

def main():
    args = parse_args()
    import deepspeed
    import torch.distributed as dist
    from transformers import AutoTokenizer

    check_base_checkpoint(args)
    deepspeed.init_distributed(dist_backend=os.environ.get("CODEMIND_DIST_BACKEND"))   # default: nccl/rccl
    rank, world = dist.get_rank(), dist.get_world_size()
    master = rank == 0
    local_rank = int(os.environ.get("LOCAL_RANK", max(args.local_rank, 0)))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    torch.manual_seed(args.seed)
    checkpoint = args.checkpoint

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    marker_ids = [tokenizer.convert_tokens_to_ids(token) for token in FIM_TOKENS]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    model, layers = build_model(args, checkpoint, tokenizer)
    scored = keep_scored_positions(model)
    captured = []
    for module in model.modules():
        if isinstance(module, SparseQwenAdapterMLP):
            module.router.register_forward_hook(
                lambda _m, _i, logits, top_k=module.top_k: captured.append((logits, top_k)))

    groups = {"decay": [], "no_decay": [], "moe": [], "engram_table": [], "engram": []}
    counts = {key: 0 for key in groups}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if is_engram_table(name):
            key = "engram_table"
        elif is_engram(name):
            key = "engram"
        elif is_moe(name):
            key = "moe"
        else:
            key = "decay" if parameter.dim() >= 2 and "embed" not in name else "no_decay"
        groups[key].append(parameter)
        counts[key] += parameter.numel()
    # Engram (paper): Adam on the embedding tables with a 5x learning rate and no weight decay.
    specs = [("decay", args.lr, args.weight_decay), ("no_decay", args.lr, 0.0), ("moe", args.moe_lr, 0.0),
             ("engram_table", args.engram_lr, 0.0), ("engram", args.moe_lr, 0.0)]
    param_groups = [{"params": groups[key], "lr": lr, "weight_decay": decay} for key, lr, decay in specs if groups[key]]
    peaks = [group["lr"] for group in param_groups]
    if args.offload_optimizer:
        from deepspeed.ops.adam import DeepSpeedCPUAdam
        optimizer = DeepSpeedCPUAdam(param_groups, betas=(0.9, 0.95), eps=1e-8)
    else:
        optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.95), eps=1e-8)

    zero = {"stage": args.zero_stage, "overlap_comm": True, "contiguous_gradients": True,
            "reduce_bucket_size": 200_000_000, "allgather_bucket_size": 200_000_000}
    if args.offload_optimizer:
        zero["offload_optimizer"] = {"device": "cpu", "pin_memory": True}
    if args.zero_stage == 3:
        zero["stage3_gather_16bit_weights_on_model_save"] = True
    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "gradient_clipping": 1.0,
        "bf16": {"enabled": True},
        "zero_optimization": zero,
        "zero_allow_untested_optimizer": True,
        "steps_per_print": 10 ** 9,
        "wall_clock_breakdown": False,
    }
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)
    device = engine.device

    shards = FIMShards(args.data)
    run = {
        "base": checkpoint_identity(checkpoint), "data": shards.identity, "world": world,
        "batch_size": args.batch_size, "grad_accum": args.grad_accum, "max_length": args.max_length,
        "score_tokens": args.score_tokens, "train": args.train, "adapter_rank": args.adapter_rank,
        "moe_layers": args.moe_layers, "num_experts": args.num_experts, "top_k": args.top_k,
        "zero_stage": args.zero_stage,
    }
    if args.engram_config is not None:          # only added with --engram: older checkpoints still resume
        run["engram"] = args.engram_config.to_json()
    run = json.loads(json.dumps(run))
    ckpt_dir = args.output_dir / "ckpt"
    step, cursor = 0, (0, 0, 0)
    if args.resume:
        _, client = engine.load_checkpoint(str(ckpt_dir))
        if client is None or client.get("run") != run:
            raise SystemExit("The checkpoint needs the same Base, data, GPU count, batch size, accumulation, "
                             "token limits, trained part, MoE layout and ZeRO stage.")
        step, cursor = client["step"], tuple(client["cursor"])
    if step >= args.steps:
        raise SystemExit("--steps is a total target and must exceed the checkpoint step.")

    per_micro = world * args.batch_size
    per_step = per_micro * args.grad_accum
    if master:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        total = sum(counts.values())
        print(f"SFT on {world} GPU(s) with DeepSpeed ZeRO-{args.zero_stage} from step {step}: "
              f"{args.batch_size} x {args.grad_accum} examples per GPU per step ({per_step} total), up to "
              f"{args.max_length} tokens, full attention ({args.attn}). MoE layers {layers[0]}-{layers[-1]} "
              f"({len(layers)}), {args.num_experts} rank-{args.adapter_rank} adapters top-{args.top_k}. "
              f"Trained ({args.train}): {total:,} parameters (adapters/routers {counts['moe']:,}, "
              f"other {total - counts['moe']:,}).", flush=True)
        if args.engram_config is not None:
            engram_total = counts["engram_table"] + counts["engram"]
            print(f"Engram on layers {args.engram_config.layer_ids}: {engram_total:,} parameters "
                  f"(tables {counts['engram_table']:,} at lr {args.engram_lr:g}, no weight decay), "
                  f"{args.engram_config.max_ngram}-gram max, {args.engram_config.heads_per_ngram} heads, "
                  f"compressed tokens: {args.engram_config.compress_tokens}.", flush=True)

    def to_batch(encoded):
        length = batch_length(encoded, args.max_length)
        inputs, labels, real = make_batch(encoded, args.batch_size, length, pad_id)
        index, targets, cut = scored_targets(labels, args.score_tokens)
        return [t.to(device) for t in (inputs, real, index, targets)], cut

    def forward_loss(inputs, real, index, targets):
        captured.clear()
        scored["index"] = index
        logits = engine(input_ids=inputs, use_cache=False).logits          # (batch, score_tokens, vocab)
        scored["index"] = None
        fim_loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1),
                                   ignore_index=-100, reduction="sum") / (targets != -100).sum().clamp(min=1)
        mask = real.reshape(-1, 1).float()
        tokens = mask.sum().clamp(min=1)
        balance = []
        for scores, top_k in captured:
            scores = scores.float()
            probabilities = (scores.softmax(dim=-1) * mask).sum(dim=0) / tokens
            choices = scores.topk(top_k, dim=-1).indices
            picks = F.one_hot(choices, num_classes=scores.shape[-1]).float().sum(dim=1) / top_k
            shares = (picks * mask).sum(dim=0) / tokens
            balance.append(scores.shape[-1] * (probabilities * shares).sum())
        balance_loss = torch.stack(balance).mean() if balance else fim_loss.new_zeros(())
        return fim_loss, balance_loss

    eval_batches = []
    if args.eval_data:
        rows = list(islice(FIMShards(args.eval_data).rows(), args.eval_batches * world * args.batch_size))
        for number in range(args.eval_batches):
            start = (number * world + rank) * args.batch_size
            encoded, _ = encode_rows(rows[start:start + args.batch_size], tokenizer, marker_ids, args.max_length)
            if encoded and any(item is not None for item in encoded):
                eval_batches.append(encoded)

    def evaluate():
        if not eval_batches:
            return None
        engine.eval()
        total = torch.zeros((), device=device)
        with torch.no_grad():
            for encoded in eval_batches:
                tensors, _ = to_batch(encoded)
                total += forward_loss(*tensors)[0].detach()
        engine.train()
        count = torch.tensor(float(len(eval_batches)), device=device)
        dist.all_reduce(total)
        dist.all_reduce(count)
        return (total / count).item()

    rows = shards.rows(cursor)
    skipped = cut_tokens = 0
    last_step, last_time = step, perf_counter()
    exhausted = False
    while step < args.steps and not exhausted:
        factor = lr_factor(step, args)
        for group, peak in zip(engine.optimizer.param_groups, peaks):
            group["lr"] = peak * factor
        for _micro in range(args.grad_accum):
            chunk = list(islice(rows, per_micro))
            if len(chunk) < per_micro:
                exhausted = True
                break
            encoded, bad = encode_rows(chunk[rank * args.batch_size:(rank + 1) * args.batch_size],
                                       tokenizer, marker_ids, args.max_length)
            skipped += bad
            cursor = chunk[-1][3]
            tensors, cut = to_batch(encoded)
            cut_tokens += cut
            fim_loss, balance_loss = forward_loss(*tensors)
            engine.backward(fim_loss + args.balance_weight * balance_loss)   # DeepSpeed divides by grad_accum
            engine.step()                                                     # optimizer step on the last micro-step
        if exhausted:
            break
        step += 1

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            grad_norm = engine.get_global_grad_norm()
            if master:
                now = perf_counter()
                print(json.dumps({
                    "step": step, "examples_per_second": round((step - last_step) * per_step / (now - last_time), 2),
                    "lr": float(f"{engine.optimizer.param_groups[0]['lr']:.3g}"),
                    "fim_loss": round(fim_loss.item(), 4), "balance_loss": round(balance_loss.item(), 4),
                    "grad_norm": round(float(grad_norm), 4) if grad_norm is not None else None,
                    "skipped_gpu0": skipped, "unscored_tokens_gpu0": cut_tokens,
                }), flush=True)
                last_step, last_time = step, perf_counter()
        if args.eval_every and step % args.eval_every == 0:
            eval_loss = evaluate()
            if master and eval_loss is not None:
                print(json.dumps({"step": step, "eval_fim_loss": round(eval_loss, 4)}), flush=True)
            last_time = perf_counter()
        if args.checkpoint_every and step % args.checkpoint_every == 0 and step < args.steps:
            tag = f"step-{step:07d}"
            engine.save_checkpoint(str(ckpt_dir), tag=tag, client_state={"step": step, "cursor": list(cursor), "run": run})
            dist.barrier()
            if master:
                for old in ckpt_dir.glob("step-*"):
                    if old.name != tag:
                        shutil.rmtree(old, ignore_errors=True)
                print(f"Saved checkpoint at step {step}: {ckpt_dir / tag}", flush=True)
            last_time = perf_counter()

    if master and exhausted:
        print(f"Training data exhausted at step {step}.", flush=True)
    if not (args.eval_every and step % args.eval_every == 0):
        eval_loss = evaluate()
        if master and eval_loss is not None:
            print(json.dumps({"step": step, "eval_fim_loss": round(eval_loss, 4)}), flush=True)

    if args.zero_stage == 3:
        state = engine._zero3_consolidated_16bit_state_dict()   # collective: every rank calls it
    else:
        state = engine.module.state_dict()
    if master:
        final = args.output_dir / "final"
        write_export(checkpoint, state, final, args.engram_config)
        print(f"Exported the fine-tuned Base to {final / 'base'} and the MoE weights to {final / 'moe.safetensors'}"
              + (f", Engram to {final / ENGRAM_FILE}" if args.engram_config is not None else "")
              + f". Finished at step {step}.", flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
