"""Fixed-shape candidate sampling for TPU / XLA: one compile per prompt bucket, not per token."""
from __future__ import annotations
import time
from typing import List, Optional, Sequence
import torch

NEG_INF = float("-inf")


def _sample_next(logits, do_sample, temperature, top_p, top_k=512):
    if not do_sample:
        return logits.argmax(-1)
    logits = logits / max(temperature, 1e-5)
    k = min(top_k, logits.shape[-1])
    vals, idx = logits.topk(k, dim=-1)
    if top_p < 1.0:
        probs = vals.softmax(-1)
        cum = probs.cumsum(-1)
        vals = vals.masked_fill((cum - probs) > top_p, NEG_INF)
    u = torch.rand_like(vals).clamp(1e-10, 1.0 - 1e-7)
    choice = (vals - torch.log(-torch.log(u))).argmax(-1, keepdim=True)
    return idx.gather(-1, choice).squeeze(-1)


@torch.no_grad()
def fixed_shape_generate(model, input_ids, attention_mask, max_new_tokens, stop_ids, *, do_sample,
                         temperature=1.0, top_p=1.0, pad_id=0, sync=None, check_every=32):
    B, L = input_ids.shape
    dev = input_ids.device
    ids = torch.cat([input_ids, torch.full((B, max_new_tokens), pad_id, dtype=input_ids.dtype, device=dev)], 1)
    mask = torch.cat([attention_mask.to(input_ids.dtype),
                      torch.zeros((B, max_new_tokens), dtype=input_ids.dtype, device=dev)], 1)
    out = torch.full((B, max_new_tokens), pad_id, dtype=input_ids.dtype, device=dev)
    stops = torch.tensor(list(stop_ids) or [-1], dtype=input_ids.dtype, device=dev)
    finished = torch.zeros(B, dtype=torch.bool, device=dev)
    cur = torch.tensor([L], dtype=torch.long, device=dev)
    step = torch.tensor([0], dtype=torch.long, device=dev)
    pad_col = torch.full((B,), pad_id, dtype=input_ids.dtype, device=dev)
    decoder = model.get_decoder()
    if sync:
        sync()
    for t in range(max_new_tokens):
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        h = decoder(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False).last_hidden_state
        last = h.index_select(1, cur - 1)
        logits = model.lm_head(last)[:, 0, :].float()
        nxt = _sample_next(logits, do_sample, temperature, top_p)
        nxt = torch.where(finished, pad_col, nxt)
        finished = finished | (nxt[:, None] == stops[None, :]).any(-1)
        ids = ids.index_copy(1, cur, nxt[:, None])
        mask = mask.index_copy(1, cur, torch.ones_like(nxt)[:, None])
        out = out.index_copy(1, step, nxt[:, None])
        cur = cur + 1
        step = step + 1
        if sync:
            sync()
        if (t + 1) % check_every == 0 and t + 1 < max_new_tokens and bool(finished.all()):
            break
    return out


def _xla_sync():
    try:
        import torch_xla
        return torch_xla.sync
    except (ImportError, AttributeError):
        import torch_xla.core.xla_model as xm
        return xm.mark_step


def _compile_count() -> Optional[int]:
    try:
        import torch_xla.debug.metrics as met
        d = met.metric_data("CompileTime")
        return int(d[0]) if d else 0
    except Exception:
        return None


def sample_batch(gen, records) -> List[List[str]]:
    tok, cfg, model = gen._tokenizer, gen.cfg, gen._model
    k = gen.samples_per_prompt
    rows_per_chunk = int(getattr(cfg, "xla_rows", 32) or 32)
    if not getattr(gen, "_xla_ready", False):
        try:
            model.set_attn_implementation("eager")
        except Exception:
            model.config._attn_implementation = "eager"
        gen._xla_ready = True
    tok.truncation_side = "left"
    enc = tok([r.prompt for r in records], add_special_tokens=False,
              truncation=True, max_length=cfg.max_prompt_tokens)
    longest = max(len(x) for x in enc["input_ids"])
    target = gen._bucket_len(longest)
    batch = tok.pad(enc, padding="max_length", max_length=target, return_tensors="pt")
    ids = batch["input_ids"].repeat_interleave(k, 0)
    mask = batch["attention_mask"].repeat_interleave(k, 0)
    n_rows = ids.shape[0]
    sync = _xla_sync() if gen._device.type == "xla" else None
    t0 = time.time()
    gen_rows: List[List[int]] = []
    for s in range(0, n_rows, rows_per_chunk):
        ci, cm = ids[s:s + rows_per_chunk], mask[s:s + rows_per_chunk]
        n = ci.shape[0]
        if n < rows_per_chunk:
            ci = torch.cat([ci, ci[:1].expand(rows_per_chunk - n, -1)])
            cm = torch.cat([cm, cm[:1].expand(rows_per_chunk - n, -1)])
        o = fixed_shape_generate(
            model, ci.to(gen._device), cm.to(gen._device), cfg.max_new_tokens, gen._stop_ids,
            do_sample=cfg.do_sample, temperature=cfg.temperature, top_p=cfg.top_p,
            pad_id=tok.pad_token_id, sync=sync)
        gen_rows.extend(o[:n].cpu().tolist())
    print(f"[xla_gen] {len(records)} prompts x {k} samples, bucket {target}: "
          f"{time.time() - t0:.0f}s, XLA compiles so far: {_compile_count()}", flush=True)
    stop = set(gen._stop_ids)
    fills: List[List[str]] = []
    for i in range(len(records)):
        cands = []
        for row in gen_rows[i * k:(i + 1) * k]:
            cut = next((j for j, t in enumerate(row) if t in stop), len(row))
            cands.append(tok.decode(row[:cut], skip_special_tokens=True))
        fills.append(cands)
    return fills
