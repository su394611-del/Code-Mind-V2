"""k-candidate completion generation for each FIM prompt.

Given the SFT base model and `samples_per_prompt`, produce a list of
candidate fills per record. The heavy path uses HF `generate()` with
`do_sample=True`. When `GenerationConfig.model_name_or_path` is empty
or not a real checkpoint, a deterministic mock fill is returned so the
pipeline runs end-to-end in CI / on a box without weights.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .config import GenerationConfig
from .data import FIM_STOP_TOKENS, FimRecord


@dataclass(frozen=True)
class CandidateSet:
    record: FimRecord
    candidates: Sequence[str]  # length == samples_per_prompt

    @property
    def ids(self) -> List[str]:
        base = hashlib.md5(self.record.id.encode()).hexdigest()[:8]
        return [f"{base}-{i:02d}" for i in range(len(self.candidates))]


class CandidateGenerator:
    """Wraps an HF model + tokenizer (or, for CI only, a mock) to emit candidates."""

    def __init__(self, cfg: GenerationConfig, samples_per_prompt: int = 6,
                 run_device: str = "cpu"):
        """`samples_per_prompt` is carried on the DataConfig in this project
        (so the pipeline config file controls it). `run_device` is the
        pipeline's DeviceConfig.device ("cpu" | "cuda" | "tpu"); it picks
        the generation device when cfg.device == "auto".
        """
        self.cfg = cfg
        self.samples_per_prompt = samples_per_prompt
        self.run_device = run_device
        self._model = None
        self._tokenizer = None
        self._device = None
        self._stop_ids: List[int] = []
        if not cfg.model_name_or_path:
            if not cfg.allow_mock:
                import logging
                logging.getLogger(__name__).warning(
                    "No gen.model_name_or_path set: using the MOCK generator. "
                    "Pairs from the mock are only valid for pipeline tests.")
            return
        # A real checkpoint is configured: any failure here is fatal.
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        self._device = self._pick_device()
        from .codemind_model import load_model, tokenizer_path
        # CodeMind exports (base/ + moe.safetensors + engram.safetensors) load whole;
        # a plain Qwen2 folder loads as before.
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_path(cfg.model_name_or_path))
        self._tokenizer.padding_side = "left"
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = load_model(cfg.model_name_or_path, torch.bfloat16).to(self._device)
        self._model.eval()
        # SFT exports carry use_cache=false (a training setting). Without the KV cache every new
        # token re-reads the whole prompt: same answers, but tens of times slower.
        self._model.config.use_cache = True
        self._model.generation_config.use_cache = True
        vocab = self._tokenizer.get_vocab()
        self._stop_ids = [vocab[t] for t in FIM_STOP_TOKENS if t in vocab]
        print(f"[generate] loaded {cfg.model_name_or_path} on {self._device}; "
              f"stop ids={self._stop_ids}")

    def _pick_device(self):
        import torch
        want = self.cfg.device
        if want == "auto":
            if self.run_device == "tpu":
                want = "xla"
            elif torch.cuda.is_available():
                want = "cuda"
            else:
                want = "cpu"
        if want == "xla":
            import torch_xla  # type: ignore
            return torch_xla.device()
        return torch.device(want)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, record: FimRecord) -> CandidateSet:
        return self.generate_batch([record])[0]

    def generate_batch(self, records: Sequence[FimRecord]) -> List[CandidateSet]:
        if self._model is None:
            return [CandidateSet(record=r, candidates=self._mock_candidates(r)) for r in records]
        out: List[CandidateSet] = []
        bs = max(1, self.cfg.batch_size)
        for i in range(0, len(records), bs):
            chunk = list(records[i:i + bs])
            fills = self._sample_batch(chunk)
            out.extend(CandidateSet(record=r, candidates=f) for r, f in zip(chunk, fills))
        return out

    # ------------------------------------------------------------------
    # Real sampling
    # ------------------------------------------------------------------

    def _bucket_len(self, n: int) -> int:
        b = max(1, self.cfg.prompt_bucket)
        return min(self.cfg.max_prompt_tokens, ((n + b - 1) // b) * b)

    def _sample_batch(self, records: Sequence[FimRecord]) -> List[List[str]]:
        if self._device is not None and self._device.type == "xla":
            from . import xla_gen
            return xla_gen.sample_batch(self, records)
        import torch
        tok = self._tokenizer
        tok.truncation_side = "left"
        enc = tok([r.prompt for r in records], add_special_tokens=False,
                  truncation=True, max_length=self.cfg.max_prompt_tokens)
        longest = max(len(ids) for ids in enc["input_ids"])
        target = self._bucket_len(longest)
        batch = tok.pad(enc, padding="max_length", max_length=target, return_tensors="pt")
        batch = {k: v.to(self._device) for k, v in batch.items()}
        k = self.samples_per_prompt
        gen_kwargs = dict(
            do_sample=self.cfg.do_sample,
            num_beams=1,
            max_new_tokens=self.cfg.max_new_tokens,
            num_return_sequences=k,
            eos_token_id=self._stop_ids or None,
            pad_token_id=tok.pad_token_id,
        )
        if self.cfg.do_sample:
            gen_kwargs.update(temperature=self.cfg.temperature, top_p=self.cfg.top_p)
        if self._device.type == "xla":
            # Fixed-size KV cache => one compiled graph per prompt bucket.
            gen_kwargs["cache_implementation"] = "static"
        with torch.no_grad():
            seqs = self._model.generate(**batch, **gen_kwargs)
        seqs = seqs[:, target:].cpu().tolist()
        stop = set(self._stop_ids)
        fills: List[List[str]] = []
        for i in range(len(records)):
            cands = []
            for row in seqs[i * k:(i + 1) * k]:
                cut = next((j for j, t in enumerate(row) if t in stop), len(row))
                cands.append(tok.decode(row[:cut], skip_special_tokens=True))
            fills.append(cands)
        return fills

    # ------------------------------------------------------------------
    # Mock — deterministic, language-aware, runnable without weights
    # ------------------------------------------------------------------

    def _mock_candidates(self, record: FimRecord) -> List[str]:
        """Deterministic mock fills so the reward / DPO path is testable.

        One candidate is the reference `completion` (passes the tests);
        the rest are *corrupted* variants that deliberately break the
        logic so they fail the test oracle. That guarantees a real
        pass/fail spread on every record, so the DPO pair builder always
        has a preference signal.
        """
        n = self.samples_per_prompt
        good = record.completion or "\n"
        # Corruption strategies per language — each one breaks a typical
        # FIM body so the tests fail.
        corruptors = {
            "python": [
                lambda s: s.replace("return", "return None") if "return" in s else s + "\n    raise ValueError('mock')\n",
                lambda s: s.replace("==", "!=") if "==" in s else s,
                lambda s: s + "\n    # mock corruption\n    import random; random.random()",
            ],
            "javascript": [
                lambda s: s.replace("return", "return false;") if "return" in s else s,
                lambda s: s.replace("===", "!==") if "===" in s else s,
            ],
            "java": [
                lambda s: s.replace("return", "return 0;") if "return" in s else s,
            ],
            "typescript": [
                lambda s: s.replace("return", "return undefined;") if "return" in s else s,
            ],
        }
        corrs = corruptors.get(record.language, [lambda s: s + "\n// mock corruption\n"])
        cands = [good]
        for i in range(1, n):
            cands.append(corrs[(i - 1) % len(corrs)](good))
        # De-duplicate: if a corruption produced the same text as another
        # candidate, drop it (the pair builder needs distinct texts).
        seen: set[str] = set()
        deduped: List[str] = []
        for c in cands:
            if c not in seen:
                seen.add(c)
                deduped.append(c)
        # If we lost candidates to dedup, top up with the bug marker.
        bug = {"python": "    raise RuntimeError('mock')\n",
               "javascript": "  throw new Error('mock');\n",
               "java": "  throw new RuntimeException();\n",
               "typescript": "  throw new Error('mock');\n"}.get(record.language, "")
        while len(deduped) < n:
            deduped.append(bug)
        return deduped[:n]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def using_real_model(self) -> bool:
        return self._model is not None

    def sample_size(self) -> int:
        return self.samples_per_prompt


__all__ = ["CandidateGenerator", "CandidateSet"]
