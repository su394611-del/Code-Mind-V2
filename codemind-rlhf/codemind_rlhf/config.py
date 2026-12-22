"""Typed configuration for the CodeMind RLHF pipeline.

A single dataclass tree is the only place you touch to adapt the pipeline
to your environment. Data is read **from local disk only** — set
`data.jsonl_path` to your FIM records. There are two accepted shapes:

    data.source: "synthetic"            -> built-in sample (verification only)
    data.source: "local" + jsonl_path   -> newline-delimited JSON on your disk

The 2M-record CodeMind FIM set is NOT published on your Hugging Face
account (verified 2026-12-01). Point `jsonl_path` at where it actually
lives on this machine.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional, Tuple

Device = Literal["cpu", "cuda", "tpu"]


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DeviceConfig:
    """Where the heavy work runs.

    `num_tpu_cores` is only meaningful when device == "tpu"; for the 8x6Ve
    box you'd pass 8 and the trainer shards with torch XLA.
    """

    device: Device = "cuda"
    num_tpu_cores: int = 8
    mixed_precision: str = "bf16"  # bf16 on TPU / newer GPUs, else "fp16"


# ---------------------------------------------------------------------------
# Data (local only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DataConfig:
    """Where FIM records come from and how they are read.

    Expected record schema (JSONL or HF arrow / Parquet directory):
        {
            "id":       str,
            "language": "python" | "java" | "javascript" | "typescript",
            "prompt":   str,    # FIM context: prefix + "MID" + suffix + "EOT"
            "prefix":   str,    # code before the cursor
            "suffix":   str,    # code after the cursor
            "tests":    [str],  # test commands or test-file contents; [] => no oracle
            "completion": str   # reference / SFT-golden fill (optional)
        }

    `test_timeout_s` caps each subprocess so a hung test can't stall a
    candidate batch. `samples_per_prompt` is how many completion candidates
    the SFT model generates per prompt before reward ranking.
    """

    source: Literal["synthetic", "local"] = "synthetic"
    jsonl_path: Optional[str] = None
    languages: Tuple[str, ...] = ("python", "java", "javascript", "typescript")
    samples_per_prompt: int = 6
    test_timeout_s: int = 15
    max_train_records: int = 20_000   # cap the DPO dataset; 2M is overkill for 1.5B
    seed: int = 2026


# ---------------------------------------------------------------------------
# Candidate generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerationConfig:
    """SFT-model sampling for k-candidate generation.

    `model_name_or_path` is your trained FIM-SFT checkpoint. If it is not
    a real checkpoint the generator uses a trivial mock fill so the whole
    pipeline stays runnable end-to-end for testing.
    """

    model_name_or_path: str = ""   # <- your 1.5B FIM-SFT checkpoint
    batch_size: int = 32           # FIM prompts per generate() call
    max_new_tokens: int = 512
    temperature: float = 0.9
    top_p: float = 0.95
    do_sample: bool = True
    # Where generation runs: "auto" (xla if the run device is tpu, else
    # cuda if available, else cpu), or force "xla" / "cuda" / "cpu".
    device: str = "auto"
    # Prompts are left-padded to a multiple of this many tokens so XLA
    # compiles one graph per bucket instead of one per prompt length.
    prompt_bucket: int = 256
    max_prompt_tokens: int = 1536  # longer prompts are left-truncated
    # Only the CI smoke tests should ever use the mock generator. With a
    # real checkpoint configured, a load failure is now a hard error
    # (previously it silently produced mock pairs and trained DPO on them).
    allow_mock: bool = False


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardConfig:
    """Execution-based reward.

    A candidate is "passing" iff every configured test command (or the
    per-record `tests` list) exits 0 within `test_timeout_s`. Static
    checks (parse / type) are layered on top so a syntactically invalid
    fill is never a winner even if a weak test suite can't tell.
    """

    python_runner: str = "python -m pytest {test} -q"
    java_runner: str = "java {test}"
    javascript_runner: str = "node {test}"
    typescript_runner: str = "npx ts-node {test}"
    include_static_check: bool = True
    # "fast"  : execute the reference completion ONCE per record to
    #           validate the env; rank candidates by static-parse + a
    #           reference-match heuristic. O(records) subprocesses —
    #           the TPU-scalable default.
    # "exec"  : execute every candidate against the record's tests.
    #           O(records * k) subprocesses — strongest signal, slower.
    mode: Literal["fast", "exec"] = "fast"


# ---------------------------------------------------------------------------
# DPO
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DPOConfig:
    # Your SFT checkpoint on disk (last stage of the 2M training). The
    # policy is initialised from it; the reference (frozen) is the same
    # checkpoint, so DPO measures divergence from your SFT base.
    sft_checkpoint: str = ""          # <- set this to your on-disk checkpoint
    policy_name_or_path: str = ""     # defaults to sft_checkpoint
    ref_name_or_path: str = ""        # defaults to sft_checkpoint
    beta: float = 0.1
    lr: float = 5e-6
    epochs: int = 2
    per_device_batch: int = 4
    gradient_accum: int = 4
    max_length: int = 2048
    output_dir: str = "checkpoints/codemind-dpo"
    logging_dir: str = "checkpoints/logs"
    # Keep the trainable policy in fp32 (bf16 autocast still applies).
    policy_fp32: bool = True
    # HF optimizer name. "adafactor" keeps fp32-policy DPO within one TPU
    # chip's 32 GB; "adamw_torch" needs ~12 GB more optimizer state.
    optim: str = "adamw_torch"

    def resolved_policy(self) -> str:
        return self.policy_name_or_path or self.sft_checkpoint

    def resolved_ref(self) -> str:
        return self.ref_name_or_path or self.sft_checkpoint


# ---------------------------------------------------------------------------
# Top-level
# ---------------------------------------------------------------------------


@dataclass
class PipelineConfig:
    device: DeviceConfig = field(default_factory=DeviceConfig)
    data: DataConfig = field(default_factory=DataConfig)
    gen: GenerationConfig = field(default_factory=GenerationConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    dpo: DPOConfig = field(default_factory=DPOConfig)
    # The single language this run trains. Set "all" to train every
    # language in `data.languages` sequentially (one DPO model each).
    language: str = "python"

    def languages_for(self) -> list:
        """Languages this run covers, honouring the `language` field.

        `language == "all"` -> every language in data.languages.
        `language == "<x>"` -> just that one language.
        """
        if self.language == "all":
            return list(self.data.languages)
        return [self.language]

    def language_output_dir(self, lang: str) -> str:
        """Per-language DPO checkpoint dir, e.g. checkpoints/codemind-dpo-python."""
        base = self.dpo.output_dir.rstrip("/").rsplit("-", 1)[0] or self.dpo.output_dir
        return f"{base}-{lang}" if base else f"checkpoints/codemind-dpo-{lang}"

    @classmethod
    def load(cls, path: str | Path) -> "PipelineConfig":
        """Load a JSON config, deep-merging over defaults so partial files
        work. Top-level keys map to nested dataclasses by name."""
        path = Path(path)
        raw = json.loads(path.read_text())
        cfg = cls()
        # Scalar / top-level fields that are not nested dataclasses.
        for key in ("language",):
            if key in raw:
                setattr(cfg, key, raw[key])
        for f in dataclasses.fields(cfg):
            section_name = f.name
            if section_name not in raw:
                continue
            sub = getattr(cfg, section_name)
            if not dataclasses.is_dataclass(sub):
                continue  # scalar field (e.g. language) — already handled above
            defaults = dataclasses.asdict(sub)
            merged = {**defaults, **raw[section_name]}
            if isinstance(sub, DataConfig) and "languages" in merged:
                merged["languages"] = tuple(merged["languages"])
            setattr(cfg, section_name, dataclasses.replace(sub, **merged))
        return cfg


__all__ = [
    "PipelineConfig", "DeviceConfig", "DataConfig", "GenerationConfig",
    "RewardConfig", "DPOConfig",
]
