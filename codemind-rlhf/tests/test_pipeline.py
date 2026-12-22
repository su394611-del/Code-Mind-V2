"""Smoke test: run the full A+B+C pipeline on synthetic data with the
mock generator, and verify at least one DPO pair is produced.

Run:
    cd codemind-rlhf
    python -m pytest tests/test_pipeline.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from codemind_rlhf.config import PipelineConfig
from codemind_rlhf.data import load_dataset, FimRecord
from codemind_rlhf.generate import CandidateGenerator
from codemind_rlhf.reward import ExecutionReward, merge_fim
from codemind_rlhf.pairs import build_pairs, build_dataset
from codemind_rlhf.pipeline import Pipeline


def test_load_synthetic():
    cfg = PipelineConfig()
    records = load_dataset(cfg.data)
    assert len(records) >= 20
    langs = {r.language for r in records}
    assert langs <= {"python", "java", "javascript", "typescript"}


def test_load_local_synthetic_jsonl():
    import dataclasses
    cfg = PipelineConfig()
    # The synthetic .jsonl we ship lives at data/synthetic.jsonl
    local_cfg = dataclasses.replace(
        cfg.data,
        source="local",
        jsonl_path=str(Path(__file__).parent.parent / "data" / "synthetic.jsonl"),
        languages=("python", "javascript", "java", "typescript"),
        max_train_records=100,
    )
    recs = load_dataset(local_cfg)
    assert len(recs) >= 4
    # Spot-check the first record
    py = [r for r in recs if r.language == "python"][0]
    assert py.prefix.strip().startswith("def ") or py.prefix.strip().startswith("class ")


def test_merge_fim():
    assert merge_fim("A", "C", "B") == "ABC"


def test_mock_generator_produces_candidates():
    cfg = PipelineConfig()
    gen = CandidateGenerator(cfg.gen)
    records = load_dataset(cfg.data)
    cset = gen.generate(records[0])
    assert len(cset.candidates) == cfg.data.samples_per_prompt
    # The mock should include at least one "good" (record.completion)
    # and some "bad" (bug-marker) fills.
    assert any(c == records[0].completion for c in cset.candidates)


def test_end_to_end_pairs_smoke(tmp_path):
    """Full A+B+C on the synthetic set with the mock generator.

    Some candidates will pass, some will fail; the pair builder must
    find at least one record with a signal.
    """
    cfg = PipelineConfig()
    pipe = Pipeline(cfg, work_dir=tmp_path)
    out = pipe.run(max_pairs=5)
    assert out.exists()
    lines = out.read_text().strip().splitlines()
    assert len(lines) >= 1
    for line in lines:
        d = json.loads(line)
        # Every pair must have preferred != rejected
        assert d["preferred"] != d["rejected"]
        # And preferred reward >= rejected reward (strict >, actually)
        assert d["preferred_reward"] > d["rejected_reward"]
        # Prompt is the full FIM prompt string
        assert d["prompt"].startswith("<|fim_prefix|>") and d["prompt"].endswith("<|fim_middle|>")
