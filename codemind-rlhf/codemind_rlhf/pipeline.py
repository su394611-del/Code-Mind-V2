"""End-to-end orchestration: FIM records -> k candidates -> rewards -> DPO pairs.

The pipeline is split into three phases so each can be run (and tested)
in isolation:

    Phase A: build candidate sets       (needs the SFT model, or a mock)
    Phase B: score candidates           (execution reward + static check)
    Phase C: build DPO preference pairs (pure post-processing)

A full run writes intermediate JSONL files to `work_dir` so a crashed
run can be resumed without regenerating.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Sequence

import dataclasses

from .config import PipelineConfig
from .data import FimRecord, load_dataset
from .generate import CandidateGenerator, CandidateSet
from .pairs import PreferencePair, build_pairs
from .reward import ExecutionReward, Reward


class Pipeline:
    def __init__(self, cfg: PipelineConfig, work_dir: str | Path = "runs"):
        self.cfg = cfg
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._gen: Optional[CandidateGenerator] = None
        self._reward: Optional[ExecutionReward] = None

    # ------------------------------------------------------------------
    # Phase A: candidates
    # ------------------------------------------------------------------

    def _candidates(self) -> CandidateGenerator:
        if self._gen is None:
            # The candidate generator uses the SFT checkpoint if one is
            # configured (in gen or dpo), otherwise the mock fallback.
            ckpt = self.cfg.gen.model_name_or_path or self.cfg.dpo.sft_checkpoint
            gcfg = dataclasses.replace(self.cfg.gen, model_name_or_path=ckpt)
            self._gen = CandidateGenerator(
                gcfg, samples_per_prompt=self.cfg.data.samples_per_prompt,
                run_device=self.cfg.device.device,
            )
        return self._gen

    def phase_a(self, records: Sequence[FimRecord]) -> List[CandidateSet]:
        gen = self._candidates()
        out: List[CandidateSet] = []
        bs = max(1, self.cfg.gen.batch_size)
        t0 = time.time()
        for i in range(0, len(records), bs):
            out.extend(gen.generate_batch(records[i:i + bs]))
            print(f"[pipeline] A: {len(out)}/{len(records)} records "
                  f"({time.time() - t0:.0f}s)", flush=True)
        return out

    # ------------------------------------------------------------------
    # Phase B: rewards
    # ------------------------------------------------------------------

    def _executor(self) -> ExecutionReward:
        if self._reward is None:
            self._reward = ExecutionReward(
                self.cfg.reward, test_timeout_s=self.cfg.data.test_timeout_s
            )
        return self._reward

    def phase_b(self, csets: Sequence[CandidateSet]) -> List[tuple[CandidateSet, list[Reward]]]:
        ex = self._executor()
        # Tests run in subprocesses, so threads are enough to use all CPU cores.
        workers = int(os.environ.get("CODEMIND_REWARD_WORKERS", "1"))
        with ThreadPoolExecutor(max(1, workers)) as pool:
            scored = list(zip(csets, pool.map(ex.score, csets)))
        ex.cleanup()
        return scored

    # ------------------------------------------------------------------
    # Phase C: pairs
    # ------------------------------------------------------------------

    def phase_c(
        self,
        scored: Sequence[tuple[CandidateSet, list[Reward]]],
        allow_ref_winner: bool = False,
        max_pairs: Optional[int] = None,
    ) -> List[PreferencePair]:
        return [
            p for p in (
                build_pairs(cs.record, rewards, allow_ref_winner=allow_ref_winner)
                for cs, rewards in scored
            )
            if p is not None and (max_pairs is None or p is not None)
        ][: (max_pairs or 10**9)]

    # ------------------------------------------------------------------
    # Full run
    # ------------------------------------------------------------------

    def run(self, max_pairs: Optional[int] = None, out_name: str = "dpo_pairs.jsonl",
            shard: int = 0, num_shards: int = 1) -> Path:
        """Run all three phases and write the DPO pairs to `<work_dir>/<out_name>`.

        With num_shards > 1 this process only handles records[shard::num_shards]
        (one shard per TPU chip; see pairs_8chip.sh), and `max_pairs` caps the
        whole run, not each shard.
        """
        records = load_dataset(self.cfg.data)[: (max_pairs or self.cfg.data.max_train_records)]
        if num_shards > 1:
            records = records[shard::num_shards]
            max_pairs = None  # the cap was applied to the full record list above
        print(f"[pipeline] shard {shard}/{num_shards}: {len(records)} FIM records "
              f"from source={self.cfg.data.source!r}")
        t0 = time.time()
        csets = self.phase_a(records)
        print(f"[pipeline] A: {len(csets)} candidate sets in {time.time()-t0:.1f}s")
        t1 = time.time()
        scored = self.phase_b(csets)
        print(f"[pipeline] B: scored in {time.time()-t1:.1f}s")
        t2 = time.time()
        pairs = self.phase_c(scored, allow_ref_winner=False, max_pairs=max_pairs)
        print(f"[pipeline] C: {len(pairs)} DPO pairs in {time.time()-t2:.1f}s")

        out = self.work_dir / out_name
        with out.open("w", encoding="utf-8") as fh:
            for p in pairs:
                fh.write(json.dumps(p.to_dict()) + "\n")
        return out

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def stats(self, scored: Sequence[tuple[CandidateSet, list[Reward]]]) -> dict:
        total = sum(len(r) for _, r in scored)
        passing = sum(1 for _, rs in scored for r in rs if r.passing)
        static_fail = sum(1 for _, rs in scored for r in rs if not r.static_ok)
        no_oracle = sum(1 for _, rs in scored for r in rs if r.tests_ok is None and r.static_ok)
        return {
            "candidates": total,
            "passing": passing,
            "static_fail": static_fail,
            "no_oracle": no_oracle,
            "records": len(scored),
        }


__all__ = ["Pipeline"]
