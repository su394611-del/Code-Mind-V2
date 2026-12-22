"""Turn reward-scored candidates into DPO preference pairs.

Strategy
--------
For each FIM record, sort candidates by reward and build one DPO pair
per "strong" comparison:

    preferred = argmax(candidates, key=reward)
    rejected  = argmin(candidates, key=reward)

Ties (all candidates reward 0.5 or all identical) are skipped — a
tie is not a preference signal. A record with no passing candidate is
also skipped.

The optional `allow_ref_winner` flag lets you let the reference
completion (record.completion, if present) win the pair even when the
SFT model produced a better candidate; this prevents the DPO step from
drifting the policy off the SFT-golden behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

from .data import FimRecord
from .reward import Reward


@dataclass(frozen=True)
class PreferencePair:
    record: FimRecord
    preferred: str
    rejected: str
    preferred_reward: float
    rejected_reward: float

    def to_dict(self) -> dict:
        return {
            "id": self.record.id,
            "language": self.record.language,
            "prompt": self.record.prompt,
            "preferred": self.preferred,
            "rejected": self.rejected,
            "preferred_reward": self.preferred_reward,
            "rejected_reward": self.rejected_reward,
        }


def build_pairs(
    record: FimRecord,
    rewards: Sequence[Reward],
    allow_ref_winner: bool = False,
) -> Optional[PreferencePair]:
    """One DPO pair per record.

    Returns None when there's no real signal:
      * all rewards identical, or
      * no passing candidate at all, or
      * fewer than 2 distinct candidate texts.
    """
    distinct = {r.candidate_text for r in rewards}
    if len(distinct) < 2:
        return None
    passing = [r for r in rewards if r.passing]
    if not passing:
        return None

    best = max(rewards, key=lambda r: r.reward)
    worst = min(rewards, key=lambda r: r.reward)

    if allow_ref_winner and record.completion:
        # If the SFT reference is in the candidate pool, prefer it over a
        # "better" sampled one — keeps the DPO step anchored to SFT gold.
        best = best if best.reward >= record.completion else _ref_reward(
            record.completion, rewards,
        )
        if best is record.completion:
            best = [r for r in rewards if r.candidate_text == record.completion][0]
    if best.candidate_text == worst.candidate_text or best.reward <= worst.reward:
        return None
    return PreferencePair(
        record=record,
        preferred=best.candidate_text,
        rejected=worst.candidate_text,
        preferred_reward=best.reward,
        rejected_reward=worst.reward,
    )


def _ref_reward(ref: str, rewards: Sequence[Reward],) -> Optional[Reward]:
    for r in rewards:
        if r.candidate_text == ref:
            return r
    return None


def build_dataset(
    scored: Sequence[tuple[FimRecord, Sequence[Reward]]],
    allow_ref_winner: bool = False,
    max_pairs: Optional[int] = None,
) -> List[PreferencePair]:
    """Bulk pair builder. Stops early once `max_pairs` is reached."""
    out: List[PreferencePair] = []
    for rec, rewards in scored:
        p = build_pairs(rec, rewards, allow_ref_winner=allow_ref_winner)
        if p is not None:
            out.append(p)
            if max_pairs and len(out) >= max_pairs:
                break
    return out


__all__ = ["PreferencePair", "build_pairs", "build_dataset"]
