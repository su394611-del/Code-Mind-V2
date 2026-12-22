"""CodeMind automatic-RLHF pipeline.

Builds a DPO preference dataset from an FIM-SFT base model + an
execution reward (unit tests pass/fail), then trains a DPO policy on
top of the SFT checkpoint. Works on CPU/GPU and TPU.
"""

__version__ = "0.1.0"
