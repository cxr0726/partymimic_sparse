"""HuScale T2 pick-and-place with the PartyMimic G1 and Sparse5."""

from pathlib import Path

DEFAULT_ONNX = Path("results/humano_a3/sparse5.onnx")
EXTENDED_SLOTS = 120
APPROACH_MODES = ("direct", "measured")
