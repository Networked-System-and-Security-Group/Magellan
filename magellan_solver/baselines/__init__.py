"""Cross-DC pipeline scheduling baselines (CrossPipe and 1F1B)."""

from magellan_solver.baselines.cross_pipe import run_cross_pipe
from magellan_solver.baselines.one_f_one_b import run_one_f_one_b

__all__ = [
    "run_cross_pipe",
    "run_one_f_one_b",
]
