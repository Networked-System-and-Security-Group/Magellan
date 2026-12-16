"""MAGELLAN cross-DC LLM training placement and execution-schedule solver."""

from magellan_solver.schedulers.cfs import run_contention_free_schedule
from magellan_solver.schedulers.cfra import run_contention_free_with_rate_allocation
from magellan_solver.schedulers.joint import run_placement_schedule_search

__all__ = [
    "run_contention_free_schedule",
    "run_contention_free_with_rate_allocation",
    "run_placement_schedule_search",
]
