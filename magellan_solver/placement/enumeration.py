from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple


def enumerate_contiguous_placements(stages: int, dc_stage_capacities: Sequence[int]) -> List[Tuple[int, ...]]:
    """Enumerate placements with contiguous DC segments and no DC revisits.

    A placement such as A,A,B,B,C is allowed. A,B,A is not allowed.
    Each DC appears in at most one contiguous segment, and each segment length must fit the
    provided capacity of the chosen DC.
    """

    dc_count = len(dc_stage_capacities)
    results: List[Tuple[int, ...]] = []

    def dfs(remaining_stages: int, used_dcs: Tuple[int, ...], acc: Tuple[int, ...]) -> None:
        if remaining_stages == 0:
            results.append(acc)
            return
        for dc in range(dc_count):
            if dc in used_dcs:
                continue
            cap = int(dc_stage_capacities[dc])
            if cap <= 0:
                continue
            max_len = min(cap, remaining_stages)
            for seg_len in range(1, max_len + 1):
                dfs(
                    remaining_stages - seg_len,
                    used_dcs + (dc,),
                    acc + tuple([dc] * seg_len),
                )

    dfs(int(stages), tuple(), tuple())
    return results
