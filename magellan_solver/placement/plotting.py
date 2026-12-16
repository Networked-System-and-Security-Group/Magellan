from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .models import PlacementEvaluation


def _annotate_points_with_avoidance(ax, xs, ys, labels, *, fontsize: int = 7) -> None:
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    placed_boxes = []
    candidate_offsets = [
        (4, 4),
        (4, 12),
        (12, 4),
        (-28, 4),
        (4, -12),
        (12, 12),
        (-36, 12),
        (12, -12),
        (-36, -12),
        (20, 0),
        (-44, 0),
        (0, 20),
        (0, -20),
    ]

    for x, y, label in zip(xs, ys, labels):
        placed = None
        placed_box = None
        for dx, dy in candidate_offsets:
            text = ax.annotate(
                str(label),
                (x, y),
                fontsize=fontsize,
                xytext=(dx, dy),
                textcoords="offset points",
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.75},
                arrowprops={"arrowstyle": "-", "lw": 0.35, "alpha": 0.35},
            )
            fig.canvas.draw()
            bbox = text.get_window_extent(renderer=renderer).expanded(1.05, 1.15)
            overlaps = any(bbox.overlaps(other) for other in placed_boxes)
            if not overlaps:
                placed = text
                placed_box = bbox
                break
            text.remove()

        if placed is None:
            placed = ax.annotate(
                str(label),
                (x, y),
                fontsize=fontsize,
                xytext=(4, 4),
                textcoords="offset points",
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.75},
                arrowprops={"arrowstyle": "-", "lw": 0.35, "alpha": 0.35},
            )
            fig.canvas.draw()
            placed_box = placed.get_window_extent(renderer=renderer).expanded(1.05, 1.15)

        if placed_box is not None:
            placed_boxes.append(placed_box)


def plot_search_results(*, evaluations: Sequence[PlacementEvaluation], out_png: str, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), sharey=True)
    placement_numbers = {
        item.placement_id: index
        for index, item in enumerate(evaluations, start=1)
    }

    x_all = list(range(len(evaluations)))
    dc_pair_y = [float(item.dc_pair_estimate_s) for item in evaluations]
    link_level_y = [float(item.link_level_estimate_s) for item in evaluations]
    axes[0].scatter(x_all, dc_pair_y, s=24, alpha=0.8)
    axes[0].set_title("Stage-pair aggregate estimate")
    axes[0].set_xlabel("placement index")
    axes[0].set_ylabel("estimated makespan (s)")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    _annotate_points_with_avoidance(axes[0], x_all, dc_pair_y, [placement_numbers[item.placement_id] for item in evaluations])

    axes[1].scatter(x_all, link_level_y, s=24, alpha=0.8, color="tab:orange")
    axes[1].set_title("Link-level estimate")
    axes[1].set_xlabel("placement index")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    _annotate_points_with_avoidance(axes[1], x_all, link_level_y, [placement_numbers[item.placement_id] for item in evaluations])

    replay_panel_points = [
        item
        for item in evaluations
        if item.sat_makespan_s is not None or item.cp_sat_skipped_by_lp
    ]
    executed_points = [item for item in replay_panel_points if item.sat_makespan_s is not None]
    skipped_points = [
        item
        for item in replay_panel_points
        if item.cp_sat_skipped_by_lp and item.lp_bound_t_s is not None
    ]
    replay_index = {
        item.placement_id: index
        for index, item in enumerate(replay_panel_points)
    }

    if executed_points:
        x_replay = [replay_index[item.placement_id] for item in executed_points]
        y_replay = [float(item.sat_makespan_s) for item in executed_points]
        axes[2].scatter(x_replay, y_replay, s=36, alpha=0.9, color="tab:green", label="CP-SAT executed")
        replay_labels = []
        for item in executed_points:
            src = ", ".join(item.selected_by) if item.selected_by else "manual"
            extra = ""
            if item.lp_bound_t_s is not None and item.lp_feasible_at_bound is not None:
                extra = f"\nLP@{float(item.lp_bound_t_s):.3f}s={bool(item.lp_feasible_at_bound)}"
            replay_labels.append(f"#{placement_numbers[item.placement_id]}\n{item.placement_id}\n{src}{extra}")
        _annotate_points_with_avoidance(axes[2], x_replay, y_replay, replay_labels, fontsize=8)

    if skipped_points:
        x_skipped = [replay_index[item.placement_id] for item in skipped_points]
        y_skipped = [float(item.lp_bound_t_s) for item in skipped_points]
        axes[2].scatter(x_skipped, y_skipped, s=42, alpha=0.95, color="tab:red", marker="X", label="Skipped by LP")
        skipped_labels = []
        for item in skipped_points:
            src = ", ".join(item.selected_by) if item.selected_by else "manual"
            skipped_labels.append(
                f"#{placement_numbers[item.placement_id]}\n{item.placement_id}\n{src}\nLP-skip@{float(item.lp_bound_t_s):.3f}s"
            )
        _annotate_points_with_avoidance(axes[2], x_skipped, y_skipped, skipped_labels, fontsize=8)

    axes[2].set_title("CP-SAT on top-k placements")
    axes[2].set_xlabel("top-k placement index")
    axes[2].set_ylabel("CP-SAT makespan (s)")
    axes[2].grid(True, linestyle="--", alpha=0.35)
    if executed_points or skipped_points:
        axes[2].legend(loc="best", fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
