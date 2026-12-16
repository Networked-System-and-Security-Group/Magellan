"""Validation and loading for custom-schedule communication-delay experiments."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Mapping, Optional, Sequence, Tuple


def custom_dependencies_enabled(
    *,
    delay_pairs: Sequence[Tuple[float, float]],
    profile_ready: bool,
) -> bool:
    """Keep visualization-only dependencies off during profiling warmup."""

    has_visualization_delay = any(
        float(latency) != 0 or float(bandwidth) != 0
        for latency, bandwidth in delay_pairs
    )
    return not has_visualization_delay or profile_ready


def _resolve_pp_stages_per_dc(
    pp_stages_per_dc: Sequence[int],
    pp_size: int,
    num_dc: int,
) -> list[int]:
    if len(pp_stages_per_dc) == 0:
        resolved = [pp_size // num_dc] * num_dc
        for idx in range(pp_size % num_dc):
            resolved[idx] += 1
        return resolved
    if len(pp_stages_per_dc) == 1:
        return [int(pp_stages_per_dc[0])] * num_dc
    return [int(x) for x in pp_stages_per_dc]


def validate_custom_delay_configuration(
    *,
    pp_size: int,
    num_dc: int,
    pp_stages_per_dc: Sequence[int],
    delay_pairs: Sequence[Tuple[float, float]],
) -> None:
    """Validate delay modes supported by external custom schedules."""

    if pp_size < 2:
        raise ValueError(f"custom schedule requires PP >= 2, got {pp_size}")
    if num_dc < 1:
        raise ValueError(f"custom schedule requires num_dc >= 1, got {num_dc}")

    pairs = tuple((float(latency), float(bandwidth)) for latency, bandwidth in delay_pairs)
    if any(latency < 0 or bandwidth < 0 for latency, bandwidth in pairs):
        raise ValueError("custom schedule delay factors must be non-negative")

    has_delay = any(latency != 0 or bandwidth != 0 for latency, bandwidth in pairs)
    if not has_delay:
        if len(pp_stages_per_dc) > 0:
            resolved = _resolve_pp_stages_per_dc(pp_stages_per_dc, pp_size, num_dc)
            if len(resolved) != num_dc or any(s <= 0 for s in resolved) or sum(resolved) != pp_size:
                raise ValueError(
                    f"pp_stages_per_dc {resolved} must have {num_dc} positive entries summing to {pp_size}"
                )
        return

    if any(latency != 0 for latency, _ in pairs):
        raise ValueError("custom visualization supports transfer-delay injection only")
    if num_dc < 2:
        raise ValueError(
            f"custom visualization delay requires multi-DC (num_dc >= 2, e.g. num_dc=4), got num_dc={num_dc}"
        )
    resolved = _resolve_pp_stages_per_dc(pp_stages_per_dc, pp_size, num_dc)
    if len(resolved) != num_dc or any(s <= 0 for s in resolved) or sum(resolved) != pp_size:
        raise ValueError(
            f"custom visualization delay requires {num_dc} positive pp_stages_per_dc entries "
            f"summing to {pp_size}, got {resolved}"
        )


@dataclass(frozen=True)
class ChannelDelaySpec:
    """Per-channel WAN delay specification for one directed pipeline edge."""

    channel: str
    src_stage: int
    dst_stage: int
    src_dc: int
    dst_dc: int
    is_inter_dc: bool
    latency_ms: float
    bandwidth_gbps: Optional[float]
    tx_ms: float
    directed_links: Tuple[str, ...]


@dataclass(frozen=True)
class CustomLinkDelaySpec:
    """Heterogeneous per-channel delay and early-notify config loaded from JSON."""

    version: int
    pp_size: int
    stage2dc: Optional[Tuple[int, ...]]
    comm_bytes: Optional[float]
    delay_backend: str
    channels: Mapping[str, ChannelDelaySpec]
    control_rtt_ms: Mapping[str, float]
    early_notify_ratios: Mapping[str, float]
    config_path: str

    def channel_delay_ms(self, channel: str) -> Tuple[float, float]:
        """Return ``(latency_ms, tx_ms)`` for ``channel`` (or ``(0.0, 0.0)`` if absent)."""

        spec = self.channels.get(channel)
        if spec is None:
            return 0.0, 0.0
        return float(spec.latency_ms), float(spec.tx_ms)

    def early_notify_ratio_for(
        self,
        op_name: str,
        *,
        default_ratio: Optional[float] = None,
    ) -> Optional[float]:
        """Return the split ratio for ``op_name`` if configured."""

        if op_name in self.early_notify_ratios:
            return float(self.early_notify_ratios[op_name])
        return default_ratio


def load_custom_link_delay_config(
    path: str,
    *,
    pp_size: int,
) -> CustomLinkDelaySpec:
    """Load and validate ``link_delay_config.json`` exported by ``bridge.export_schedule``."""

    normalized_path = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(normalized_path):
        raise ValueError(f"link delay config file does not exist: {normalized_path}")
    try:
        with open(normalized_path, "r", encoding="utf-8") as stream:
            raw = json.load(stream)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in link delay config {normalized_path}: {exc}"
        ) from exc

    if not isinstance(raw, dict):
        raise ValueError(f"link delay config must be a JSON object: {normalized_path}")
    version = raw.get("version")
    if version != 1:
        raise ValueError(f"unsupported link_delay_config.json version: {version!r}")
    cfg_pp = raw.get("pp_size")
    if cfg_pp != pp_size:
        raise ValueError(
            f"link_delay_config.json pp_size={cfg_pp} does not match runtime PP={pp_size}"
        )

    raw_stage2dc = raw.get("stage2dc")
    stage2dc: Optional[Tuple[int, ...]] = None
    if raw_stage2dc is not None:
        if not isinstance(raw_stage2dc, list) or len(raw_stage2dc) != pp_size:
            raise ValueError(
                f"link_delay_config.json stage2dc must have length {pp_size}"
            )
        stage2dc = tuple(int(x) for x in raw_stage2dc)

    raw_comm_bytes = raw.get("comm_bytes")
    comm_bytes = None if raw_comm_bytes is None else float(raw_comm_bytes)
    if comm_bytes is not None and comm_bytes < 0:
        raise ValueError(f"link_delay_config.json comm_bytes must be >= 0, got {comm_bytes}")

    delay_backend = str(raw.get("delay_backend", "auto"))
    if delay_backend not in ("auto", "crosspipe", "host", "none"):
        raise ValueError(f"unsupported delay_backend in link_delay_config.json: {delay_backend!r}")

    raw_channels = raw.get("channels")
    if not isinstance(raw_channels, dict):
        raise ValueError("link_delay_config.json channels must be a JSON object")

    channels: dict[str, ChannelDelaySpec] = {}
    for ch_name, entry in raw_channels.items():
        if not isinstance(entry, dict):
            raise ValueError(f"channel {ch_name!r} entry must be a JSON object")
        latency_ms = float(entry.get("latency_ms", 0.0))
        tx_ms = float(entry.get("tx_ms", 0.0))
        if latency_ms < 0.0 or tx_ms < 0.0:
            raise ValueError(
                f"channel {ch_name!r} delays must be non-negative, got latency_ms={latency_ms}, tx_ms={tx_ms}"
            )
        bw_val = entry.get("bandwidth_gbps")
        bw_gbps = None if bw_val is None else float(bw_val)
        if bw_gbps is not None and bw_gbps <= 0.0:
            raise ValueError(
                f"channel {ch_name!r} bandwidth_gbps must be positive, got {bw_gbps}"
            )
        links_raw = entry.get("directed_links", [])
        if not isinstance(links_raw, list):
            raise ValueError(f"channel {ch_name!r} directed_links must be a list")
        channels[str(ch_name)] = ChannelDelaySpec(
            channel=str(ch_name),
            src_stage=int(entry["src_stage"]),
            dst_stage=int(entry["dst_stage"]),
            src_dc=int(entry["src_dc"]),
            dst_dc=int(entry["dst_dc"]),
            is_inter_dc=bool(entry.get("is_inter_dc", True)),
            latency_ms=latency_ms,
            bandwidth_gbps=bw_gbps,
            tx_ms=tx_ms,
            directed_links=tuple(str(x) for x in links_raw),
        )

    raw_rtt = raw.get("control_rtt_ms") or {}
    if not isinstance(raw_rtt, dict):
        raise ValueError("link_delay_config.json control_rtt_ms must be a JSON object")
    control_rtt_ms: dict[str, float] = {}
    for key, val in raw_rtt.items():
        rtt = float(val)
        if rtt < 0.0:
            raise ValueError(f"control_rtt_ms[{key!r}] must be non-negative, got {rtt}")
        control_rtt_ms[str(key)] = rtt

    raw_ratios = raw.get("early_notify_ratios") or {}
    if not isinstance(raw_ratios, dict):
        raise ValueError("link_delay_config.json early_notify_ratios must be a JSON object")
    early_notify_ratios: dict[str, float] = {}
    for op_name, val in raw_ratios.items():
        ratio = float(val)
        if not (0.0 < ratio < 1.0):
            raise ValueError(
                f"early_notify_ratios[{op_name!r}] must be in (0.0, 1.0), got {ratio}"
            )
        early_notify_ratios[str(op_name)] = ratio

    return CustomLinkDelaySpec(
        version=version,
        pp_size=pp_size,
        stage2dc=stage2dc,
        comm_bytes=comm_bytes,
        delay_backend=delay_backend,
        channels=channels,
        control_rtt_ms=control_rtt_ms,
        early_notify_ratios=early_notify_ratios,
        config_path=normalized_path,
    )
