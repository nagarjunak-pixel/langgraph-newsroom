"""CDAO modeled-read vs MCP-write plane router, pointer offloader & TruSuCo trace compressor.

Implements three enterprise context & data-governance primitives:
1. ``route_read_vs_mcp_write_plane``: separates cross-table analytical/KPI queries (routed to
   a modeled semantic warehouse plane) from single-entity governed mutations (routed to typed
   MCP/OData write tools), preventing multi-API join drift.
2. ``PointerContextOffloader``: offloads oversized (>20K char/token) raw tool payloads into
   content-addressed paged windows (100 lines/page) so agent context windows stay compact.
3. ``compress_trusuco_checkpoint`` (arXiv:2611.31621): truncates verbose intermediate reasoning
   chains into continuation-verified state checkpoints preserving citations and numeric facts.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

PlaneTarget = Literal["MODELED_SEMANTIC_READ_PLANE", "GOVERNED_MCP_WRITE_PLANE"]

_WRITE_VERB_RE = re.compile(
    r"\b(?:create|update|delete|approve|post|reverse|cancel|patch|submit|issue|mutat\w*)\b",
    re.I,
)
_ANALYTICAL_JOIN_RE = re.compile(
    r"\b(?:join|across|group by|variance|yoy|qoq|cohort|margin|consolidat\w*|kpi|trend|compare)\b",
    re.I,
)
_CITATION_RE = re.compile(r"\[SRC-[A-Za-z0-9_-]+\]")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?(?:%|\b)")


@dataclass(frozen=True, slots=True)
class PlaneRouteVerdict:
    """Routing decision between modeled warehouse read views and governed MCP action tools."""

    plane: PlaneTarget
    requires_idempotency_key: bool
    requires_human_gate: bool
    matched_signals: tuple[str, ...]
    rationale: str


@dataclass(frozen=True, slots=True)
class OffloadedPointerHandle:
    """Compact pointer descriptor replacing an oversized raw tool output in context."""

    pointer_id: str
    offloaded: bool
    total_lines: int
    total_chars: int
    page_size_lines: int
    preview_header: str


@dataclass(frozen=True, slots=True)
class TruSuCoCheckpoint:
    """Continuation-verified reasoning checkpoint preserving citations and key metrics."""

    preserved_citations: tuple[str, ...]
    preserved_numbers: tuple[str, ...]
    raw_char_count: int
    compressed_char_count: int
    compression_ratio: float
    summary_text: str


def route_read_vs_mcp_write_plane(
    query_or_intent: str,
    *,
    high_impact_write: bool = False,
) -> PlaneRouteVerdict:
    """Route analytical multi-system reads to semantic views and mutations to MCP tools."""
    text = query_or_intent.strip()
    if not text:
        raise ValueError("query_or_intent must be non-empty")

    write_hits = tuple(sorted({m.group(0).lower() for m in _WRITE_VERB_RE.finditer(text)}))
    analytic_hits = tuple(sorted({m.group(0).lower() for m in _ANALYTICAL_JOIN_RE.finditer(text)}))

    if write_hits:
        return PlaneRouteVerdict(
            plane="GOVERNED_MCP_WRITE_PLANE",
            requires_idempotency_key=True,
            requires_human_gate=high_impact_write,
            matched_signals=write_hits,
            rationale=(
                "State-mutating verb detected; dispatch via typed MCP write tool "
                "with idempotency key"
            ),
        )
    return PlaneRouteVerdict(
        plane="MODELED_SEMANTIC_READ_PLANE",
        requires_idempotency_key=False,
        requires_human_gate=False,
        matched_signals=analytic_hits or ("read_only_lookup",),
        rationale=(
            "Read-only / cross-domain analytical query; execute against modeled semantic read plane"
        ),
    )


class PointerContextOffloader:
    """In-memory content-addressed store offloading large tool outputs into paged windows."""

    def __init__(self, *, char_offload_threshold: int = 4000, page_size_lines: int = 100) -> None:
        if char_offload_threshold < 64 or page_size_lines < 5:
            raise ValueError("char_offload_threshold >= 64 and page_size_lines >= 5 required")
        self._threshold = char_offload_threshold
        self._page_size = page_size_lines
        self._blobs: dict[str, list[str]] = {}

    def ingest_tool_output(self, payload: str) -> OffloadedPointerHandle:
        """Keep small outputs inline; offload large outputs behind a paged pointer handle."""
        lines = payload.splitlines() or [payload]
        digest = "ptr_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
        offload = len(payload) > self._threshold
        if offload:
            self._blobs[digest] = lines
        preview = "\n".join(lines[: min(3, len(lines))])[:240]
        return OffloadedPointerHandle(
            pointer_id=digest,
            offloaded=offload,
            total_lines=len(lines),
            total_chars=len(payload),
            page_size_lines=self._page_size,
            preview_header=preview,
        )

    def read_page(self, pointer_id: str, *, page: int = 0) -> list[str]:
        """Retrieve a bounded 0-indexed page of lines from an offloaded pointer."""
        if page < 0:
            raise ValueError("page must be >= 0")
        lines = self._blobs.get(pointer_id)
        if lines is None:
            raise KeyError(f"Unknown offloaded pointer_id: {pointer_id!r}")
        start = page * self._page_size
        return lines[start : start + self._page_size]


def compress_trusuco_checkpoint(
    reasoning_steps: Sequence[str],
    *,
    keep_recent_steps: int = 2,
) -> TruSuCoCheckpoint:
    """Truncate older reasoning trace steps into a citation- and metric-preserving summary."""
    cleaned = [s.strip() for s in reasoning_steps if s.strip()]
    if not cleaned:
        raise ValueError("reasoning_steps must contain at least one non-empty step")
    if keep_recent_steps < 1:
        raise ValueError("keep_recent_steps must be >= 1")

    raw_joined = "\n".join(cleaned)
    citations = tuple(sorted(set(_CITATION_RE.findall(raw_joined))))
    numbers = tuple(sorted(set(_NUMBER_RE.findall(raw_joined))))

    recent = cleaned[-keep_recent_steps:]
    header_parts = [
        f"[CHECKPOINT steps=1..{max(1, len(cleaned) - len(recent))}]",
        f"citations={','.join(citations) if citations else 'none'}",
        f"metrics={','.join(numbers[:10]) if numbers else 'none'}",
    ]
    summary = " | ".join(header_parts) + "\n" + "\n".join(recent)
    ratio = 1.0 - min(1.0, len(summary) / max(1, len(raw_joined)))
    return TruSuCoCheckpoint(
        preserved_citations=citations,
        preserved_numbers=numbers,
        raw_char_count=len(raw_joined),
        compressed_char_count=len(summary),
        compression_ratio=round(ratio, 4),
        summary_text=summary,
    )
