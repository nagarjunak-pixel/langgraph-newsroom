from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from newsroom.api import create_app
from newsroom.plane_and_context_governor import (
    PointerContextOffloader,
    compress_trusuco_checkpoint,
    route_read_vs_mcp_write_plane,
)


def test_plane_router_separates_semantic_reads_and_governed_writes() -> None:
    read_v = route_read_vs_mcp_write_plane(
        "Compare YoY gross margin variance across EMEA and APAC cohorts"
    )
    assert read_v.plane == "MODELED_SEMANTIC_READ_PLANE"
    assert read_v.requires_idempotency_key is False
    assert "margin" in read_v.matched_signals

    plain_read = route_read_vs_mcp_write_plane("Show latest published newsroom brief")
    assert plain_read.plane == "MODELED_SEMANTIC_READ_PLANE"
    assert plain_read.matched_signals == ("read_only_lookup",)

    write_v = route_read_vs_mcp_write_plane(
        "Approve and post purchase order adjustment PO-4490",
        high_impact_write=True,
    )
    assert write_v.plane == "GOVERNED_MCP_WRITE_PLANE"
    assert write_v.requires_idempotency_key is True
    assert write_v.requires_human_gate is True

    with pytest.raises(ValueError, match="non-empty"):
        route_read_vs_mcp_write_plane("   ")


def test_pointer_offloader_and_trusuco_compressor() -> None:
    with pytest.raises(ValueError):
        PointerContextOffloader(char_offload_threshold=10, page_size_lines=10)

    offloader = PointerContextOffloader(char_offload_threshold=100, page_size_lines=5)
    small = offloader.ingest_tool_output("short output")
    assert small.offloaded is False
    with pytest.raises(KeyError):
        offloader.read_page(small.pointer_id)

    big_text = "\n".join(f"Row {i:03d}: verified metric {i * 10}" for i in range(12))
    big = offloader.ingest_tool_output(big_text)
    assert big.offloaded is True
    assert big.total_lines == 12
    assert len(offloader.read_page(big.pointer_id, page=0)) == 5
    assert len(offloader.read_page(big.pointer_id, page=2)) == 2
    with pytest.raises(ValueError):
        offloader.read_page(big.pointer_id, page=-1)

    steps = [
        "Step 1: Verified Q3 revenue growth of 14.2% in [SRC-101] across regional filings.",
        "Step 2: Cross-checked operating margin 21.5% in [SRC-102] and eliminated duplicate feed.",
        "Step 3: Audited capex guidance of 420 million against historical baseline.",
        "Step 4: Ready to synthesize final grounded paragraph.",
    ]
    ckpt = compress_trusuco_checkpoint(steps, keep_recent_steps=1)
    assert "[SRC-101]" in ckpt.preserved_citations
    assert "[SRC-102]" in ckpt.preserved_citations
    assert "14.2%" in ckpt.preserved_numbers
    assert ckpt.compression_ratio > 0.0

    no_cite = compress_trusuco_checkpoint(
        ["Plain qualitative note without digits"], keep_recent_steps=1
    )
    assert no_cite.preserved_citations == ()
    assert no_cite.preserved_numbers == ()

    with pytest.raises(ValueError):
        compress_trusuco_checkpoint(["   "])
    with pytest.raises(ValueError):
        compress_trusuco_checkpoint(["step 1"], keep_recent_steps=0)


def test_governance_api_endpoints() -> None:
    client = TestClient(create_app())
    r1 = client.post(
        "/governance/plane-route",
        json={"query_or_intent": "Update vendor payment status", "high_impact_write": True},
    )
    assert r1.status_code == 200
    assert r1.json()["plane"] == "GOVERNED_MCP_WRITE_PLANE"

    assert client.post("/governance/plane-route", json={"query_or_intent": "  "}).status_code == 422

    r2 = client.post(
        "/governance/context-checkpoint",
        json={
            "tool_output": "Line\n" * 120,
            "reasoning_steps": [
                "Checked [SRC-01] with 99.4% confidence.",
                "Drafting verified summary.",
            ],
            "keep_recent_steps": 1,
        },
    )
    assert r2.status_code == 200
    assert r2.json()["offloaded"] is True
    assert r2.json()["preserved_citations"] == ["[SRC-01]"]

    assert (
        client.post(
            "/governance/context-checkpoint",
            json={"tool_output": "ok", "reasoning_steps": []},
        ).status_code
        == 422
    )
