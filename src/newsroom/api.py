from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from newsroom.models import ApprovalDecision, SourceDocument
from newsroom.pipeline import NewsroomPipeline
from newsroom.plane_and_context_governor import (
    PointerContextOffloader,
    compress_trusuco_checkpoint,
    route_read_vs_mcp_write_plane,
)


class StartRunPayload(BaseModel):
    thread_id: str
    topic: str
    sources: list[SourceDocument]


class DecisionPayload(BaseModel):
    decision: ApprovalDecision
    reviewer: str
    notes: str = ""


class PlaneRoutePayload(BaseModel):
    query_or_intent: str
    high_impact_write: bool = False


class ContextCompressPayload(BaseModel):
    tool_output: str
    reasoning_steps: list[str]
    keep_recent_steps: int = 2


def create_app(pipeline: NewsroomPipeline | None = None) -> FastAPI:
    engine = pipeline or NewsroomPipeline()
    app = FastAPI(
        title="LangGraph Newsroom API",
        version="1.0.0",
        description=(
            "3-stage news production pipeline with human approval gates, "
            "checkpointing, and error recovery."
        ),
    )

    @app.post("/runs")
    def create_run(payload: StartRunPayload) -> dict[str, object]:
        try:
            state = engine.start_run(payload.thread_id, payload.topic, payload.sources)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return dict(state)

    @app.get("/runs/{thread_id}")
    def inspect_run(thread_id: str) -> dict[str, object]:
        state = engine.get_checkpoint_state(thread_id)
        if not state:
            raise HTTPException(status_code=404, detail=f"Unknown thread_id '{thread_id}'")
        return dict(state)

    @app.post("/runs/{thread_id}/decision")
    def submit_decision(thread_id: str, payload: DecisionPayload) -> dict[str, object]:
        existing = engine.get_checkpoint_state(thread_id)
        if not existing:
            raise HTTPException(status_code=404, detail=f"Unknown thread_id '{thread_id}'")
        updated = engine.submit_human_decision(
            thread_id=thread_id,
            decision=payload.decision,
            reviewer=payload.reviewer,
            notes=payload.notes,
        )
        return dict(updated)

    @app.post("/governance/plane-route")
    def plane_route_endpoint(payload: PlaneRoutePayload) -> dict[str, object]:
        try:
            verdict = route_read_vs_mcp_write_plane(
                payload.query_or_intent,
                high_impact_write=payload.high_impact_write,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "plane": verdict.plane,
            "requires_idempotency_key": verdict.requires_idempotency_key,
            "requires_human_gate": verdict.requires_human_gate,
            "matched_signals": list(verdict.matched_signals),
            "rationale": verdict.rationale,
        }

    @app.post("/governance/context-checkpoint")
    def context_checkpoint_endpoint(payload: ContextCompressPayload) -> dict[str, object]:
        try:
            offloader = PointerContextOffloader(char_offload_threshold=256, page_size_lines=10)
            handle = offloader.ingest_tool_output(payload.tool_output)
            ckpt = compress_trusuco_checkpoint(
                payload.reasoning_steps,
                keep_recent_steps=payload.keep_recent_steps,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "pointer_id": handle.pointer_id,
            "offloaded": handle.offloaded,
            "total_lines": handle.total_lines,
            "preserved_citations": list(ckpt.preserved_citations),
            "compression_ratio": ckpt.compression_ratio,
            "summary_text": ckpt.summary_text,
        }

    return app


app = create_app()
