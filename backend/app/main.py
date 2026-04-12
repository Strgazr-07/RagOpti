"""
RAG Pipeline Optimizer — FastAPI Backend  v2
"""

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from app.services.logging_config import configure_logging, get_logger
from app.services.document_processor import DocumentProcessor
from app.services.rag_pipelines import RAGPipelineManager
from app.services.evaluator import PipelineEvaluator
from app.services.ollama_client import OllamaClient
from app.services.storage import StorageService

configure_logging()
logger = get_logger(__name__)


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("RAG Pipeline Optimizer starting up …")
    yield
    await OllamaClient.aclose()
    logger.info("RAG Pipeline Optimizer shutting down.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="RAG Pipeline Optimizer",
    description=(
        "Compare four retrieval strategies — Baseline, Hybrid BM25+Dense, "
        "HyDE, and Multi-query+Reranking — to find the best RAG configuration "
        "for your data."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

document_processor = DocumentProcessor()
pipeline_manager = RAGPipelineManager()
evaluator = PipelineEvaluator()
storage = StorageService()


# ── Request / Response models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    session_id: str


class BatchQueryRequest(BaseModel):
    queries: List[str]
    session_id: str


class PreferenceRequest(BaseModel):
    session_id: str
    query: str
    preferred_pipeline: str


class CreateCustomPipelineRequest(BaseModel):
    session_id: str
    name: str
    source_pipelines: List[str]
    fusion_strategy: str = "synthesize"


class CustomPipelineQueryRequest(BaseModel):
    session_id: str
    custom_pipeline_name: str
    query: str


class EvaluationResult(BaseModel):
    pipeline_name: str
    strategy: Dict[str, Any]
    response: str
    scores: Dict[str, float]
    latency_ms: float
    cost_estimate: float


class ComparisonResponse(BaseModel):
    query: str
    results: List[EvaluationResult]
    recommendation: Dict[str, Any]
    timestamp: str


# ── Helpers ───────────────────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {"message": "RAG Pipeline Optimizer API v2", "status": "healthy"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "2.0.0", "timestamp": _now()}


# ── Upload ────────────────────────────────────────────────────────────────────

@app.post("/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = None,
):
    """Upload documents and create a shared vector index for all pipelines."""
    try:
        if not session_id:
            session_id = str(uuid.uuid4())

        processed: List[Dict[str, Any]] = []
        for file in files:
            content = await file.read()
            doc = await document_processor.process_document(
                content=content, filename=file.filename, session_id=session_id
            )
            processed.append(doc)
            logger.info("Processed '%s' (%d chars)", file.filename, doc["char_count"])

        await pipeline_manager.index_documents(session_id, processed)

        return {
            "session_id": session_id,
            "documents_processed": len(processed),
            "documents": processed,
            "message": "Documents uploaded and indexed successfully",
        }
    except Exception as exc:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


# ── Query ─────────────────────────────────────────────────────────────────────

@app.post("/query", response_model=ComparisonResponse)
async def query_pipelines(request: QueryRequest):
    """Run the query through all 4 RAG pipelines and return scored results."""
    try:
        pipeline_results = await pipeline_manager.run_all_pipelines(
            session_id=request.session_id, query=request.query
        )
        evaluation_results = await evaluator.evaluate_all(
            query=request.query, pipeline_results=pipeline_results
        )
        recommendation = evaluator.generate_recommendation(evaluation_results)

        await storage.store_evaluation(
            session_id=request.session_id,
            query=request.query,
            results=evaluation_results,
            recommendation=recommendation,
        )

        return ComparisonResponse(
            query=request.query,
            results=evaluation_results,
            recommendation=recommendation,
            timestamp=_now(),
        )
    except Exception as exc:
        logger.error("Query error: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


# ── Streaming query (SSE) ─────────────────────────────────────────────────────

@app.post("/query/stream")
async def query_pipelines_stream(request: QueryRequest):
    """
    Server-Sent Events endpoint: emits one JSON event per pipeline as it
    completes so the UI can render results progressively.
    """
    import json as _json

    async def event_generator():
        shared_key = pipeline_manager._shared_store_keys.get(
            request.session_id, f"{request.session_id}_shared"
        )
        for name, pipeline in pipeline_manager.pipelines.items():
            try:
                result = await pipeline.query(
                    request.session_id, request.query, shared_key
                )
                evaluated = await evaluator.evaluate_all(
                    query=request.query, pipeline_results=[result]
                )
                payload = _json.dumps(
                    {"type": "pipeline_result", "data": evaluated[0]},
                    default=str,
                )
                yield f"data: {payload}\n\n"
            except Exception as exc:
                error_payload = _json.dumps(
                    {"type": "error", "pipeline": name, "detail": str(exc)}
                )
                yield f"data: {error_payload}\n\n"

        yield "data: {\"type\": \"done\"}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ── Batch query ───────────────────────────────────────────────────────────────

@app.post("/query/batch")
async def query_pipelines_batch(request: BatchQueryRequest):
    """Run multiple queries sequentially and return aggregated pipeline scores."""
    try:
        all_results: List[Dict[str, Any]] = []
        agg: Dict[str, Dict[str, Any]] = {}

        for query in request.queries:
            logger.info("Batch: processing '%s...'", query[:50])
            pipeline_results = await pipeline_manager.run_all_pipelines(
                session_id=request.session_id, query=query
            )
            eval_results = await evaluator.evaluate_all(
                query=query, pipeline_results=pipeline_results
            )
            recommendation = evaluator.generate_recommendation(eval_results)
            await storage.store_evaluation(
                session_id=request.session_id, query=query,
                results=eval_results, recommendation=recommendation,
            )

            all_results.append({
                "query": query, "results": eval_results,
                "recommendation": recommendation, "timestamp": _now(),
            })

            for r in eval_results:
                pn = r["pipeline_name"]
                if pn not in agg:
                    agg[pn] = {k: 0.0 for k in r["scores"]}
                    agg[pn].update({"latency": 0.0, "count": 0})
                for k, v in r["scores"].items():
                    agg[pn][k] += v
                agg[pn]["latency"] += r["latency_ms"]
                agg[pn]["count"] += 1

        averages = {
            pn: {
                k: v / d["count"] for k, v in d.items()
                if k not in ("count", "latency")
            } | {"avg_latency_ms": d["latency"] / d["count"]}
            for pn, d in agg.items()
        }

        best = max(averages.items(), key=lambda x: x[1].get("overall", 0), default=None)

        return {
            "session_id": request.session_id,
            "total_queries": len(request.queries),
            "query_results": all_results,
            "pipeline_averages": averages,
            "best_pipeline": {"name": best[0], "scores": best[1]} if best else None,
            "timestamp": _now(),
        }
    except Exception as exc:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


# ── Session data ──────────────────────────────────────────────────────────────

@app.get("/sessions/{session_id}/history")
async def get_history(session_id: str):
    try:
        return {"session_id": session_id, "history": await storage.get_session_history(session_id)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/sessions/{session_id}/analytics")
async def get_analytics(session_id: str):
    try:
        return {"session_id": session_id, "analytics": await storage.get_session_analytics(session_id)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/sessions/{session_id}/preferences")
async def get_preferences(session_id: str):
    try:
        return {
            "session_id": session_id,
            "preferences": pipeline_manager.get_preferences(session_id),
            "analysis": pipeline_manager.analyze_preferences(session_id),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/sessions/{session_id}/custom-pipelines")
async def get_custom_pipelines(session_id: str):
    try:
        return {
            "session_id": session_id,
            "custom_pipelines": pipeline_manager.get_custom_pipelines(session_id),
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    try:
        await storage.delete_session(session_id)
        await pipeline_manager.cleanup_session(session_id)
        return {"message": f"Session {session_id} deleted"}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Pipeline info ─────────────────────────────────────────────────────────────

@app.get("/pipelines")
async def get_pipeline_configs():
    return {"pipelines": pipeline_manager.get_pipeline_configs()}


# ── Preferences ───────────────────────────────────────────────────────────────

@app.post("/preference")
async def record_preference(request: PreferenceRequest):
    try:
        pipeline_manager.record_preference(
            session_id=request.session_id,
            query=request.query,
            preferred_pipeline=request.preferred_pipeline,
        )
        return {"message": "Preference recorded", "preferred_pipeline": request.preferred_pipeline}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Custom pipelines ──────────────────────────────────────────────────────────

@app.post("/custom-pipeline/create")
async def create_custom_pipeline(request: CreateCustomPipelineRequest):
    try:
        cfg = pipeline_manager.create_custom_pipeline(
            session_id=request.session_id,
            name=request.name,
            source_pipelines=request.source_pipelines,
            fusion_strategy=request.fusion_strategy,
        )
        return {
            "message": "Custom pipeline created",
            "custom_pipeline": {
                "name": cfg.name,
                "source_pipelines": cfg.source_pipelines,
                "fusion_strategy": cfg.fusion_strategy,
                "description": cfg.description,
            },
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/custom-pipeline/query")
async def query_custom_pipeline(request: CustomPipelineQueryRequest):
    try:
        custom_pipelines = pipeline_manager.get_custom_pipelines(request.session_id)
        cfg = next(
            (cp for cp in custom_pipelines if cp["name"] == request.custom_pipeline_name),
            None,
        )
        if not cfg:
            raise ValueError(f"Custom pipeline '{request.custom_pipeline_name}' not found")

        pipeline_results = await pipeline_manager.run_specific_pipelines(
            session_id=request.session_id,
            query=request.query,
            pipeline_names=cfg["source_pipelines"],
        )
        custom_result = await pipeline_manager.run_custom_pipeline(
            session_id=request.session_id,
            custom_pipeline_name=request.custom_pipeline_name,
            query=request.query,
            existing_results=pipeline_results,
        )
        return {
            "query": request.query,
            "custom_pipeline": request.custom_pipeline_name,
            "response": custom_result.response,
            "latency_ms": custom_result.latency_ms,
            "source_pipelines_run": cfg["source_pipelines"],
            "retrieved_chunks_count": len(custom_result.retrieved_chunks),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
