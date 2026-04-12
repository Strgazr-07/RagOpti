"""
RAG Pipeline Optimizer - FastAPI Backend
Main application entry point with all API endpoints
"""

import asyncio
import os
import uuid
from datetime import datetime
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from app.services.document_processor import DocumentProcessor
from app.services.rag_pipelines import RAGPipelineManager
from app.services.evaluator import PipelineEvaluator
from app.services.ollama_client import OllamaClient
from app.services.storage import StorageService


def _read_positive_int(name: str, default: int) -> int:
    """Read a positive integer environment variable with a safe fallback."""
    try:
        return max(1, int(os.getenv(name, str(default))))
    except (TypeError, ValueError):
        return default

app = FastAPI(
    title="RAG Pipeline Optimizer",
    description="Optimize your RAG pipeline by comparing different strategies",
    version="1.0.0"
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
document_processor = DocumentProcessor()
pipeline_manager = RAGPipelineManager()
evaluator = PipelineEvaluator()
storage = StorageService()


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
    source_pipelines: List[str]  # e.g., ["pipeline_c_reranking", "pipeline_d_hybrid"]
    fusion_strategy: str = "synthesize"  # "synthesize", "best_of", or "vote"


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


@app.get("/")
async def root():
    return {"message": "RAG Pipeline Optimizer API", "status": "healthy"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.on_event("shutdown")
async def shutdown_event():
    """Close shared outbound HTTP clients cleanly."""
    await OllamaClient.aclose()


@app.post("/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    session_id: Optional[str] = None
):
    """Upload documents to create a knowledge base"""
    try:
        if not session_id:
            session_id = str(uuid.uuid4())
        
        processed_docs = []
        for file in files:
            content = await file.read()
            filename = file.filename
            
            # Process document
            doc_info = await document_processor.process_document(
                content=content,
                filename=filename,
                session_id=session_id
            )
            processed_docs.append(doc_info)
        
        # Index documents in all pipelines
        await pipeline_manager.index_documents(session_id, processed_docs)
        
        return {
            "session_id": session_id,
            "documents_processed": len(processed_docs),
            "documents": processed_docs,
            "message": "Documents uploaded and indexed successfully"
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=ComparisonResponse)
async def query_pipelines(request: QueryRequest):
    """Query all RAG pipelines and compare results"""
    try:
        # Run all 4 pipelines in parallel
        pipeline_results = await pipeline_manager.run_all_pipelines(
            session_id=request.session_id,
            query=request.query
        )
        
        # Evaluate results using GPT-4o judge
        evaluation_results = await evaluator.evaluate_all(
            query=request.query,
            pipeline_results=pipeline_results
        )
        
        # Generate recommendation
        recommendation = evaluator.generate_recommendation(evaluation_results)
        
        # Store results for dashboard
        await storage.store_evaluation(
            session_id=request.session_id,
            query=request.query,
            results=evaluation_results,
            recommendation=recommendation
        )
        
        return ComparisonResponse(
            query=request.query,
            results=evaluation_results,
            recommendation=recommendation,
            timestamp=datetime.utcnow().isoformat()
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/batch")
async def query_pipelines_batch(request: BatchQueryRequest):
    """Query all RAG pipelines with multiple queries and compare results"""
    try:
        batch_concurrency = _read_positive_int("BATCH_QUERY_CONCURRENCY", 2)
        semaphore = asyncio.Semaphore(batch_concurrency)

        async def process_single_query(index: int, query: str):
            """Process a single query through all pipelines"""
            async with semaphore:
                print(f"\n=== Processing query: '{query[:50]}...' ===")

                pipeline_results = await pipeline_manager.run_all_pipelines(
                    session_id=request.session_id,
                    query=query
                )

                evaluation_results = await evaluator.evaluate_all(
                    query=query,
                    pipeline_results=pipeline_results
                )

                recommendation = evaluator.generate_recommendation(evaluation_results)

                await storage.store_evaluation(
                    session_id=request.session_id,
                    query=query,
                    results=evaluation_results,
                    recommendation=recommendation
                )

                return index, {
                    "query": query,
                    "results": evaluation_results,
                    "recommendation": recommendation,
                    "timestamp": datetime.utcnow().isoformat()
                }

        all_query_results_with_index = await asyncio.gather(*[
            process_single_query(index, query)
            for index, query in enumerate(request.queries)
        ])
        all_query_results = [
            result
            for _, result in sorted(all_query_results_with_index, key=lambda item: item[0])
        ]
        
        # Aggregate scores per pipeline
        aggregated_pipeline_scores = {}
        for query_result in all_query_results:
            for result in query_result["results"]:
                pipeline_name = result['pipeline_name']
                scores = result['scores']
                latency = result['latency_ms']
                
                if pipeline_name not in aggregated_pipeline_scores:
                    aggregated_pipeline_scores[pipeline_name] = {
                        'total_relevance': 0,
                        'total_coherence': 0,
                        'total_accuracy': 0,
                        'total_completeness': 0,
                        'total_groundedness': 0,
                        'total_overall': 0,
                        'total_latency': 0,
                        'count': 0
                    }
                agg = aggregated_pipeline_scores[pipeline_name]
                agg['total_relevance'] += scores.get('relevance', 0)
                agg['total_coherence'] += scores.get('coherence', 0)
                agg['total_accuracy'] += scores.get('accuracy', 0)
                agg['total_completeness'] += scores.get('completeness', 0)
                agg['total_groundedness'] += scores.get('groundedness', 0)
                agg['total_overall'] += scores.get('overall', 0)
                agg['total_latency'] += latency
                agg['count'] += 1
        
        # Calculate average scores per pipeline
        pipeline_averages = {}
        for pipeline_name, agg in aggregated_pipeline_scores.items():
            count = agg['count']
            if count > 0:
                pipeline_averages[pipeline_name] = {
                    'avg_relevance': agg['total_relevance'] / count,
                    'avg_coherence': agg['total_coherence'] / count,
                    'avg_accuracy': agg['total_accuracy'] / count,
                    'avg_completeness': agg['total_completeness'] / count,
                    'avg_groundedness': agg['total_groundedness'] / count,
                    'avg_latency_ms': agg['total_latency'] / count,
                    'overall_score': agg['total_overall'] / count
                }
        
        # Find best pipeline overall
        best_pipeline = max(pipeline_averages.items(), 
                          key=lambda x: x[1]['overall_score']) if pipeline_averages else None
        
        return {
            "session_id": request.session_id,
            "total_queries": len(request.queries),
            "query_results": all_query_results,
            "pipeline_averages": pipeline_averages,
            "best_pipeline": {
                "name": best_pipeline[0],
                "scores": best_pipeline[1]
            } if best_pipeline else None,
            "timestamp": datetime.utcnow().isoformat()
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}/history")
async def get_session_history(session_id: str):
    """Get evaluation history for a session"""
    try:
        history = await storage.get_session_history(session_id)
        return {"session_id": session_id, "history": history}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}/analytics")
async def get_session_analytics(session_id: str):
    """Get aggregated analytics for a session"""
    try:
        analytics = await storage.get_session_analytics(session_id)
        return {"session_id": session_id, "analytics": analytics}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/pipelines")
async def get_pipeline_configs():
    """Get all pipeline configurations"""
    return {
        "pipelines": pipeline_manager.get_pipeline_configs()
    }


# ==================== CUSTOM PIPELINE ENDPOINTS ====================

@app.post("/preference")
async def record_preference(request: PreferenceRequest):
    """Record user's preferred pipeline for a query
    
    Call this when user selects which pipeline gave the best answer.
    """
    try:
        pipeline_manager.record_preference(
            session_id=request.session_id,
            query=request.query,
            preferred_pipeline=request.preferred_pipeline
        )
        return {
            "message": "Preference recorded",
            "session_id": request.session_id,
            "preferred_pipeline": request.preferred_pipeline
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}/preferences")
async def get_preferences(session_id: str):
    """Get all recorded preferences for a session"""
    try:
        preferences = pipeline_manager.get_preferences(session_id)
        analysis = pipeline_manager.analyze_preferences(session_id)
        return {
            "session_id": session_id,
            "preferences": preferences,
            "analysis": analysis
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/custom-pipeline/create")
async def create_custom_pipeline(request: CreateCustomPipelineRequest):
    """Create a custom fusion pipeline from selected source pipelines
    
    Example: Combine pipeline_c and pipeline_d into a new custom pipeline
    that synthesizes their outputs.
    """
    try:
        custom_config = pipeline_manager.create_custom_pipeline(
            session_id=request.session_id,
            name=request.name,
            source_pipelines=request.source_pipelines,
            fusion_strategy=request.fusion_strategy
        )
        return {
            "message": "Custom pipeline created",
            "custom_pipeline": {
                "name": custom_config.name,
                "source_pipelines": custom_config.source_pipelines,
                "fusion_strategy": custom_config.fusion_strategy,
                "description": custom_config.description
            }
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/sessions/{session_id}/custom-pipelines")
async def get_custom_pipelines(session_id: str):
    """Get all custom pipelines for a session"""
    try:
        custom_pipelines = pipeline_manager.get_custom_pipelines(session_id)
        return {
            "session_id": session_id,
            "custom_pipelines": custom_pipelines
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/custom-pipeline/query")
async def query_custom_pipeline(request: CustomPipelineQueryRequest):
    """Query using a custom fusion pipeline
    
    This runs ONLY the source pipelines needed for this custom pipeline,
    not all 4 pipelines - much more efficient!
    """
    try:
        # Get the custom pipeline config to find source pipelines
        custom_pipelines = pipeline_manager.get_custom_pipelines(request.session_id)
        custom_config = None
        for cp in custom_pipelines:
            if cp['name'] == request.custom_pipeline_name:
                custom_config = cp
                break
        
        if not custom_config:
            raise ValueError(f"Custom pipeline '{request.custom_pipeline_name}' not found")
        
        # Run ONLY the source pipelines (not all 4)
        source_pipeline_names = custom_config['source_pipelines']
        print(f"\nRunning only source pipelines: {source_pipeline_names}")
        
        pipeline_results = await pipeline_manager.run_specific_pipelines(
            session_id=request.session_id,
            query=request.query,
            pipeline_names=source_pipeline_names
        )
        
        # Then run the custom pipeline fusion
        custom_result = await pipeline_manager.run_custom_pipeline(
            session_id=request.session_id,
            custom_pipeline_name=request.custom_pipeline_name,
            query=request.query,
            existing_results=pipeline_results
        )
        
        return {
            "query": request.query,
            "custom_pipeline": request.custom_pipeline_name,
            "response": custom_result.response,
            "latency_ms": custom_result.latency_ms,
            "source_pipelines_run": source_pipeline_names,
            "source_results": [
                {
                    "pipeline": r.pipeline_name,
                    "response": r.response[:200] + "..." if len(r.response) > 200 else r.response
                }
                for r in pipeline_results
            ],
            "retrieved_chunks_count": len(custom_result.retrieved_chunks)
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a session and all associated data"""
    try:
        await storage.delete_session(session_id)
        await pipeline_manager.cleanup_session(session_id)
        return {"message": f"Session {session_id} deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
