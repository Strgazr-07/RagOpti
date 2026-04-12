"""
Storage Service
Handles persistence of evaluation results and session data
"""

import json
import os
from typing import List, Dict, Any, Optional
from datetime import datetime, timezone
import asyncio
from collections import defaultdict

from app.services.logging_config import get_logger

logger = get_logger(__name__)


class StorageService:
    """In-memory storage for evaluation results and analytics"""
    
    def __init__(self, persist_path: Optional[str] = None):
        self.persist_path = persist_path or "./data"
        self.sessions: Dict[str, Dict[str, Any]] = {}
        self.evaluations: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self._lock = asyncio.Lock()
        
        # Load persisted data if available
        self._load_data()
    
    def _load_data(self):
        """Load persisted data from disk"""
        try:
            data_file = os.path.join(self.persist_path, "evaluations.json")
            if os.path.exists(data_file):
                with open(data_file, "r") as f:
                    data = json.load(f)
                    self.evaluations = defaultdict(list, data.get("evaluations", {}))
                    self.sessions = data.get("sessions", {})
        except Exception as e:
            logger.warning("Could not load persisted data: %s", e)
    
    async def _persist_data(self):
        """Persist data to disk"""
        try:
            os.makedirs(self.persist_path, exist_ok=True)
            data_file = os.path.join(self.persist_path, "evaluations.json")
            
            with open(data_file, "w") as f:
                json.dump({
                    "evaluations": dict(self.evaluations),
                    "sessions": self.sessions
                }, f, indent=2, default=str)
        except Exception as e:
            logger.error("Failed to persist data: %s", e)
    
    async def store_evaluation(
        self,
        session_id: str,
        query: str,
        results: List[Dict[str, Any]],
        recommendation: Dict[str, Any]
    ) -> None:
        """Store an evaluation result"""
        
        async with self._lock:
            evaluation = {
                "query": query,
                "results": results,
                "recommendation": recommendation,
                "timestamp": datetime.now(timezone.utc).isoformat()
            }
            
            self.evaluations[session_id].append(evaluation)
            
            # Update session info
            if session_id not in self.sessions:
                self.sessions[session_id] = {
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "query_count": 0
                }
            
            self.sessions[session_id]["query_count"] += 1
            self.sessions[session_id]["last_query_at"] = datetime.now(timezone.utc).isoformat()
            
            # Persist to disk
            await self._persist_data()
    
    async def get_session_history(
        self,
        session_id: str
    ) -> List[Dict[str, Any]]:
        """Get all evaluations for a session"""
        
        return self.evaluations.get(session_id, [])
    
    async def get_session_analytics(
        self,
        session_id: str
    ) -> Dict[str, Any]:
        """Calculate aggregated analytics for a session"""
        
        evaluations = self.evaluations.get(session_id, [])
        
        if not evaluations:
            return {
                "total_queries": 0,
                "pipelines": {},
                "average_scores": {},
                "trends": []
            }
        
        # Aggregate pipeline performance
        pipeline_stats = defaultdict(lambda: {
            "total_queries": 0,
            "scores": defaultdict(list),
            "latencies": [],
            "costs": [],
            "wins": 0
        })
        
        for evaluation in evaluations:
            results = evaluation.get("results", [])
            recommendation = evaluation.get("recommendation", {})
            best_pipeline = recommendation.get("best_overall", {}).get("pipeline", "")
            
            for result in results:
                pipeline_name = result["pipeline_name"]
                stats = pipeline_stats[pipeline_name]
                
                stats["total_queries"] += 1
                stats["latencies"].append(result["latency_ms"])
                stats["costs"].append(result["cost_estimate"])
                
                for score_name, score_value in result["scores"].items():
                    stats["scores"][score_name].append(score_value)
                
                if pipeline_name == best_pipeline:
                    stats["wins"] += 1
        
        # Calculate averages
        pipeline_analytics = {}
        for name, stats in pipeline_stats.items():
            avg_scores = {
                k: sum(v) / len(v) if v else 0
                for k, v in stats["scores"].items()
            }
            
            pipeline_analytics[name] = {
                "total_queries": stats["total_queries"],
                "win_rate": stats["wins"] / len(evaluations) if evaluations else 0,
                "average_scores": avg_scores,
                "average_latency_ms": sum(stats["latencies"]) / len(stats["latencies"]) if stats["latencies"] else 0,
                "average_cost": sum(stats["costs"]) / len(stats["costs"]) if stats["costs"] else 0
            }
        
        # Calculate trends over time
        trends = []
        for evaluation in evaluations[-10:]:  # Last 10 evaluations
            trend_entry = {
                "timestamp": evaluation["timestamp"],
                "query": evaluation["query"][:50] + "..." if len(evaluation["query"]) > 50 else evaluation["query"],
                "best_pipeline": evaluation["recommendation"].get("best_overall", {}).get("pipeline", ""),
                "best_score": evaluation["recommendation"].get("best_overall", {}).get("score", 0)
            }
            trends.append(trend_entry)
        
        return {
            "total_queries": len(evaluations),
            "session_info": self.sessions.get(session_id, {}),
            "pipelines": pipeline_analytics,
            "trends": trends,
            "latest_recommendation": evaluations[-1]["recommendation"] if evaluations else None
        }
    
    async def delete_session(self, session_id: str) -> None:
        """Delete all data for a session"""
        
        async with self._lock:
            if session_id in self.evaluations:
                del self.evaluations[session_id]
            
            if session_id in self.sessions:
                del self.sessions[session_id]
            
            await self._persist_data()
    
    async def get_all_sessions(self) -> List[Dict[str, Any]]:
        """Get all sessions with summary info"""
        
        sessions = []
        for session_id, info in self.sessions.items():
            sessions.append({
                "session_id": session_id,
                "created_at": info.get("created_at"),
                "last_query_at": info.get("last_query_at"),
                "query_count": info.get("query_count", 0)
            })
        
        return sessions
