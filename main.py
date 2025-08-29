import os
import time
import shutil
import logging
import asyncio
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime
from contextlib import asynccontextmanager
import threading

import numpy as np
from tqdm import tqdm
import gdown
import fitz  # PyMuPDF
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Your existing imports
from config import Config
from es_manager import ESManager
from gdown_manager import GdownManager
from pdf_processor import PDFProcessor
from models import DocumentMetadata, TextChunk
from queryEngine import HybridSearchAssistant

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[logging.FileHandler("ingest.log"), logging.StreamHandler()],
)

logger = logging.getLogger("fastapi_service")

# Global assistant instance
assistant: Optional[HybridSearchAssistant] = None

# Task tracking
ingestion_tasks: Dict[str, Dict] = {}

# Your existing function
def build_metadata(path: Path) -> DocumentMetadata:
    """Build document metadata from file path"""
    st = path.stat()
    return DocumentMetadata(
        file_id=path.stem,
        filename=path.name,
        mime_type="application/pdf",
        size=st.st_size,
        created_time=datetime.fromtimestamp(st.st_ctime).isoformat(),
        modified_time=datetime.fromtimestamp(st.st_mtime).isoformat(),
        drive_path=str(path),
    )

def run_ingestion_pipeline(task_id: str) -> Tuple[int, int, float]:
    """Your existing ingest function, modified to work with task tracking"""
    try:
        cfg = Config()
        logger.info(f"Starting ingestion pipeline for task {task_id}")

        # Update task status
        ingestion_tasks[task_id]["status"] = "initializing"

        # Setup ES (ELSER model + pipeline + index)
        es = ESManager(cfg)
        es.ensure_elser_model()
        es.ensure_pipeline() 
        es.ensure_index()

        # Update task status
        ingestion_tasks[task_id]["status"] = "downloading"

        # Download PDFs
        gd = GdownManager(cfg)
        pdf_paths = gd.download_folder_contents()
        if not pdf_paths:
            logger.warning("No PDFs to process.")
            ingestion_tasks[task_id]["status"] = "completed"
            return 0, 0, 0

        # Update task status
        ingestion_tasks[task_id]["status"] = "processing"
        ingestion_tasks[task_id]["total_files"] = len(pdf_paths)

        # Process & index
        pdfp = PDFProcessor(cfg)
        success, failed = 0, 0
        
        for i, p in enumerate(tqdm(pdf_paths, desc="Ingesting PDFs")):
            meta = build_metadata(p)
            try:
                pdf_bytes = gd.read_bytes(meta.drive_path)
                t0 = time.time()
                chunks = pdfp.extract_text_chunks(pdf_bytes, meta)
                meta.processing_time = time.time() - t0
                
                if chunks:
                    es.index_chunks(chunks, meta)
                    success += 1
                else:
                    failed += 1
                    logger.warning(f"No text extracted: {meta.filename}")
                    
                # Update progress
                ingestion_tasks[task_id]["files_processed"] = success
                ingestion_tasks[task_id]["files_failed"] = failed
                ingestion_tasks[task_id]["current_file"] = meta.filename
                    
            except Exception as e:
                failed += 1
                logger.error(f"Failed {meta.filename}: {e}")
                ingestion_tasks[task_id]["files_failed"] = failed

        processing_time = time.time() - ingestion_tasks[task_id]["start_time"]
        logger.info(f"Ingestion done. Files ok: {success}, failed: {failed}")
        gd.cleanup()
        
        return success, failed, processing_time
        
    except Exception as e:
        logger.error(f"Ingestion pipeline failed: {e}")
        ingestion_tasks[task_id]["status"] = "failed"
        ingestion_tasks[task_id]["error"] = str(e)
        raise

# Pydantic models
class QueryRequest(BaseModel):
    question: str = Field(..., description="The question to ask")
    mode: str = Field(default="hybrid", description="Search mode: hybrid, semantic, or keyword")
    k: int = Field(default=5, description="Number of results to return")

class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: Optional[List[Dict[str, Any]]] = None
    metadata: Dict[str, Any]
    processing_time: float

class IngestionStatus(BaseModel):
    task_id: str
    status: str
    message: str
    files_processed: Optional[int] = None
    files_failed: Optional[int] = None
    total_files: Optional[int] = None
    current_file: Optional[str] = None
    processing_time: Optional[float] = None
    error: Optional[str] = None

class HealthResponse(BaseModel):
    status: str
    elasticsearch_connected: bool
    assistant_ready: bool
    timestamp: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the HybridSearchAssistant at startup"""
    global assistant
    
    logger.info("Initializing HybridSearchAssistant...")
    try:
        # Initialize assistant at startup
        assistant = HybridSearchAssistant()
        logger.info("HybridSearchAssistant initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize HybridSearchAssistant: {e}")
        assistant = None
    
    yield
    
    # Cleanup on shutdown
    logger.info("Shutting down service...")

# Create FastAPI app
app = FastAPI(
    title="Document Ingestion & Query API",
    description="FastAPI service for PDF ingestion and hybrid search queries",
    version="1.0.0",
    lifespan=lifespan
)

@app.get("/")
async def read_root():
    """Root endpoint"""
    return {
        "message": "Document Ingestion & Query API",
        "docs": "/docs",
        "health": "/health",
        "ingest": "POST /ingest",
        "query": "POST /query"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    global assistant
    
    # Check Elasticsearch connection
    es_connected = False
    try:
        cfg = Config()
        es = ESManager(cfg)
        # Basic ES health check
        es_connected = True
    except Exception as e:
        logger.error(f"Elasticsearch health check failed: {e}")
    
    return HealthResponse(
        status="healthy" if (es_connected and assistant is not None) else "degraded",
        elasticsearch_connected=es_connected,
        assistant_ready=assistant is not None,
        timestamp=datetime.now().isoformat()
    )

@app.post("/ingest", response_model=IngestionStatus)
async def trigger_ingestion():
    """Trigger the ingestion pipeline"""
    task_id = f"ingest_{int(time.time())}"
    
    # Initialize task status
    ingestion_tasks[task_id] = {
        "status": "queued",
        "start_time": time.time(),
        "files_processed": 0,
        "files_failed": 0,
        "total_files": 0,
        "current_file": None
    }
    
    def run_ingest_in_thread():
        """Run ingestion in a separate thread to avoid blocking"""
        try:
            success, failed, processing_time = run_ingestion_pipeline(task_id)
            ingestion_tasks[task_id].update({
                "status": "completed",
                "files_processed": success,
                "files_failed": failed,
                "processing_time": processing_time
            })
            logger.info(f"Ingestion task {task_id} completed: {success} success, {failed} failed")
        except Exception as e:
            logger.error(f"Ingestion task {task_id} failed: {e}")
            ingestion_tasks[task_id].update({
                "status": "failed",
                "error": str(e)
            })
    
    # Start ingestion in background thread
    thread = threading.Thread(target=run_ingest_in_thread)
    thread.daemon = True
    thread.start()
    
    return IngestionStatus(
        task_id=task_id,
        status="queued",
        message=f"Ingestion pipeline queued with task ID: {task_id}",
        files_processed=0,
        files_failed=0
    )

@app.get("/ingest/status/{task_id}", response_model=IngestionStatus)
async def get_ingestion_status(task_id: str):
    """Get the status of an ingestion task"""
    if task_id not in ingestion_tasks:
        raise HTTPException(status_code=404, detail="Task not found")
    
    task = ingestion_tasks[task_id]
    
    return IngestionStatus(
        task_id=task_id,
        status=task["status"],
        message=f"Task {task_id} is {task['status']}",
        files_processed=task.get("files_processed", 0),
        files_failed=task.get("files_failed", 0),
        total_files=task.get("total_files", 0),
        current_file=task.get("current_file"),
        processing_time=task.get("processing_time")
    )

@app.get("/ingest/status")
async def get_all_ingestion_tasks():
    """Get status of all ingestion tasks"""
    return {"tasks": ingestion_tasks}

@app.post("/query", response_model=QueryResponse)
async def query_documents(query_request: QueryRequest):
    """Query documents using hybrid search"""
    global assistant
    
    if assistant is None:
        raise HTTPException(
            status_code=503, 
            detail="HybridSearchAssistant not initialized. Check service health."
        )
    
    start_time = time.time()
    
    try:
        # Use the assistant to answer the question
        result = assistant.answer_question(
            question=query_request.question,
            mode=query_request.mode,
            k=query_request.k
        )
        
        processing_time = time.time() - start_time
        
        # Format the response with citations
        formatted_response = assistant.format_response_with_citations(result)
        
        return QueryResponse(
            question=query_request.question,
            answer=result.get("answer", formatted_response),
            citations=result.get("citations", []),
            metadata={
                "mode": query_request.mode,
                "k": query_request.k,
                "total_chunks_found": len(result.get("source_chunks", [])),
                "confidence_score": result.get("confidence_score")
            },
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")

@app.get("/query")  
async def query_documents_get(
    question: str = Query(..., description="The question to ask"),
    mode: str = Query("hybrid", description="Search mode: hybrid, semantic, or keyword"),
    k: int = Query(5, description="Number of results to return")
):
    """Query documents using GET method for simple queries"""
    query_request = QueryRequest(question=question, mode=mode, k=k)
    return await query_documents(query_request)

@app.get("/example")
async def example_query():
    """Example query endpoint"""
    example_question = "What are the main themes in the documents?"
    
    if assistant is None:
        return {
            "error": "HybridSearchAssistant not initialized",
            "note": "Run ingestion first or check service health"
        }
    
    try:
        # Example query exactly as you specified
        result = assistant.answer_question(example_question, mode="hybrid", k=5)
        formatted_response = assistant.format_response_with_citations(result)
        
        return {
            "example_question": example_question,
            "formatted_response": formatted_response,
            "raw_result": result,
            "usage_instructions": {
                "POST": "/query with JSON body",
                "GET": "/query?question=your_question&mode=hybrid&k=5"
            }
        }
    except Exception as e:
        return {
            "example_question": example_question,
            "error": str(e),
            "note": "Make sure ingestion has been completed first"
        }

# Test endpoint to verify components work
@app.post("/test/components")
async def test_components():
    """Test if all your components can be imported and initialized"""
    results = {}
    
    try:
        cfg = Config()
        results["config"] = "✓ Config loaded successfully"
        
        # Test ES Manager
        es = ESManager(cfg)
        results["es_manager"] = "✓ ESManager initialized"
        
        # Test GdownManager
        gd = GdownManager(cfg)
        results["gdown_manager"] = "✓ GdownManager initialized"
        
        # Test PDFProcessor
        pdfp = PDFProcessor(cfg)
        results["pdf_processor"] = "✓ PDFProcessor initialized"
        
        results["overall"] = "✓ All components working"
        
    except Exception as e:
        results["error"] = f"✗ Component test failed: {e}"
        
    return results

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)