"""
DocuWise API — FastAPI backend for the web interface
Endpoints:
  POST /upload        — ingest a document
  POST /chat          — query the agent
  GET  /status        — health check & loaded docs
  DELETE /reset       — clear vectorstore and memory
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import shutil
import os
import tempfile
from pathlib import Path
from typing import Optional
from agent import DocumentStore, build_agent

app = FastAPI(title="DocuWise API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state (use Redis/DB in production)
doc_store = DocumentStore(persist_dir="./data/chroma_db")
agent_executor = None
loaded_docs: list[str] = []

SAMPLE_TEXT = """
Quantum Computing Breakthrough Report 2024

Key Findings:
- IBM unveiled a 1000-qubit processor called Condor in December 2023
- Google achieved quantum supremacy performing calculations 47 years faster than classical computers
- Error correction improved by 40% using surface code techniques

Market Impact:
- Global quantum computing market expected to reach $450 billion by 2030
- 35 Fortune 500 companies now have active quantum programs
- Investment in quantum startups hit $2.1 billion in 2024

Technical Challenges:
- Decoherence remains the primary obstacle at ~100 microsecond coherence times
- Operating temperature: 15 millikelvin, near absolute zero

Applications:
- Drug discovery: Pfizer and Merck running quantum chemistry simulations
- Financial modeling: Goldman Sachs using quantum for portfolio optimization
- NIST finalizing post-quantum encryption standards
"""


# ── Request/Response Models ───────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default"


class ChatResponse(BaseModel):
    answer: str
    tools_used: list[str] = []


class StatusResponse(BaseModel):
    docs_loaded: list[str]
    chunk_count: int
    ready: bool


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/status", response_model=StatusResponse)
def get_status():
    return StatusResponse(
        docs_loaded=loaded_docs,
        chunk_count=len(loaded_docs) * 10,  # Approximate
        ready=agent_executor is not None,
    )


@app.post("/load-sample")
def load_sample():
    """Load the built-in sample document."""
    global agent_executor

    count = doc_store.ingest_text(SAMPLE_TEXT, source_name="quantum_report_2024.txt")
    loaded_docs.append("quantum_report_2024.txt")
    agent_executor = build_agent(doc_store)

    return {"message": f"Sample loaded successfully", "chunks": count}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and ingest a PDF or TXT document."""
    global agent_executor

    allowed = {".pdf", ".txt", ".md"}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed:
        raise HTTPException(400, f"Unsupported file type: {ext}. Use PDF, TXT, or MD.")

    # Save to temp file
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        count = doc_store.ingest(tmp_path)
        loaded_docs.append(file.filename)
        agent_executor = build_agent(doc_store)
    finally:
        os.unlink(tmp_path)

    return {
        "filename": file.filename,
        "chunks_indexed": count,
        "message": "Document ingested successfully",
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Query the document agent."""
    if not agent_executor:
        raise HTTPException(
            400,
            "No documents loaded. Upload a document or load the sample first.",
        )

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise HTTPException(500, "ANTHROPIC_API_KEY not configured.")

    try:
        result = agent_executor.invoke({"input": request.message})
        answer = result.get("output", "I couldn't generate a response.")

        # Extract tool names from intermediate steps if available
        steps = result.get("intermediate_steps", [])
        tools_used = list({step[0].tool for step in steps if hasattr(step[0], "tool")})

        return ChatResponse(answer=answer, tools_used=tools_used)

    except Exception as e:
        raise HTTPException(500, f"Agent error: {str(e)}")


@app.delete("/reset")
def reset():
    """Clear all loaded documents and conversation history."""
    global agent_executor, loaded_docs
    agent_executor = None
    loaded_docs = []
    return {"message": "Reset successful"}
