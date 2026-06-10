"""
RAG Document Assistant - REST API
Author: Pramisha KC
Description: FastAPI endpoints to upload documents and query the RAG pipeline
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import pdfplumber
import io

from src.rag_engine import store_document, ask

app = FastAPI(
    title="RAG Document Assistant API",
    description="Upload documents and ask questions — powered by OpenAI + Supabase pgvector",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# --- Models ---
class QueryRequest(BaseModel):
    query: str
    session_id: Optional[str] = None


class QueryResponse(BaseModel):
    query: str
    answer: str
    sources_used: int
    session_id: Optional[str]


class TextUploadRequest(BaseModel):
    content: str
    source: Optional[str] = "text-input"


# --- Routes ---

@app.get("/")
def root():
    return {
        "message": "RAG Document Assistant is running 🚀",
        "docs": "/docs",
        "endpoints": ["/upload/text", "/upload/pdf", "/query"]
    }


@app.post("/upload/text", summary="Upload plain text as a document")
def upload_text(request: TextUploadRequest):
    """
    Upload raw text content. It will be chunked, embedded,
    and stored in Supabase for future queries.
    """
    if not request.content.strip():
        raise HTTPException(status_code=400, detail="Content cannot be empty.")

    session_id = store_document(request.content, source=request.source)
    return {
        "message": "Document stored successfully.",
        "session_id": session_id,
        "source": request.source
    }


@app.post("/upload/pdf", summary="Upload a PDF document")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF file. Text will be extracted, chunked, embedded,
    and stored in Supabase for future queries.
    """
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    contents = await file.read()
    text = ""

    with pdfplumber.open(io.BytesIO(contents)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    if not text.strip():
        raise HTTPException(status_code=422, detail="Could not extract text from PDF.")

    session_id = store_document(text, source=file.filename)
    return {
        "message": "PDF processed and stored successfully.",
        "session_id": session_id,
        "filename": file.filename,
        "pages_processed": len(text.split("\n"))
    }


@app.post("/query", response_model=QueryResponse, summary="Ask a question about uploaded documents")
def query_documents(request: QueryRequest):
    """
    Ask a question. The system retrieves the most relevant document
    chunks from Supabase and generates a grounded answer using GPT.
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    result = ask(request.query, session_id=request.session_id)

    return {
        "query": result["query"],
        "answer": result["answer"],
        "sources_used": result["sources_used"],
        "session_id": request.session_id
    }


@app.get("/health", summary="Health check")
def health():
    return {"status": "healthy"}
