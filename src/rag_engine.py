"""
RAG Document Assistant - Core Engine
Author: Pramisha KC
Description: Retrieval-Augmented Generation pipeline using OpenAI + Supabase
"""

import os
import uuid
from typing import Optional
from openai import OpenAI
from supabase import create_client, Client
from dotenv import load_dotenv

load_dotenv()

# --- Clients ---
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
supabase: Client = create_client(
    os.getenv("SUPABASE_URL"),
    os.getenv("SUPABASE_KEY")
)

EMBED_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
TABLE_NAME = "documents"


# --- Step 1: Generate Embedding ---
def get_embedding(text: str) -> list[float]:
    """Convert text to a vector embedding using OpenAI."""
    response = openai_client.embeddings.create(
        model=EMBED_MODEL,
        input=text.strip()
    )
    return response.data[0].embedding


# --- Step 2: Store Document Chunks in Supabase ---
def store_document(content: str, source: str = "manual") -> str:
    """
    Split document into chunks, embed each chunk,
    and store in Supabase with metadata.
    Returns the document session ID.
    """
    session_id = str(uuid.uuid4())
    chunks = chunk_text(content, chunk_size=500, overlap=50)

    print(f"📄 Storing {len(chunks)} chunks from '{source}'...")

    for i, chunk in enumerate(chunks):
        embedding = get_embedding(chunk)
        supabase.table(TABLE_NAME).insert({
            "id": str(uuid.uuid4()),
            "session_id": session_id,
            "source": source,
            "chunk_index": i,
            "content": chunk,
            "embedding": embedding
        }).execute()

    print(f"✅ Stored successfully. Session ID: {session_id}")
    return session_id


# --- Step 3: Retrieve Relevant Chunks ---
def retrieve_relevant_chunks(query: str, session_id: Optional[str] = None, top_k: int = 5) -> list[dict]:
    """
    Embed the query and find the most semantically similar
    document chunks stored in Supabase using pgvector.
    """
    query_embedding = get_embedding(query)

    # Call Supabase RPC function for vector similarity search
    params = {
        "query_embedding": query_embedding,
        "match_count": top_k
    }
    if session_id:
        params["filter_session"] = session_id

    result = supabase.rpc("match_documents", params).execute()
    return result.data if result.data else []


# --- Step 4: Generate Answer ---
def generate_answer(query: str, context_chunks: list[dict]) -> str:
    """
    Pass retrieved chunks as context to GPT and generate
    a grounded, accurate answer.
    """
    if not context_chunks:
        return "I could not find relevant information in the documents to answer your question."

    context = "\n\n---\n\n".join([chunk["content"] for chunk in context_chunks])

    system_prompt = """You are a helpful AI assistant that answers questions strictly based on the provided document context.
- Only use information from the context below.
- If the answer is not in the context, say so clearly.
- Be concise, accurate, and professional.
- Cite which part of the document your answer comes from when possible."""

    user_prompt = f"""Context from documents:
{context}

Question: {query}

Answer:"""

    response = openai_client.chat.completions.create(
        model=CHAT_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        temperature=0.2,
        max_tokens=800
    )

    return response.choices[0].message.content.strip()


# --- Full RAG Pipeline ---
def ask(query: str, session_id: Optional[str] = None) -> dict:
    """
    End-to-end RAG: retrieve relevant chunks and generate answer.
    Returns the answer and the source chunks used.
    """
    print(f"\n🔍 Query: {query}")
    chunks = retrieve_relevant_chunks(query, session_id=session_id)
    answer = generate_answer(query, chunks)
    print(f"💬 Answer: {answer}")
    return {
        "query": query,
        "answer": answer,
        "sources_used": len(chunks),
        "chunks": chunks
    }


# --- Utility: Chunk Text ---
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split long text into overlapping chunks for better retrieval."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks
