-- RAG Document Assistant - Supabase Setup
-- Run this SQL in your Supabase SQL Editor before starting the app

-- 1. Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Create documents table
CREATE TABLE IF NOT EXISTS documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id UUID NOT NULL,
    source TEXT NOT NULL DEFAULT 'manual',
    chunk_index INTEGER NOT NULL DEFAULT 0,
    content TEXT NOT NULL,
    embedding VECTOR(1536),  -- OpenAI text-embedding-3-small dimension
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- 3. Create vector similarity search index
CREATE INDEX IF NOT EXISTS documents_embedding_idx
ON documents USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- 4. Create the RPC function for similarity search
CREATE OR REPLACE FUNCTION match_documents(
    query_embedding VECTOR(1536),
    match_count INT DEFAULT 5,
    filter_session UUID DEFAULT NULL
)
RETURNS TABLE (
    id UUID,
    session_id UUID,
    source TEXT,
    chunk_index INTEGER,
    content TEXT,
    similarity FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
    RETURN QUERY
    SELECT
        d.id,
        d.session_id,
        d.source,
        d.chunk_index,
        d.content,
        1 - (d.embedding <=> query_embedding) AS similarity
    FROM documents d
    WHERE
        (filter_session IS NULL OR d.session_id = filter_session)
    ORDER BY d.embedding <=> query_embedding
    LIMIT match_count;
END;
$$;

-- 5. Enable Row Level Security (good practice)
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;

-- 6. Allow all authenticated users to read/write (adjust as needed)
CREATE POLICY "Allow all operations" ON documents
    FOR ALL USING (true);
