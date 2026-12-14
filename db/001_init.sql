/*
Bid Radar AI schema, milestone 1.

Two tables:
  documents  one row per tender or tender document
  chunks     embedded, searchable slices of a document

The chunks table denormalizes the filter columns (region, portal,
trade_bucket, closing_at) so retrieval can pre-filter inside SQL before the
vector and full text indexes are touched. Keeping the join to documents out of
the hot path matters once the corpus grows, and it keeps both search queries
using the exact same WHERE clause.
*/

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_type    TEXT NOT NULL DEFAULT 'tender_doc'
                   CHECK (source_type IN ('bid_radar', 'tender_doc')),
    external_key   TEXT NOT NULL UNIQUE,
    title          TEXT NOT NULL DEFAULT '',
    portal         TEXT NOT NULL DEFAULT '',
    region         TEXT NOT NULL DEFAULT '',
    trade_bucket   TEXT NOT NULL DEFAULT '',
    bid_number     TEXT NOT NULL DEFAULT '',
    closing_at     TIMESTAMPTZ,
    url            TEXT NOT NULL DEFAULT '',
    content_sha256 TEXT NOT NULL,
    metadata       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id    UUID NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index    INTEGER NOT NULL CHECK (chunk_index >= 0),
    section_label  TEXT NOT NULL DEFAULT '',
    content        TEXT NOT NULL,
    token_estimate INTEGER NOT NULL DEFAULT 0 CHECK (token_estimate >= 0),
    embedding      VECTOR(384),
    tsv            TSVECTOR GENERATED ALWAYS AS (
                       to_tsvector(
                           'english',
                           coalesce(section_label, '') || ' ' || content
                       )
                   ) STORED,
    region         TEXT,
    portal         TEXT,
    trade_bucket   TEXT,
    closing_at     TIMESTAMPTZ,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chunks_document_chunk_unique UNIQUE (document_id, chunk_index)
);

/* Approximate nearest neighbour search on cosine distance. */
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

/* Lexical search index over the generated tsvector. */
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);

/* Pre-filter indexes matching the retrieval filter surface. */
CREATE INDEX IF NOT EXISTS chunks_filter_idx ON chunks (region, portal, trade_bucket);
CREATE INDEX IF NOT EXISTS chunks_closing_at_idx ON chunks (closing_at)
    WHERE closing_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS documents_source_type_idx ON documents (source_type);
CREATE INDEX IF NOT EXISTS documents_bid_number_idx ON documents (bid_number);

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
BEGIN
    NEW.updated_at = now();
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS documents_set_updated_at ON documents;
CREATE TRIGGER documents_set_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW
    EXECUTE FUNCTION set_updated_at();
