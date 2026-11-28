-- Reference schema for PostgreSQL storage backends.
-- Runtime Python classes manage table creation.
-- Intended for new installations, not legacy migrations.
-- RDKit PostgreSQL extension is required.

CREATE EXTENSION IF NOT EXISTS rdkit;

CREATE SCHEMA IF NOT EXISTS chemstore_v2;

SET search_path TO chemstore_v2, public;

BEGIN;

-- Experiment registry

CREATE TABLE IF NOT EXISTS chemstore_test_runs (
    run_id TEXT PRIMARY KEY,
    test_name TEXT,
    started_at TIMESTAMPTZ,
    backend TEXT,
    table_prefix TEXT,
    note TEXT
);

CREATE TABLE IF NOT EXISTS chemstore_test_tables (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT,
    table_name TEXT,
    created_at TIMESTAMPTZ DEFAULT now()
);

-- Persistent technical identifiers

CREATE TABLE IF NOT EXISTS chemstore_id_counters (
    table_name TEXT NOT NULL,
    run_scope TEXT NOT NULL,
    last_id BIGINT NOT NULL DEFAULT 0,
    PRIMARY KEY (table_name, run_scope),
    CHECK (last_id >= 0)
);

-- Molecular storage

CREATE TABLE IF NOT EXISTS molecules (
    run_id TEXT NOT NULL,
    id TEXT NOT NULL,
    smiles TEXT NOT NULL,
    mol MOL,
    library TEXT,
    props JSONB DEFAULT '{}'::jsonb,
    PRIMARY KEY (run_id, id)
);

CREATE INDEX IF NOT EXISTS idx_molecules_library
ON molecules(library);

CREATE INDEX IF NOT EXISTS idx_molecules_props
ON molecules USING GIN(props);

CREATE INDEX IF NOT EXISTS idx_molecules_run_id
ON molecules(run_id);

CREATE INDEX IF NOT EXISTS idx_molecules_mol
ON molecules USING GIST(mol);

-- Hierarchical molecular representations.
-- Parent identifiers and SDF structures are stored in props.

CREATE TABLE IF NOT EXISTS representations (
    run_id TEXT NOT NULL,
    id TEXT NOT NULL,
    smiles TEXT NOT NULL,
    mol MOL,
    library TEXT,
    props JSONB DEFAULT '{}'::jsonb,
    PRIMARY KEY (run_id, id)
);

CREATE INDEX IF NOT EXISTS idx_representations_library
ON representations(library);

CREATE INDEX IF NOT EXISTS idx_representations_props
ON representations USING GIN(props);

CREATE INDEX IF NOT EXISTS idx_representations_run_id
ON representations(run_id);

CREATE INDEX IF NOT EXISTS idx_representations_mol
ON representations USING GIST(mol);

CREATE INDEX IF NOT EXISTS idx_representations_parent
ON representations(run_id, (props ->> 'parent_id'));

-- Protein storage

CREATE TABLE IF NOT EXISTS proteins (
    run_id TEXT NOT NULL,
    id TEXT NOT NULL,
    sequence TEXT,
    props JSONB NOT NULL DEFAULT '{}'::jsonb,
    PRIMARY KEY (run_id, id)
);

CREATE INDEX IF NOT EXISTS idx_proteins_props
ON proteins USING GIN(props);

COMMIT;

RESET search_path;
