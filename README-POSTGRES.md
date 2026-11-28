# PostgreSQL Storage Backends for QSPRpred

## Overview

This development branch extends QSPRpred with PostgreSQL-backed storage while preserving the original Pandas-based implementations. The goal is persistent storage for chemical libraries, molecular representations and protein targets, supporting QSPRpred and the planned Spock integration.

## Architecture

| Component | Responsibility |
|---|---|
| `PostgresChemStore` | Molecules, SMILES, identifiers, chemical properties and SMARTS searches |
| `PostgresRepresentationStore` | Hierarchical representations, conformers and docking poses |
| `PostgresProteinStorage` | Protein sequences, PDB, FASTA and target metadata |
| `PostgresIDAllocator` | Persistent, atomic technical identifier allocation |
| RDKit Cartridge | Server-side chemical structure operations |

The original `PandasChemStore`, `PandasRepresentationStore` and `TabularProteinStorage` remain available. Molecular standardization and identifier processing reuse shared QSPRpred functionality, as does hierarchical representation processing.

### QSPRpred workflow

```text
PostgresChemStore
    -> MoleculeTable
    -> QSPRTable
    -> Molecular descriptors (MorganFP, etc.)
    -> QSPRModel / machine learning
    -> Predictions
```

### Planned Spock integration

```text
SpockStorage
    +-- PostgresChemStore           (ligands)
    +-- PostgresRepresentationStore (protomers, conformers, poses)
    +-- PostgresProteinStorage      (protein targets)
                |
        PostgreSQL + RDKit
```

All three PostgreSQL backends have been implemented and tested. Spock end-to-end integration remains pending.

## Installation

From the repository, in an activated Python virtual environment:

```bash
python -m pip install -e ".[postgres]" biopython
```

Validated development environment: Python 3.12.3, RDKit 2025.9.6, psycopg 3.3.9, pandas 3.1.1, PuLP 2.9.0, Biopython 1.88 and Neon PostgreSQL with RDKit Cartridge.

## Database configuration

Use a PostgreSQL server supporting the RDKit Cartridge, such as [Neon](https://neon.tech/). Configure the connection string through the environment variable `QSPR_POSTGRES_DSN`:

```text
postgresql://USER:PASSWORD@HOST/DATABASE?sslmode=require
```

Never commit real credentials. In GitHub Codespaces, configure `QSPR_POSTGRES_DSN` as a Codespaces secret. For interactive shell configuration without echoing the secret:

```bash
read -r -s -p "PostgreSQL connection string: " QSPR_POSTGRES_DSN
echo
export QSPR_POSTGRES_DSN
```

Enable RDKit and create the development schema using an appropriately authorized database role:

```sql
CREATE EXTENSION IF NOT EXISTS rdkit;
CREATE SCHEMA IF NOT EXISTS chemstore_v2;
```

The database role requires appropriate schema and table permissions. Extension installation may require additional privileges. Legacy scripts may also read `QSPR_POSTGRES_SCHEMA`, `QSPR_POSTGRES_TABLE` and `QSPR_USE_RDKIT`; the Python examples below explicitly configure the schema and table names.

## Database model

The current development schema is `chemstore_v2`. Table names are configurable.

| Table | Purpose |
|---|---|
| `molecules` | Root molecular structures and properties |
| `representations` | Conformers, docking poses and parent relationships |
| `proteins` | Protein sequences and structural metadata |
| `chemstore_id_counters` | Atomic identifier allocation |
| `chemstore_test_runs` | Experiment and test-run registry |
| `chemstore_test_tables` | Registered molecular experiment tables |

Molecular and representation tables contain `run_id`, `id`, `smiles`, `mol` (RDKit MOL), `library` and `props` (JSONB). Protein tables contain `run_id`, `id`, `sequence` and `props` (JSONB). Run-scoped tables use the composite primary key `(run_id, id)`. Legacy unscoped molecular tables use `id` as their primary key.

GIN indexes support JSONB properties, GiST indexes support molecular searches, and representation parent identifiers have a dedicated index. The counter table uses `(table_name, run_scope)` as its primary key.

The [reference SQL schema](qsprpred/extra/data/storage/postgres/schema.sql) describes a new run-scoped installation. Python storage classes manage runtime table creation. The SQL file is not a migration script for existing `public` tables and has not been independently executed.

## Python API

Create an experiment after preparing the target schema:

```python
import os
import uuid

from qsprpred.extra.data.storage.postgres import (
    PostgresChemStore,
    PostgresRepresentationStore,
    PostgresProteinStorage,
)

config = {
    "connection_string": os.environ["QSPR_POSTGRES_DSN"],
    "schema": "chemstore_v2",
    "run_id": f"experiment_{uuid.uuid4().hex}",
}

molecules = PostgresChemStore(
    name="Molecules", table_name="molecules", **config
)
representations = PostgresRepresentationStore(
    name="Representations", chem_store=molecules,
    table_name="representations",
)
proteins = PostgresProteinStorage(
    name="Proteins", table_name="proteins", **config
)

molecules.addMols(["CCO", "CCN"], props={"score": [1.0, 2.0]})
print(molecules.getMolIDs())
print(molecules.getDF())
result = molecules.searchWithSMARTS(["N"])
print(result.getMolCount())
```

Record the experiment's `run_id` and configuration. Reopen the same schema, table names and run ID with `create=False` and the same processing configuration.

### Molecular processing

`PapyrusStandardizer` and `InchiIdentifier` can be supplied when constructing `PostgresChemStore`. The standardization pipeline filters rejected molecules. Chemical identifiers support deduplication across libraries; existing molecules are preserved when duplicate chemical identifiers are encountered during `addMols`.

Technical identifiers are allocated using persistent database counters rather than process-local counters. Allocation is atomic and supports concurrent insertion. Identifiers are unique within the corresponding table and experiment scope; gaps are possible.

Property and SMARTS searches execute on the database server. SMARTS supports AND/OR combinations and chirality configuration. PostgreSQL regular-expression semantics may differ from Python's.

### Hierarchical representations

```text
Root molecule
    +-- Protomer
    |   +-- Conformer
    |   +-- Docking pose
    +-- Alternative representation
```

Parent relationships are stored in the `parent_id` property. SDF molecular structures stored in `sdf` preserve three-dimensional coordinates. Docking metadata, including target identifiers, can be stored as representation properties. Hierarchical retrieval and recursive deletion are supported.

### Protein storage

`PostgresProteinStorage` implements the `ProteinStorage` interface and persists protein identifiers, amino acid sequences, PDB structures, FASTA records and additional target metadata. It supports property searches, subsets and PCM metadata without requiring local Pandas files for the stored protein records.

## Persistence and security

Use a unique `run_id` for each independent experiment. Reopening a storage object with the same configuration provides access to persisted data. Run-scoped clearing affects only the selected experiment; unscoped molecular storage does not provide that protection.

Storage serialization excludes the connection string and restores it from `QSPR_POSTGRES_DSN` during deserialization. Do not store credentials in arbitrary molecule or protein properties. Direct database access requires authorized credentials; this implementation is not a public API or a multi-tenant authorization system.

## Automated tests

New PostgreSQL integration tests:

```bash
python -m pytest qsprpred/extra/data/storage/postgres/test_postgres_backends.py -v
```

These ten tests cover persistent and concurrent identifiers, chemical deduplication, experiment isolation, SQL property and SMARTS searches, subset source protection, hierarchical representations and 3D coordinates, protein persistence and credential-free serialization. They create isolated temporary schemas and remove them after execution. A database role with schema creation and deletion privileges is required. Tests skip when `QSPR_POSTGRES_DSN` is not configured.

Original Pandas storage tests:

```bash
env -u QSPR_POSTGRES_DSN python -m pytest qsprpred/data/storage/tests.py -k "not Postgres" -v
```

Existing PostgreSQL tests are retained under `qsprpred/extra/data/storage/postgres/`:

- `test_postgres_chemstore.py`
- `test_molecule_table_postgres.py`
- `test_model_postgres_storage.py`
- `test_qsprtable_postgres_workflow.py`
- `test_qsprmodel_training_postgres.py`
- `tests.py` (legacy opt-in storage tests)

Legacy tests may use fixed table names, unscoped clearing and older assumptions about identifier allocation. Run them only against a dedicated disposable test database after reviewing their configuration. They have not been revalidated as a group after the latest changes.

## Existing utilities

The following scripts are retained from the earlier PostgreSQL implementation:

- `scripts/test_connection.py`
- `scripts/test_rdkit.py`
- `scripts/init_postgres_chemstore.py`
- `scripts/test_postgres_chemstore.py`
- `scripts/demo_postgres_qspr_workflow.py`
- `scripts/cleanup_legacy_postgres_test_tables.py`

The existing demonstration covers molecular storage, descriptor calculation, RandomForest training and predictions. Review schema configuration before running these utilities. Do not execute legacy cleanup against active experiment data.

Inspect registered molecular runs using read-only queries:

```sql
SELECT * FROM chemstore_v2.chemstore_test_runs
ORDER BY started_at DESC;

SELECT * FROM chemstore_v2.chemstore_test_tables
ORDER BY created_at DESC;
```

## Validation results

Validation performed on 28 November 2026:

| Test group | Result |
|---|---|
| New PostgreSQL integration tests | 10 passed |
| Original Pandas storage tests | 7 passed |
| Extended regression tests | 182 passed, 1 failed |
| Additional table test module | Collection error |

The two regression problems were reproduced against unchanged baseline commit `cca86d1b`:

1. `TopKatApplicabilityDomain` serialization: `AttributeError` (missing `get_params` method).
2. `PredictorDescriptor` Random Forest deserialization: `KeyError: 'module'`.

Environment: ml2json 1.0.0 and scikit-learn 1.9.1. The serialized Random Forest model used scikit-learn 1.4.0. These pre-existing problems were not modified as part of the PostgreSQL implementation. The Pandas storage tests are included in the extended regression count and should not be added to it.

## Current limitations

- Migration of legacy `public` tables is pending. Existing primary keys are not automatically migrated.
- RDKit Cartridge is required by the current molecular schema.
- Named molecular subsets are materialized as tables. Reusing destination names replaces results within the current scope; concurrent operations targeting the same destination may conflict.
- Molecular subset property projection is pending.
- Hierarchical integrity is managed by the application, not database foreign keys. Arbitrary identifiers and concurrent hierarchy mutations require further validation.
- Protein storage is not fully validated for all inherited iteration and provider workflows.
- Legacy utilities and model workflows require separate revalidation after the latest changes.
- Performance optimization is outside the current scope.
- Spock end-to-end integration remains pending.

The implementation is intended for research and development workflows.

## Next stage

Integrate all three PostgreSQL backends into Spock while preserving its existing local storage option. Validate the complete molecular docking workflow. Database migration and cleanup will follow successful end-to-end validation; retain `chemstore_v2` until then.
