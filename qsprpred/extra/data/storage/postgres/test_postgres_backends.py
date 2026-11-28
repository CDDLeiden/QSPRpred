"""Integration tests for PostgreSQL storage backends."""

import os
import pickle
import uuid
from concurrent.futures import ThreadPoolExecutor

import jsonpickle
import numpy as np
import psycopg
import pytest
from psycopg import sql
from rdkit import Chem
from rdkit.Chem import AllChem

from qsprpred.data.chem.identifiers import InchiIdentifier
from qsprpred.extra.data.storage.protein.tabular_pcm import TabularProtein

from . import (
    PostgresChemStore,
    PostgresRepresentationStore,
    PostgresProteinStorage,
)


@pytest.fixture
def db_config():
    dsn = os.getenv("QSPR_POSTGRES_DSN")

    if not dsn:
        pytest.skip("QSPR_POSTGRES_DSN is not configured")

    schema = f"qspr_test_{uuid.uuid4().hex[:12]}"

    with psycopg.connect(dsn) as conn:
        conn.execute(
            sql.SQL("CREATE SCHEMA {}").format(
                sql.Identifier(schema)
            )
        )

    try:
        yield {
            "connection_string": dsn,
            "schema": schema,
            "run_id": "integration_test",
        }
    finally:
        with psycopg.connect(dsn) as conn:
            conn.execute(
                sql.SQL("DROP SCHEMA {} CASCADE").format(
                    sql.Identifier(schema)
                )
            )


@pytest.fixture
def molecules(db_config):
    return PostgresChemStore(
        name="TestMolecules",
        table_name="molecules",
        **db_config,
    )


def test_persistent_identifiers(molecules, db_config):
    first = molecules.addMols(["CCO", "CCN"])

    assert [m.id for m in first] == ["00001", "00002"]

    reopened = PostgresChemStore(
        name="TestMolecules",
        table_name="molecules",
        create=False,
        **db_config,
    )

    added = reopened.addMols(["CCC"])

    assert added[0].id == "00003"
    assert len(reopened) == 3


def test_concurrent_identifiers(molecules, db_config):
    def insert_batch(_):
        store = PostgresChemStore(
            name="TestMolecules",
            table_name="molecules",
            create=False,
            **db_config,
        )

        return [
            mol.id
            for mol in store.addMols(["CCO", "CCN", "CCC"])
        ]

    with ThreadPoolExecutor(max_workers=4) as pool:
        batches = list(pool.map(insert_batch, range(4)))

    ids = [mol_id for batch in batches for mol_id in batch]

    assert len(ids) == 12
    assert len(set(ids)) == 12
    assert len(molecules) == 12


def test_chemical_deduplication(db_config):
    store = PostgresChemStore(
        name="ChemicalIdentifiers",
        table_name="molecules",
        identifier=InchiIdentifier(),
        **db_config,
    )

    store.addMols(
        ["CCO", "OCC", "CCN"],
        props={"score": [1, 2, 3]},
    )

    assert len(store) == 2

    assert store.addMols(
        ["OCC"],
        props={"score": [99]},
    ) == []

    assert sorted(store.getProperty("score")) == [1, 3]


def test_experiment_isolation(molecules, db_config):
    molecules.addMols(["CCO", "CCN"])

    config = dict(db_config)
    config["run_id"] = "another_experiment"

    other = PostgresChemStore(
        name="TestMolecules",
        table_name="molecules",
        **config,
    )

    other.addMols(["CCC"])

    assert len(other) == 1
    assert len(molecules) == 2

    other.clear()

    assert len(other) == 0
    assert len(molecules) == 2


def test_sql_property_search(molecules):
    molecules.addMols(
        ["CCO", "CCN", "CCC"],
        props={
            "target": ["kinase", "kinase", "receptor"],
            "score": [1, 2, 3],
        },
    )

    assert len(
        molecules.searchOnProperty(
            "target", ["kinase"], exact=True
        )
    ) == 2

    assert len(
        molecules.searchOnProperty("score", [2])
    ) == 1

    assert len(
        molecules.searchOnProperty("target", ["kin.*"])
    ) == 2

    assert len(
        molecules.searchOnProperty("target", ["missing"])
    ) == 0

    assert len(molecules) == 3


def test_smarts_search(molecules):
    molecules.addMols(
        ["CCO", "CCN", "c1ccccc1", "Cc1ccccc1"]
    )

    assert len(
        molecules.searchWithSMARTS(["c1ccccc1"])
    ) == 2

    assert len(
        molecules.searchWithSMARTS(
            ["N", "c1ccccc1"], operator="or"
        )
    ) == 3

    assert len(
        molecules.searchWithSMARTS(
            ["N", "c1ccccc1"], operator="and"
        )
    ) == 0


def test_subset_source_protection(molecules):
    molecules.addMols(["CCO", "CCN"])

    ids = list(molecules.getMolIDs())

    with pytest.raises(ValueError):
        molecules._clone_with_ids(
            ids, name=molecules.tableName
        )

    assert len(molecules) == 2

    subset = molecules._clone_with_ids(
        ids[:1], name="selected_molecules"
    )

    assert len(subset) == 1
    assert len(molecules) == 2


def test_representation_hierarchy(molecules):
    root = molecules.addMols(["CCO"])[0]

    store = PostgresRepresentationStore(
        name="Representations",
        chem_store=molecules,
        table_name="representations",
    )

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))

    assert AllChem.EmbedMolecule(
        mol, randomSeed=42
    ) == 0

    sdf = Chem.MolToMolBlock(mol)

    parent = store.addMols(
        ["CCO"],
        props={
            "parent_id": [root.id],
            "sdf": [sdf],
        },
    )[0]

    child = store.addMols(
        ["CCO"],
        props={
            "parent_id": [parent.id],
            "sdf": [sdf],
            "target": ["Protein001"],
        },
    )[0]

    loaded = store.getMol(root.id)

    assert len(loaded.representations) == 1

    loaded_parent = loaded.representations[0]

    assert loaded_parent.id == parent.id
    assert loaded_parent.props["sdf"] == sdf
    assert loaded_parent.representations[0].id == child.id

    restored = Chem.MolFromMolBlock(
        loaded_parent.props["sdf"],
        removeHs=False,
    )

    assert np.allclose(
        mol.GetConformer().GetPositions(),
        restored.GetConformer().GetPositions(),
        atol=0.0001,
    )

    reopened = PostgresRepresentationStore(
        name="Representations",
        chem_store=molecules,
        table_name="representations",
        create=False,
    )

    assert reopened.getMol(parent.id).id == parent.id


def test_protein_persistence(db_config):
    store = PostgresProteinStorage(
        name="Proteins",
        table_name="proteins",
        **db_config,
    )

    pdb = (
        "ATOM      1  N   ALA A   1      "
        "11.104  13.207   9.100  1.00 20.00           N\n"
        "END\n"
    )

    fasta = ">Protein001\nACDEFGHIK\n"

    protein = TabularProtein(
        protein_id="Protein001",
        sequence="ACDEFGHIK",
        props={
            "pdb": pdb,
            "fasta": fasta,
            "target_type": "kinase",
        },
    )

    store.add_protein(protein)

    reopened = PostgresProteinStorage(
        name="Proteins",
        table_name="proteins",
        create=False,
        **db_config,
    )

    loaded = reopened.getProtein("Protein001")

    assert loaded.sequence == "ACDEFGHIK"
    assert loaded.props["pdb"] == pdb
    assert loaded.props["fasta"] == fasta

    assert len(
        reopened.searchOnProperty(
            "target_type", ["kinase"], exact=True
        )
    ) == 1


def test_credential_free_serialization(molecules, db_config):
    molecules.addMols(["CCO"])

    representations = PostgresRepresentationStore(
        name="Representations",
        chem_store=molecules,
        table_name="representations",
    )

    proteins = PostgresProteinStorage(
        name="Proteins",
        table_name="proteins",
        **db_config,
    )

    dsn = db_config["connection_string"]

    for store in (molecules, representations, proteins):
        binary = pickle.dumps(store)
        encoded = jsonpickle.encode(store)

        assert dsn.encode() not in binary
        assert dsn not in encoded

        assert isinstance(
            pickle.loads(binary), type(store)
        )

        assert isinstance(
            jsonpickle.decode(encoded), type(store)
        )

    assert len(pickle.loads(pickle.dumps(molecules))) == 1
