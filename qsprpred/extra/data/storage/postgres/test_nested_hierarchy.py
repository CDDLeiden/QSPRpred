"""Integration test for nested PostgreSQL representation stores."""

import os
import uuid

import psycopg
import pytest

from psycopg import sql
from rdkit import Chem
from rdkit.Chem import AllChem

from qsprpred.extra.data.storage.postgres import (
    PostgresChemStore,
    PostgresRepresentationStore,
)


def test_nested_postgres_hierarchy():
    dsn = os.getenv("QSPR_POSTGRES_DSN")

    if not dsn:
        pytest.skip("QSPR_POSTGRES_DSN is not configured")

    schema = f"qspr_nested_{uuid.uuid4().hex[:12]}"
    run_id = "nested_test"

    try:
        with psycopg.connect(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("CREATE SCHEMA {}")
                    .format(sql.Identifier(schema))
                )

        library = PostgresChemStore(
            name="TestLibrary",
            connection_string=dsn,
            schema=schema,
            table_name="molecules",
            run_id=run_id,
            create=True,
        )

        root = library.addMols(["CCO"])[0]

        protomers = PostgresRepresentationStore(
            name="TestProtomers",
            chem_store=library,
            table_name="protomers",
        )

        poses = PostgresRepresentationStore(
            name="TestPoses",
            chem_store=protomers,
            table_name="poses",
        )

        mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
        assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
        sdf = Chem.MolToMolBlock(mol)

        protomer = protomers.addMols(
            ["CCO"],
            props={
                "parent_id": [root.id],
                "sdf": [sdf],
            },
        )[0]

        pose = poses.addMols(
            ["CCO"],
            props={
                "parent_id": [protomer.id],
                "sdf": [sdf],
                "target": ["Protein001"],
                "affinity": [-6.8],
            },
        )[0]

        assert len({root.id, protomer.id, pose.id}) == 3

        def check_hierarchy(loaded):
            assert loaded.id == root.id
            assert len(loaded.representations) == 1

            p = loaded.representations[0]
            assert p.id == protomer.id
            assert p.parent.id == root.id
            assert len(p.representations) == 1

            d = p.representations[0]
            assert d.id == pose.id
            assert d.parent.id == protomer.id
            assert d.props["target"] == "Protein001"
            assert d.props["affinity"] == -6.8
            assert d.props["sdf"] == sdf

        check_hierarchy(poses.getMol(root.id))

        loaded_pose = poses.getMol(pose.id)
        assert loaded_pose.parent.id == protomer.id

        check_hierarchy(next(poses.iterMols()))

        chunk = next(poses.iterChunks(size=1))
        check_hierarchy(chunk[0])

        reopened_library = PostgresChemStore(
            name="TestLibrary",
            connection_string=dsn,
            schema=schema,
            table_name="molecules",
            run_id=run_id,
            create=False,
        )

        reopened_protomers = PostgresRepresentationStore(
            name="TestProtomers",
            chem_store=reopened_library,
            table_name="protomers",
            create=False,
        )

        reopened_poses = PostgresRepresentationStore(
            name="TestPoses",
            chem_store=reopened_protomers,
            table_name="poses",
            create=False,
        )

        check_hierarchy(reopened_poses.getMol(root.id))

        assert len(reopened_library) == 1
        assert len(reopened_protomers.representations) == 1
        assert len(reopened_poses.representations) == 1

    finally:
        with psycopg.connect(dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE")
                    .format(sql.Identifier(schema))
                )
