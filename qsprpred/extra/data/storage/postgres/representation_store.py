"""PostgreSQL-backed hierarchical molecular representations."""

import re

import pandas as pd
from rdkit import Chem

from qsprpred.data.chem.identifiers import IndexIdentifier
from qsprpred.data.storage.tabular.hierarchical import (
    HierarchicalRepresentationStore,
    RepresentationMol,
)

from .chem_store import PostgresChemStore


class PostgresRepresentationStore(HierarchicalRepresentationStore):
    """Persistent hierarchical storage of molecular representations."""

    def __init__(
        self,
        name: str,
        chem_store: "PostgresChemStore | PostgresRepresentationStore",
        table_name: str | None = None,
        create: bool = True,
        overwrite: bool = False,
        chunk_processor=None,
        chunk_size: int | None = 1000,
        n_jobs: int = 1,
    ):
        super().__init__()

        if not isinstance(
            chem_store,
            (PostgresChemStore, PostgresRepresentationStore),
        ):
            raise TypeError(
                "A PostgreSQL parent ChemStore or "
                "RepresentationStore is required."
            )

        parent_backend = (
            chem_store.representations
            if isinstance(chem_store, PostgresRepresentationStore)
            else chem_store
        )

        self._hierarchy_depth = (
            getattr(chem_store, "_hierarchy_depth", 1) + 1
            if isinstance(chem_store, PostgresRepresentationStore)
            else 1
        )

        if parent_backend.runId is None:
            raise ValueError(
                "Hierarchical PostgreSQL storage requires a run_id."
            )

        self._name = name
        self.storage = chem_store

        default_table = re.sub(
            r"[^a-zA-Z0-9_]", "_", name.lower()
        ) + "_representations"

        table_name = table_name or default_table

        if table_name == parent_backend.tableName:
            raise ValueError(
                "Parent and representation tables must differ."
            )

        self.representations = PostgresChemStore(
            name=f"{name}_representations",
            connection_string=parent_backend.connectionString,
            schema=parent_backend.schema,
            table_name=table_name,
            run_id=parent_backend.runId,
            smiles_col=chem_store.smilesProp,
            id_col=chem_store.idProp,
            identifier=IndexIdentifier(
                zfill=20 + 4 * (self._hierarchy_depth - 1)
            ),
            standardizer=None,
            use_rdkit_cartridge=parent_backend.useRdkitCartridge,
            create=create,
            chunk_processor=chunk_processor,
            chunk_size=chunk_size,
            n_jobs=n_jobs,
        )

        if overwrite:
            self.clear()

        if create:
            self._create_parent_index()

    @property
    def name(self):
        return self._name

    @name.setter
    def name(self, value):
        self._name = value

    @property
    def baseDir(self):
        return self.storage.baseDir

    @property
    def metaFile(self):
        return self.representations.metaFile

    def _create_parent_index(self):
        store = self.representations

        with store._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(f"""
                    CREATE INDEX IF NOT EXISTS
                        idx_{store.tableName}_parent
                    ON {store._qualified_table()}
                        (run_id, (props ->> 'parent_id'));
                """)

    def _children(self, mol_id):
        """Retrieve children without creating subset tables."""
        store = self.representations

        with store._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT id, smiles, library, props
                    FROM {store._qualified_table()}
                    WHERE run_id = %s
                      AND props ->> 'parent_id' = %s
                    ORDER BY id;
                    """,
                    (store.runId, mol_id),
                )
                rows = cur.fetchall()

        children = []

        for row in rows:
            child = store._row_to_mol(row)
            child.__class__ = RepresentationMol
            children.append(child)

        return children

    def _find_mol(self, mol_id):
        try:
            return self.storage.getMol(mol_id)
        except ValueError:
            mol = self.representations.getMol(mol_id)
            mol.__class__ = RepresentationMol
            return mol

    def _attach_children(self, mol, recursive=True, visited=None):
        visited = set() if visited is None else visited

        if mol.id in visited:
            raise ValueError("Cycle in molecular hierarchy.")

        visited = visited | {mol.id}

        existing = list(mol.representations or [])
        children = self._children(mol.id)

        existing_ids = {child.id for child in existing}

        if existing_ids.intersection(child.id for child in children):
            raise ValueError("Representation ID collision.")

        combined = existing + children

        for child in combined:
            child.parent = mol

            if recursive:
                child.representations = self._attach_children(
                    child,
                    recursive=True,
                    visited=visited,
                )

        return combined or None

    def getRepresentations(
        self,
        mol_id,
        recursive=True,
        is_root=False,
    ):
        if is_root:
            mol = self.storage.getMol(mol_id)
        else:
            mol = self.representations.getMol(mol_id)
            mol.__class__ = RepresentationMol

        return self._attach_children(mol, recursive)

    def getMol(self, mol_id):
        mol = self._find_mol(mol_id)
        mol.representations = self._attach_children(mol)

        if isinstance(mol, RepresentationMol):
            parent_id = mol.props["parent_id"]
            if mol.parent is None:
                mol.parent = self._find_mol(parent_id)

        return mol

    def iterMols(self):
        for mol_id in self.storage.getMolIDs():
            yield self.getMol(mol_id)

    def iterChunks(self, size=None, on_props=None, chunk_type="mol"):
        for chunk in self.storage.iterChunks(
            size, on_props, chunk_type
        ):
            if chunk_type == "mol":
                for mol in chunk:
                    mol.representations = self._attach_children(mol)
            yield chunk

    def _validate_representations(self, props, count):
        if props is None:
            raise ValueError("Properties must be provided.")

        for required in ("parent_id", "sdf"):
            if required not in props:
                raise ValueError(
                    f"Missing required property: {required}"
                )

        for key, values in props.items():
            if len(values) != count:
                raise ValueError(
                    f"Invalid property length: {key}"
                )

        for parent_id in set(props["parent_id"]):
            self._find_mol(parent_id)

        for sdf in props["sdf"]:
            if not isinstance(sdf, str):
                raise ValueError("SDF must be a string.")

            mol = Chem.MolFromMolBlock(
                sdf,
                strictParsing=False,
                sanitize=False,
                removeHs=False,
            )

            if mol is None:
                raise ValueError("Invalid SDF representation.")

    def addMols(self, smiles, props=None, *args, **kwargs):
        smiles = list(smiles)

        self._validate_representations(props, len(smiles))

        added = self.representations.addMols(
            smiles, props, *args, **kwargs
        )

        for mol in added:
            mol.__class__ = RepresentationMol

        return added

    def addEntries(
        self,
        ids,
        props,
        raise_on_existing=True,
    ):
        ids = list(ids)

        self._validate_representations(props, len(ids))

        parent_ids = set(self.storage.getMolIDs())

        if parent_ids.intersection(ids):
            raise ValueError(
                "Representation IDs collide with parent IDs."
            )

        if set(ids).intersection(props["parent_id"]):
            raise ValueError(
                "Representations cannot reference IDs in the same batch."
            )

        return self.representations.addEntries(
            ids,
            props,
            raise_on_existing,
        )

    def removeRepresentations(self, mol_id):
        """Remove descendants while preserving the parent."""
        store = self.representations

        with store._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    WITH RECURSIVE descendants(id) AS (
                        SELECT id
                        FROM {store._qualified_table()}
                        WHERE run_id = %s
                          AND props ->> 'parent_id' = %s

                        UNION

                        SELECT child.id
                        FROM {store._qualified_table()} AS child
                        JOIN descendants AS parent
                          ON child.props ->> 'parent_id' = parent.id
                        WHERE child.run_id = %s
                    )
                    DELETE FROM {store._qualified_table()}
                    WHERE run_id = %s
                      AND id IN (SELECT id FROM descendants);
                    """,
                    (
                        store.runId,
                        mol_id,
                        store.runId,
                        store.runId,
                    ),
                )

    def getSummary(self):
        store = self.representations

        with store._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"""
                    SELECT props ->> 'parent_id', COUNT(*)
                    FROM {store._qualified_table()}
                    WHERE run_id = %s
                    GROUP BY props ->> 'parent_id'
                    ORDER BY props ->> 'parent_id';
                    """,
                    (store.runId,),
                )
                rows = cur.fetchall()

        return pd.DataFrame(
            rows,
            columns=["parent_id", "num_reps"],
        ).set_index("parent_id")

    def searchOnProperty(
        self, prop_name, values, exact=False, name=None
    ):
        return self.representations.searchOnProperty(
            prop_name, values, exact=exact, name=name
        )

    def searchWithSMARTS(
        self,
        patterns,
        operator="or",
        use_chirality=False,
        name=None,
        match_function=None,
    ):
        return self.representations.searchWithSMARTS(
            patterns,
            operator=operator,
            use_chirality=use_chirality,
            name=name,
            match_function=match_function,
        )

    def save(self):
        return self.metaFile

    def reload(self):
        return self

    def clear(self, files_only=False):
        if not files_only:
            self.representations.clear()

    def __getstate__(self):
        return {
            key: value
            for key, value in self.__dict__.items()
            if key != "_json_main"
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
