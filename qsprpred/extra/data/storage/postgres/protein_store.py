"""PostgreSQL-backed protein storage."""

import os
import re
import uuid
import json

import pandas as pd
import psycopg

from psycopg import sql
from psycopg.types.json import Jsonb

from qsprpred.extra.data.storage.protein.interfaces.protein_storage import (
    ProteinStorage,
)
from qsprpred.extra.data.storage.protein.tabular_pcm import (
    TabularProtein,
)


class PostgresProteinStorage(ProteinStorage):
    """Persistent storage of proteins, sequences and structures."""

    def __init__(
        self,
        name,
        connection_string=None,
        schema="public",
        table_name="proteins",
        run_id=None,
        sequence_col="Sequence",
        protein_col="accession",
        sequence_provider=None,
        chunk_size=1000,
        create=True,
        overwrite=False,
    ):
        if not run_id:
            raise ValueError("Protein storage requires a run_id.")

        for identifier in (schema, table_name):
            if not re.fullmatch(
                r"[a-zA-Z_][a-zA-Z0-9_]{0,62}",
                identifier,
            ):
                raise ValueError(
                    f"Invalid SQL identifier: {identifier}"
                )

        if sequence_col == protein_col:
            raise ValueError(
                "Sequence and ID properties must differ."
            )

        self._name = name
        self.connectionString = (
            connection_string
            or os.environ["QSPR_POSTGRES_DSN"]
        )
        self.schema = schema
        self.tableName = table_name
        self.runId = run_id
        self._sequenceCol = sequence_col
        self._idProp = protein_col
        self._chunkSize = chunk_size or 1000
        self.proteinSeqProvider = sequence_provider

        if create:
            self._create_storage()

        if overwrite:
            self.clear()

    @property
    def name(self):
        return self._name

    @property
    def idProp(self):
        return self._idProp

    @property
    def sequenceProp(self):
        return self._sequenceCol

    @property
    def chunkSize(self):
        return self._chunkSize

    @chunkSize.setter
    def chunkSize(self, value):
        if value <= 0:
            raise ValueError("Chunk size must be positive.")
        self._chunkSize = value

    @property
    def metaFile(self):
        return (
            f"postgresql://{self.schema}.{self.tableName}"
            f"?run_id={self.runId}"
        )

    def _connect(self):
        return psycopg.connect(
            self.connectionString,
            connect_timeout=10,
        )

    def _table(self):
        return sql.Identifier(
            self.schema,
            self.tableName,
        )

    def _create_storage(self):
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    sql.SQL(
                        "CREATE SCHEMA IF NOT EXISTS {}"
                    ).format(sql.Identifier(self.schema))
                )

                cur.execute(
                    sql.SQL("""
                        CREATE TABLE IF NOT EXISTS {} (
                            run_id TEXT NOT NULL,
                            id TEXT NOT NULL,
                            sequence TEXT,
                            props JSONB NOT NULL
                                DEFAULT '{{}}'::jsonb,
                            PRIMARY KEY (run_id, id)
                        )
                    """).format(self._table())
                )

                cur.execute(
                    sql.SQL("""
                        CREATE INDEX IF NOT EXISTS {}
                        ON {} USING GIN (props)
                    """).format(
                        sql.Identifier(
                            f"idx_{self.tableName}_props"
                        ),
                        self._table(),
                    )
                )

    @staticmethod
    def _json_value(value):
        if hasattr(value, "tolist"):
            return value.tolist()
        raise TypeError(
            f"Unsupported property type: {type(value)}"
        )

    @classmethod
    def _jsonb(cls, value):
        return Jsonb(
            value,
            dumps=lambda obj: json.dumps(
                obj,
                default=cls._json_value,
                allow_nan=False,
            ),
        )

    def _fetch(self, statement, params=()):
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(statement, params)
                return cur.fetchall()

    def _execute(self, statement, params=()):
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(statement, params)
                return cur.rowcount

    def _rows(self, ids=None):
        query = sql.SQL("""
            SELECT id, sequence, props
            FROM {}
            WHERE run_id = %s
        """).format(self._table())

        params = [self.runId]

        if ids is not None:
            query += sql.SQL(" AND id = ANY(%s)")
            params.append(list(ids))

        query += sql.SQL(" ORDER BY id")

        return self._fetch(query, params)

    def _row_to_protein(self, row):
        protein_id, sequence, props = row

        return TabularProtein(
            protein_id=protein_id,
            sequence=sequence,
            props=props or {},
        )

    def _rows_to_df(self, rows):
        records = []

        for protein_id, sequence, props in rows:
            record = dict(props or {})
            record[self.idProp] = protein_id
            record[self.sequenceProp] = sequence
            records.append(record)

        if not records:
            return pd.DataFrame(
                columns=[self.idProp, self.sequenceProp]
            ).set_index(self.idProp, drop=False)

        return pd.DataFrame(records).set_index(
            self.idProp,
            drop=False,
        )

    def getIDs(self):
        rows = self._fetch(
            sql.SQL("""
                SELECT id FROM {}
                WHERE run_id = %s
                ORDER BY id
            """).format(self._table()),
            (self.runId,),
        )

        return tuple(row[0] for row in rows)

    def __len__(self):
        return self._fetch(
            sql.SQL("""
                SELECT COUNT(*) FROM {}
                WHERE run_id = %s
            """).format(self._table()),
            (self.runId,),
        )[0][0]

    def __contains__(self, item):
        return self._fetch(
            sql.SQL("""
                SELECT EXISTS (
                    SELECT 1 FROM {}
                    WHERE run_id = %s AND id = %s
                )
            """).format(self._table()),
            (self.runId, item),
        )[0][0]

    def __getitem__(self, item):
        return self.getProtein(item)

    def addEntries(
        self,
        ids,
        props,
        raise_on_existing=True,
    ):
        ids = list(ids)

        for key, values in props.items():
            if len(values) != len(ids):
                raise ValueError(
                    f"Invalid property length: {key}"
                )

        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate IDs in input.")

        query = sql.SQL("""
            INSERT INTO {} (
                run_id, id, sequence, props
            )
            VALUES (%s, %s, %s, %s)
        """).format(self._table())

        if not raise_on_existing:
            query += sql.SQL("""
                ON CONFLICT (run_id, id)
                DO UPDATE SET
                    sequence = EXCLUDED.sequence,
                    props = EXCLUDED.props
            """)

        rows = []

        for i, protein_id in enumerate(ids):
            if not isinstance(protein_id, str) or not protein_id:
                raise ValueError("Invalid protein ID.")

            record = {
                key: values[i]
                for key, values in props.items()
            }

            supplied_id = record.pop(
                self.idProp, protein_id
            )

            if supplied_id != protein_id:
                raise ValueError("Conflicting protein IDs.")

            sequence = record.pop(
                self.sequenceProp, None
            )

            rows.append((
                self.runId,
                protein_id,
                sequence,
                self._jsonb(record),
            ))

        if not rows:
            return

        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.executemany(query, rows)

        except psycopg.errors.UniqueViolation as exc:
            raise ValueError(
                "Protein already exists."
            ) from exc

    def add_protein(
        self,
        protein,
        raise_on_existing=True,
    ):
        props = dict(protein.props or {})

        if protein.sequence is not None:
            props[self.sequenceProp] = protein.sequence
        else:
            props.setdefault(self.sequenceProp, None)

        self.addEntries(
            [protein.id],
            {
                key: [value]
                for key, value in props.items()
            },
            raise_on_existing,
        )

        return self.getProtein(protein.id)

    def getProtein(self, protein_id):
        rows = self._rows([protein_id])

        if not rows:
            raise ValueError(
                f"Protein {protein_id} not found."
            )

        return self._row_to_protein(rows[0])

    @property
    def proteins(self):
        return [
            self._row_to_protein(row)
            for row in self._rows()
        ]

    def getDF(self):
        return self._rows_to_df(self._rows())

    def getProperties(self):
        rows = self._fetch(
            sql.SQL("""
                SELECT DISTINCT key
                FROM {},
                LATERAL jsonb_object_keys(props) AS k(key)
                WHERE run_id = %s
                ORDER BY key
            """).format(self._table()),
            (self.runId,),
        )

        return [
            self.idProp,
            self.sequenceProp,
            *[
                row[0] for row in rows
                if row[0] not in (
                    self.idProp, self.sequenceProp
                )
            ],
        ]

    def hasProperty(self, name):
        return name in self.getProperties()

    def _property_expression(self, name):
        if name == self.idProp:
            return sql.SQL("to_jsonb(id)"), []

        if name == self.sequenceProp:
            return sql.SQL("to_jsonb(sequence)"), []

        return sql.SQL("(props -> %s)"), [name]

    def getProperty(self, name, ids=None):
        if not self.hasProperty(name):
            raise ValueError(
                f"Unknown property: {name}"
            )

        expression, params = (
            self._property_expression(name)
        )

        query = sql.SQL("""
            SELECT id, {}
            FROM {}
            WHERE run_id = %s
        """).format(expression, self._table())

        params.append(self.runId)

        if ids is not None:
            query += sql.SQL(" AND id = ANY(%s)")
            params.append(list(ids))

        query += sql.SQL(" ORDER BY id")

        rows = self._fetch(query, params)

        return pd.Series(
            [row[1] for row in rows],
            index=pd.Index(
                [row[0] for row in rows],
                name=self.idProp,
            ),
            name=name,
        )

    def addProperty(self, name, data, ids=None):
        if name == self.idProp:
            raise ValueError(
                "Protein identifiers are immutable."
            )

        ids = (
            list(self.getIDs())
            if ids is None else list(ids)
        )

        data = list(data)

        if len(ids) != len(data):
            raise ValueError("Property length mismatch.")

        if name == self.sequenceProp:
            query = sql.SQL("""
                UPDATE {}
                SET sequence = %s
                WHERE run_id = %s AND id = %s
            """).format(self._table())
        else:
            query = sql.SQL("""
                UPDATE {}
                SET props = jsonb_set(
                    props, ARRAY[%s]::text[], %s, true
                )
                WHERE run_id = %s AND id = %s
            """).format(self._table())

        with self._connect() as conn:
            with conn.cursor() as cur:
                for protein_id, value in zip(ids, data):
                    params = (
                        (value, self.runId, protein_id)
                        if name == self.sequenceProp
                        else (
                            name,
                            self._jsonb(value),
                            self.runId,
                            protein_id,
                        )
                    )

                    cur.execute(query, params)

                    if cur.rowcount != 1:
                        raise ValueError(
                            f"Unknown protein: {protein_id}"
                        )

    def removeProperty(self, name):
        if name in (self.idProp, self.sequenceProp):
            raise ValueError(
                "Cannot remove a core property."
            )

        self._execute(
            sql.SQL("""
                UPDATE {}
                SET props = props - %s
                WHERE run_id = %s
            """).format(self._table()),
            (name, self.runId),
        )

    def dropEntries(self, ids):
        self._execute(
            sql.SQL("""
                DELETE FROM {}
                WHERE run_id = %s AND id = ANY(%s)
            """).format(self._table()),
            (self.runId, list(ids)),
        )

    def iterChunks(self, size=None, on_props=None):
        size = size or self.chunkSize

        if size <= 0:
            raise ValueError("Invalid chunk size.")

        offset = 0

        while True:
            rows = self._fetch(
                sql.SQL("""
                    SELECT id, sequence, props
                    FROM {}
                    WHERE run_id = %s
                    ORDER BY id
                    LIMIT %s OFFSET %s
                """).format(self._table()),
                (self.runId, size, offset),
            )

            if not rows:
                break

            frame = self._rows_to_df(rows)

            if on_props is not None:
                frame = frame.reindex(
                    columns=list(on_props)
                )

            yield frame

            offset += len(rows)

    def apply(
        self,
        func,
        func_args=None,
        func_kwargs=None,
        on_props=None,
        as_df=False,
    ):
        for chunk in self.iterChunks(
            on_props=on_props
        ):
            data = (
                chunk if as_df
                else chunk.to_dict(orient="list")
            )

            yield func(
                data,
                *(func_args or []),
                **(func_kwargs or {}),
            )

    def getSubset(self, subset, ids=None):
        properties = set(subset)
        properties.update([
            self.idProp,
            self.sequenceProp,
        ])

        result = PostgresProteinStorage(
            name=f"{self.name}_subset",
            connection_string=self.connectionString,
            schema=self.schema,
            table_name=self.tableName,
            run_id=f"{self.runId}_subset_{uuid.uuid4().hex}",
            sequence_col=self.sequenceProp,
            protein_col=self.idProp,
            chunk_size=self.chunkSize,
            create=False,
        )

        rows = self._rows(ids)

        query = sql.SQL("""
            INSERT INTO {} (
                run_id, id, sequence, props
            )
            VALUES (%s, %s, %s, %s)
        """).format(self._table())

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.executemany(
                    query,
                    [
                        (
                            result.runId,
                            protein_id,
                            sequence,
                            self._jsonb({
                                key: value
                                for key, value in props.items()
                                if key in properties
                            }),
                        )
                        for protein_id, sequence, props in rows
                    ],
                )

        return result

    def searchOnProperty(
        self, prop_name, values, exact=False
    ):
        if not values:
            raise ValueError("No search values.")

        value_type = type(values[0])

        if value_type not in (str, int, float):
            raise ValueError("Unsupported search type.")

        if not all(type(v) is value_type for v in values):
            raise ValueError("Inconsistent search types.")

        expression, params = (
            self._property_expression(prop_name)
        )

        params.append(self.runId)

        if exact or value_type in (int, float):
            condition = sql.SQL(
                "value = ANY(%s::jsonb[])"
            )
            params.append([
                json.dumps(v) for v in values
            ])
        else:
            condition = sql.SQL("""
                jsonb_typeof(value) = 'string'
                AND (value #>> '{{}}') ~ ANY(%s::text[])
            """.replace("{{}}", "{}"))

            params.append(values)

        query = sql.SQL("""
            SELECT id FROM (
                SELECT id, {} AS value
                FROM {}
                WHERE run_id = %s
            ) AS candidates
            WHERE {}
            ORDER BY id
        """).format(
            expression,
            self._table(),
            condition,
        )

        ids = [
            row[0]
            for row in self._fetch(query, params)
        ]

        return self.getSubset(
            self.getProperties(), ids
        )

    def getPCMInfo(self):
        ids = self.getIDs()

        if self.proteinSeqProvider is not None:
            mapping, props = self.proteinSeqProvider(
                set(ids)
            )

            if set(mapping) != set(ids):
                raise ValueError(
                    "Sequence provider returned incomplete data."
                )

            self.addProperty(
                self.sequenceProp,
                [mapping[i] for i in ids],
                list(ids),
            )

            if props:
                for protein_id, metadata in props.items():
                    for key, value in metadata.items():
                        self.addProperty(
                            key, [value], [protein_id]
                        )

            return mapping, props

        sequences = self.getProperty(
            self.sequenceProp
        ).to_dict()

        metadata = {
            key: self.getProperty(key)
            for key in self.getProperties()
            if key not in (
                self.idProp, self.sequenceProp
            )
        }

        return sequences, metadata

    def clear(self):
        self._execute(
            sql.SQL("""
                DELETE FROM {}
                WHERE run_id = %s
            """).format(self._table()),
            (self.runId,),
        )

    def save(self):
        return self.metaFile

    def reload(self):
        return self

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("connectionString", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.connectionString = os.environ[
            "QSPR_POSTGRES_DSN"
        ]
