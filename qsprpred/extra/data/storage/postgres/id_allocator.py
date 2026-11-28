"""Persistent allocation of PostgreSQL storage identifiers."""

from psycopg import sql


class PostgresIDAllocator:
    """Allocate non-overlapping identifier ranges per table and run."""

    def __init__(self, schema: str):
        self.schema = schema

    def ensure_storage(self, cursor):
        """Create the counter table if it does not exist."""
        cursor.execute(
            sql.SQL("""
                CREATE TABLE IF NOT EXISTS {}.chemstore_id_counters (
                    table_name TEXT NOT NULL,
                    run_scope TEXT NOT NULL,
                    last_id BIGINT NOT NULL DEFAULT 0,
                    PRIMARY KEY (table_name, run_scope),
                    CHECK (last_id >= 0)
                );
            """).format(sql.Identifier(self.schema))
        )

    @staticmethod
    def scope(run_id: str | None) -> str:
        """Distinguish unscoped storage from named runs."""
        return "unscoped" if run_id is None else f"run:{run_id}"

    def reserve(
        self,
        cursor,
        table_name: str,
        run_id: str | None,
        count: int,
        minimum_id: int = 0,
    ) -> range:
        """Reserve a contiguous range inside the caller transaction."""
        if count <= 0:
            raise ValueError("Count must be positive.")

        if minimum_id < 0:
            raise ValueError("Minimum ID cannot be negative.")

        cursor.execute(
            sql.SQL("""
                INSERT INTO {}.chemstore_id_counters AS counters
                    (table_name, run_scope, last_id)
                VALUES (%s, %s, %s + %s)

                ON CONFLICT (table_name, run_scope)
                DO UPDATE SET
                    last_id = GREATEST(counters.last_id, %s) + %s

                RETURNING last_id;
            """).format(sql.Identifier(self.schema)),
            (
                table_name,
                self.scope(run_id),
                minimum_id,
                count,
                minimum_id,
                count,
            ),
        )

        last_id = cursor.fetchone()[0]

        return range(last_id - count + 1, last_id + 1)
