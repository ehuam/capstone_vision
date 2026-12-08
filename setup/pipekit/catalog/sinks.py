"""
Sinks: write catalog rows into a database through the DB-API (DuckDB now; SQLite in the tests; Postgres
later with its own type map and paramstyle) and export Parquet. Tables come from pipekit.models.catalog;
views from pipekit/catalog/views.sql.

duckdb is imported inside the functions that need it, so `import pipekit` works without it (the edge, the
DFC container). Parquet is written by DuckDB itself (COPY ... FORMAT PARQUET). Large tables (bench_frames,
observer_samples) go into DuckDB through a pyarrow table when pyarrow is importable (seconds instead of
minutes of executemany); otherwise, and on every other backend, executemany.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from pipekit.models.catalog import TABLES, TableSpec, ddl

VIEWS_SQL = Path(__file__).resolve().parent / "views.sql"
BULK_ROWS = 5000                    # from this many rows, DuckDB loads through Arrow when pyarrow is there
ARROW_TYPES = {"text": "string", "double": "float64", "bigint": "int64", "boolean": "bool_", "json": "string"}

TYPE_MAPS = {
    "duckdb": {"text": "VARCHAR", "double": "DOUBLE", "bigint": "BIGINT", "boolean": "BOOLEAN", "json": "VARCHAR"},
    "sqlite": {"text": "TEXT", "double": "REAL", "bigint": "INTEGER", "boolean": "INTEGER", "json": "TEXT"},
    "postgres": {"text": "TEXT", "double": "DOUBLE PRECISION", "bigint": "BIGINT", "boolean": "BOOLEAN",
                 "json": "JSONB"},
}


def view_statements(text: str | None = None) -> list[str]:
    """views.sql split into statements: ';' at the end of a line ends one; '--' comment lines dropped."""
    text = VIEWS_SQL.read_text() if text is None else text
    stmts, cur = [], []
    for line in text.splitlines():
        if line.strip().startswith("--"):
            continue
        cur.append(line)
        if line.rstrip().endswith(";"):
            stmt = "\n".join(cur).strip().rstrip(";").strip()
            if stmt:
                stmts.append(stmt)
            cur = []
    if "\n".join(cur).strip():
        stmts.append("\n".join(cur).strip())
    return stmts


def _value(spec: TableSpec, name: str, v: Any) -> Any:
    if v is None:
        return None
    t = spec.column(name).type
    if t == "json" and not isinstance(v, str):
        return json.dumps(v, sort_keys=True)
    if t == "boolean":
        return bool(v)
    if t == "bigint":
        return int(v)
    if t == "double":
        return float(v)
    return v


def _bulk_duckdb(conn, spec: TableSpec, data: list[dict]) -> bool:
    """INSERT ... SELECT from a registered Arrow table; False when pyarrow is missing (caller falls back)."""
    try:
        import pyarrow as pa
    except ImportError:
        return False
    arrays = {c.name: pa.array([_value(spec, c.name, r.get(c.name)) for r in data],
                               type=getattr(pa, ARROW_TYPES[c.type])()) for c in spec.all_columns}
    conn.register("_pipekit_bulk", pa.table(arrays))
    try:
        cols = ", ".join(spec.column_names)
        conn.execute(f"INSERT INTO {spec.name} ({cols}) SELECT {cols} FROM _pipekit_bulk")
    finally:
        conn.unregister("_pipekit_bulk")
    return True


def load(conn, rows: dict[str, list[dict]], backend: str, tables: Iterable[str] | None = None,
         views: bool = True) -> dict[str, int]:
    """Create every table, insert its rows (column order = spec), create the views. -> rows per table."""
    tmap, counts = TYPE_MAPS[backend], {}
    cur = conn                     # sqlite3 and duckdb connections both execute / executemany directly
    for name in tables or TABLES:
        spec = TABLES[name]
        cur.execute(ddl(spec, tmap))
        data = rows.get(name) or []
        if data and backend == "duckdb" and len(data) >= BULK_ROWS and _bulk_duckdb(conn, spec, data):
            pass
        elif data:
            cols = spec.column_names
            sql = f"INSERT INTO {name} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
            cur.executemany(sql, [tuple(_value(spec, c, r.get(c)) for c in cols) for r in data])
        counts[name] = len(data)
    if views:
        for stmt in view_statements():
            cur.execute(stmt)
    if backend == "sqlite":        # duckdb autocommits; commit() without a transaction raises there
        conn.commit()
    return counts


def write_duckdb(path: Path, rows: dict[str, list[dict]]) -> dict[str, int]:
    import duckdb
    conn = duckdb.connect(str(path))
    try:
        return load(conn, rows, "duckdb")
    finally:
        conn.close()


def export_parquet(db_path: Path, out_dir: Path) -> dict[str, str]:
    """One Parquet file per table (not views), written by DuckDB. -> {table: file name}."""
    import duckdb
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(db_path), read_only=True)
    try:
        files = {}
        for name in TABLES:
            f = out_dir / f"{name}.parquet"
            conn.execute(f"COPY {name} TO '{f.as_posix()}' (FORMAT PARQUET)")
            files[name] = f.name
        return files
    finally:
        conn.close()
