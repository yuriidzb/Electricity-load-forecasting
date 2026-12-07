import sqlite3
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from tqdm import tqdm

EXCEL_MAX_ROWS = 1_048_576  # hard format limit: this includes the header row


def require_file_exists(func):
    """Checks if the file (specified in the first param) exists. If not, throws the exception. Doesn't create the file."""

    def wrapper(*args, **kwargs):
        # Extract the first positional argument
        if args:
            file_path = args[0]

            # Check existence explicitly before running the function
            if not Path(file_path).exists():
                print(f"File '{file_path}' does not exist. Skipping execution...")
                return None
        return func(*args, **kwargs)

    return wrapper


@require_file_exists
def parquet_to_xlsx(
    parquet_path: Path | str,
    xlsx_path: Path | str,
    columns: list[str] | None = None,
    sheet_name: str = "Sheet1",
    naive_datetimes: bool = False,
) -> None:
    """Reads a Parquet file (or a directory of them) into one Excel sheet. `columns=None` exports everything."""
    parquet_path = Path(parquet_path)
    xlsx_path = Path(xlsx_path)

    if columns is not None:
        available = ds.dataset(parquet_path, format="parquet").schema.names
        missing = [c for c in columns if c not in available]
        if missing:
            err = f"Column(s) {missing} not in '{parquet_path.name}'. Available: {available}"
            raise KeyError(err)

    df = pd.read_parquet(parquet_path, engine="pyarrow", columns=columns)

    if len(df) > EXCEL_MAX_ROWS - 1:
        err = f"{len(df):,} rows exceeds the Excel sheet limit of {EXCEL_MAX_ROWS - 1:,} data rows."
        raise ValueError(err)

    if naive_datetimes:
        for name in df.columns:
            if isinstance(df[name].dtype, pd.DatetimeTZDtype):
                df[name] = df[name].dt.tz_localize(None)

    xlsx_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_excel(xlsx_path, sheet_name=sheet_name, index=False)


@require_file_exists
def xlsx_to_parquet(
    xlsx_path: Path | str,
    parquet_path: Path | str,
    dtype_dict: dict | None = None,
    compression: str = "snappy",
) -> None:
    xlsx_path = Path(xlsx_path)
    parquet_path = Path(parquet_path)

    df = pd.read_excel(xlsx_path, dtype=dtype_dict if dtype_dict is not None else str)

    object_cols = df.select_dtypes(include=["object"]).columns
    df[object_cols] = df[object_cols].astype("string")

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, engine="pyarrow", compression=compression)


@require_file_exists
def parquet_to_csv(
    parquet_path: Path | str,
    csv_path: Path | str,
    columns: list[str] | None = None,
    sep: str = ",",
    encoding: str = "utf-8",
    naive_datetimes: bool = False,
) -> None:
    """Reads a Parquet file (or a directory of them) into one CSV and saves it. `columns=None` exports everything."""
    parquet_path = Path(parquet_path)
    csv_path = Path(csv_path)

    if columns is not None:
        available = ds.dataset(parquet_path, format="parquet").schema.names
        missing = [c for c in columns if c not in available]
        if missing:
            err = f"Column(s) {missing} not in '{parquet_path.name}'. Available: {available}"
            raise KeyError(err)

    df = pd.read_parquet(parquet_path, engine="pyarrow", columns=columns)

    if naive_datetimes:
        for name in df.columns:
            if isinstance(df[name].dtype, pd.DatetimeTZDtype):
                df[name] = df[name].dt.tz_localize(None)

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, sep=sep, encoding=encoding, index=False)


@require_file_exists
def csv_to_parquet(
    csv_path: Path | str,
    parquet_path: Path | str,
    dtype_dict: dict | None = None,
    compression: str = "snappy",
    sep: str = ",",
    encoding: str = "utf-8",
) -> None:
    csv_path = Path(csv_path)
    parquet_path = Path(parquet_path)

    df = pd.read_csv(csv_path, sep=sep, encoding=encoding, dtype=dtype_dict if dtype_dict is not None else str)

    object_cols = df.select_dtypes(include=["object"]).columns
    df[object_cols] = df[object_cols].astype("string")

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, engine="pyarrow", compression=compression)


# ------------------------------------------ SQLite block (begin) ------------------------------------------
def _arrow_type(declared: str):
    """SQLite's own type-affinity rules, mapped to Arrow. None means 'let pandas decide'."""
    declared = declared.upper()
    if "INT" in declared:
        return pa.int64()
    if any(word in declared for word in ("CHAR", "CLOB", "TEXT")):
        return pa.string()
    if any(word in declared for word in ("REAL", "FLOA", "DOUB")):
        return pa.float64()
    if "BLOB" in declared:
        return pa.binary()
    return None


def _table_schema(conn, table: str, first_chunk: pd.DataFrame) -> pa.Schema:
    """Fixes the column types up front so every chunk converts the same way."""
    declared = {name: _arrow_type(decl) for _, name, decl, *_ in conn.execute(f'PRAGMA table_info("{table}")')}
    guessed = pa.Table.from_pandas(first_chunk, preserve_index=False).schema

    fields = []
    for name in first_chunk.columns:
        column_type = declared.get(name) or guessed.field(name).type
        # an all-empty first chunk guesses "null", which rejects every later value
        fields.append(pa.field(name, pa.string() if column_type == pa.null() else column_type))
    return pa.schema(fields)


def _export_table(conn, table: str, target_file: Path, chunk_size: int, compression: str) -> None:
    """Streams one table into one Parquet file, chunk by chunk."""
    try:
        highest_rowid = conn.execute(f'SELECT MAX(rowid) FROM "{table}"').fetchone()[0]
    except sqlite3.OperationalError:  # WITHOUT ROWID table: no cheap estimate
        highest_rowid = None
    chunks = pd.read_sql_query(f'SELECT * FROM "{table}"', conn, chunksize=chunk_size)

    writer = schema = None
    try:
        with tqdm(total=highest_rowid, unit="row", desc=table) as progress:
            for chunk in chunks:
                if writer is None:
                    schema = _table_schema(conn, table, chunk)
                    writer = pq.ParquetWriter(target_file, schema, compression=compression)
                writer.write_table(pa.Table.from_pandas(chunk, preserve_index=False, schema=schema))
                progress.update(len(chunk))
            progress.total = progress.n  # rowid overshoots when rows were deleted
    finally:
        if writer is not None:
            writer.close()


@require_file_exists
def sqlite_to_parquet(db_file_path: Path | str, parquet_path: Path | str, tables_to_import: list, chunk_size: int = 100_000, compression: str = "zstd") -> None:
    """Exports each named table from the SQLite file into parquet_path/<table>.parquet."""
    parquet_path = Path(parquet_path)
    parquet_path.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(db_file_path)
    try:
        for table in tables_to_import:
            target_file = parquet_path / f"{table}.parquet"
            try:
                _export_table(conn, table, target_file, chunk_size, compression)
                print(f"✅ Successfully exported '{table}' (saved as {target_file.name})")
            except Exception as e:  # noqa: BLE001
                target_file.unlink(missing_ok=True)
                print(f"❌ Failed to export table '{table}': {e}")
    finally:
        conn.close()


# ------------------------------------------ SQLite block (end) ------------------------------------------
