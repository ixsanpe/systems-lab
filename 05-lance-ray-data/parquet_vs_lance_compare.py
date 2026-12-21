"""
Parquet vs Lance — random read / sequential scan / vector search.

Generates a synthetic dataset (scalar columns + a 128-dim embedding column),
writes it once as Parquet and once as a Lance dataset, then times the three
access patterns discussed in docs/parquet_vs_lance_vs_milvus_notes.md:

1. Sequential scan   -> DuckDB GROUP BY over both formats (Parquet's home turf)
2. Random read       -> point lookups by row id (Lance's home turf)
3. Vector search     -> "Parquet + brute-force numpy" (the classic external
                         vector-store pattern, minus the network hop) vs
                         Lance's native IVF_PQ index

Run:
    uv run python parquet_vs_lance_compare.py

Tune size via env vars if you want to see the gap widen/narrow:
    N_ROWS=2_000_000 uv run python parquet_vs_lance_compare.py
"""

import os
import shutil
import time
from contextlib import contextmanager

import duckdb
import lance
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq

N_ROWS = int(os.environ.get("N_ROWS", 300_000))
DIM = int(os.environ.get("DIM", 128))
N_CATEGORIES = 20
ROW_GROUP_SIZE = 50_000  # realistic-ish Parquet row group size
SEED = 0

DATA_DIR = os.environ.get(
    "BENCH_DATA_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "parquet_vs_lance"),
)
PARQUET_PATH = os.path.join(DATA_DIR, "bench.parquet")
LANCE_PATH = os.path.join(DATA_DIR, "bench.lance")


@contextmanager
def timer(label: str, results: dict):
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    results[label] = elapsed
    print(f"  {label:<38} {elapsed * 1000:>9.2f} ms")


def build_table() -> pa.Table:
    rng = np.random.default_rng(SEED)
    ids = np.arange(N_ROWS, dtype=np.int64)
    categories = rng.integers(0, N_CATEGORIES, size=N_ROWS).astype(str)
    values = rng.normal(loc=100.0, scale=15.0, size=N_ROWS)
    embeddings = rng.normal(size=(N_ROWS, DIM)).astype(np.float32)
    # normalize so L2 nearest-neighbor also behaves like cosine similarity
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    return pa.table(
        {
            "id": ids,
            "category": categories,
            "value": values,
            "embedding": pa.FixedSizeListArray.from_arrays(
                embeddings.reshape(-1), DIM
            ),
        }
    )


def write_formats(table: pa.Table):
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)
    os.makedirs(DATA_DIR)

    pq.write_table(table, PARQUET_PATH, row_group_size=ROW_GROUP_SIZE)
    lance.write_dataset(table, LANCE_PATH, max_rows_per_group=ROW_GROUP_SIZE)

    parquet_mb = os.path.getsize(PARQUET_PATH) / 1e6
    lance_mb = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, fs in os.walk(LANCE_PATH)
        for f in fs
    ) / 1e6
    print(f"Wrote {N_ROWS:,} rows x {DIM}-dim embeddings")
    print(f"  parquet: {parquet_mb:8.1f} MB  -> {PARQUET_PATH}")
    print(f"  lance:   {lance_mb:8.1f} MB  -> {LANCE_PATH}")


def bench_sequential_scan(con: duckdb.DuckDBPyConnection, results: dict):
    print("\n1) SEQUENTIAL SCAN  (GROUP BY category, avg(value), count(*))")

    with timer("parquet: duckdb read_parquet()", results):
        con.sql(
            f"""
            SELECT category, avg(value) AS avg_value, count(*) AS n
            FROM read_parquet('{PARQUET_PATH}')
            GROUP BY category ORDER BY category
            """
        ).fetchall()

    # Arrow zero-copy hand-off: register Lance's Arrow table with DuckDB
    # (the same pattern used in exercises/02_duckdb_lance_join)
    lance_table = lance.dataset(LANCE_PATH).to_table()
    con.register("lance_tbl", lance_table)
    with timer("lance: duckdb over registered Arrow table", results):
        con.sql(
            """
            SELECT category, avg(value) AS avg_value, count(*) AS n
            FROM lance_tbl
            GROUP BY category ORDER BY category
            """
        ).fetchall()

    ratio = results["lance: duckdb over registered Arrow table"] / results[
        "parquet: duckdb read_parquet()"
    ]
    print(f"  -> lance/parquet time ratio: {ratio:.2f}x "
          f"({'parquet faster' if ratio > 1 else 'lance faster'})")


def bench_random_read(results: dict, n_lookups: int = 2000):
    print(f"\n2) RANDOM READ  ({n_lookups} point lookups by id)")
    rng = np.random.default_rng(1)
    lookup_ids = rng.choice(N_ROWS, size=n_lookups, replace=False)

    # Parquet has no row-offset index: the realistic way to fetch specific
    # ids is a predicate-pushdown filter scan over the dataset.
    pq_dataset = pds.dataset(PARQUET_PATH, format="parquet")
    with timer("parquet: filter scan (isin ids)", results):
        pq_dataset.to_table(filter=pc.field("id").isin(lookup_ids.tolist()))

    # Lance supports true random access: take() addresses rows directly by
    # offset, no row-group decode required.
    lance_ds = lance.dataset(LANCE_PATH)
    with timer("lance: take(indices)", results):
        lance_ds.take(lookup_ids.tolist())

    ratio = results["parquet: filter scan (isin ids)"] / results["lance: take(indices)"]
    print(f"  -> parquet/lance time ratio: {ratio:.2f}x (lance is {ratio:.1f}x faster)")


def bench_vector_search(results: dict, k: int = 10):
    print(f"\n3) VECTOR SEARCH  (top-{k} nearest neighbors, L2)")
    rng = np.random.default_rng(2)
    query = rng.normal(size=DIM).astype(np.float32)
    query /= np.linalg.norm(query)

    # --- "Parquet" pattern: no native ANN, so mimic the real industry move —
    # materialize the vector column and brute-force search it (this is what
    # you'd do in-process, or the cost you'd pay once to load a FAISS index
    # / bulk-load a vector DB before any query can run at all).
    with timer("parquet: load column + numpy brute force", results):
        emb_col = pq.read_table(PARQUET_PATH, columns=["embedding"])["embedding"]
        emb_np = np.asarray(emb_col.combine_chunks().values).reshape(N_ROWS, DIM)
        dists = np.linalg.norm(emb_np - query, axis=1)
        top_k_parquet = np.argpartition(dists, k)[:k]

    # --- Lance, no index: brute force but via the dataset's native scanner,
    # no separate materialization step required.
    lance_ds = lance.dataset(LANCE_PATH)
    with timer("lance: to_table(nearest=...) [no index]", results):
        lance_ds.to_table(nearest={"column": "embedding", "q": query, "k": k})

    # --- Lance, with an IVF_PQ index built in place on the same dataset.
    num_partitions = 20
    num_sub_vectors = 16  # DIM must be divisible by this
    with timer("lance: create_index(IVF_PQ) [one-time build]", results):
        lance_ds.create_index(
            "embedding",
            index_type="IVF_PQ",
            metric="L2",
            num_partitions=num_partitions,
            num_sub_vectors=num_sub_vectors,
            replace=True,
        )
    lance_ds = lance.dataset(LANCE_PATH)  # reload to pick up the index
    with timer("lance: to_table(nearest=...) [IVF_PQ index]", results):
        lance_ds.to_table(nearest={"column": "embedding", "q": query, "k": k, "nprobes": 10})

    print(
        f"  -> at N={N_ROWS:,}, brute force in numpy is already fast (it's just a\n"
        f"     matrix-vector product); the IVF_PQ query-time win over brute force\n"
        f"     compounds as N grows into the millions. The one-time index build cost\n"
        f"     is the price of that speedup — and the real architectural point is that\n"
        f"     the index lives next to the data, with no ETL into a separate vector\n"
        f"     store required just to run the query at all."
    )


def main():
    print(f"N_ROWS={N_ROWS:,}  DIM={DIM}\n")
    table = build_table()
    write_formats(table)

    results = {}
    con = duckdb.connect()
    bench_sequential_scan(con, results)
    bench_random_read(results)
    bench_vector_search(results)

    print("\n--- summary (ms) ---")
    for label, secs in results.items():
        print(f"  {label:<45} {secs * 1000:>9.2f} ms")


if __name__ == "__main__":
    main()
