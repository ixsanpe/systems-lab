# Parquet vs. Lance (vs. Delta Lake) — notes

Companion notes to `parquet_vs_lance_compare.py`, which runs the timings
referenced below against a real synthetic dataset in this environment.

## 1. Access patterns

Parquet is a columnar *file* format optimized for analytical scans: row
groups (often 128MB-1GB) -> column chunks -> pages (~1MB, individually
compressed/encoded). Lance is a columnar format built for ML data
lifecycles: random access, native versioning/ACID (manifest + fragments,
similar in spirit to Iceberg/Delta), and native vector indexing, all in one
file format. It trades some scan-throughput/compression-ratio purity for
random-access friendliness.

### Random read (point lookup by row id)

| | Parquet | Lance |
|---|---|---|
| Mechanism | Must locate + decompress the whole page containing the row (~1MB default, even with column/offset indexes for page skipping) | Layout supports direct offset addressing into a row without decoding a full page |
| Cost | Point lookup ~= decompress ~1MB to get one row — the classic "Parquet is bad at row lookups" problem | Sub-ms row fetch; published benchmarks show 100-1000x speedup over Parquet |
| Measured (300K rows, 2000 lookups) | 125.4 ms (`pyarrow.dataset` filter scan — there's no other option) | 19.3 ms (`dataset.take(indices)`) — **6.5x faster** |
| Where it matters | N/A — nobody does point lookups against Parquet in practice | Feature-store lookups, shuffled random-access reads during training epochs |

### Sequential / analytical scan

Parquet is generally at parity or ahead here — decades of encoding maturity
(dictionary, RLE, delta) plus vectorized engines (DuckDB, Velox, Spark) tuned
specifically against it. Lance 2.x closed most of the gap. Measured
(GROUP BY category, avg(value), count(*) over 300K rows): Parquet 12.8 ms,
Lance (via DuckDB registering its Arrow table, zero-copy) 8.7 ms — roughly at
parity, as expected since this is Parquet's home turf, not a place Lance is
trying to win.

### Vector search — the real differentiator

Parquet has **zero** native ANN support. Industry-standard pattern:

1. Parquet = offline/batch source of truth (embeddings as a `list<float>` column)
2. ETL job exports vectors -> builds a FAISS/HNSWlib index, or bulk-loads a
   dedicated vector store (Milvus, Pinecone, Weaviate, pgvector, OpenSearch k-NN)
3. Online queries hit the vector store, not the Parquet files
4. Now you own a dual-write/resync problem: every source-data change means
   re-syncing the index, and metadata-filter semantics (pre- vs post-filter)
   differ per vector DB

LanceDB collapses this into one system: embeddings and scalar metadata live
in the same Lance dataset, index built in place (`create_index(..., index_type="IVF_PQ")`),
single query does hybrid vector-kNN + SQL-style metadata filtering.

Measured (top-10 NN, 300K x 128-dim vectors):

| Step | Time |
|---|---|
| Parquet: load column into numpy + brute force | 79.0 ms |
| Lance: `to_table(nearest=...)`, no index (brute force via native scanner) | 55.2 ms |
| Lance: `create_index(IVF_PQ)` — one-time build | 6091 ms |
| Lance: `to_table(nearest=...)`, IVF_PQ index | 8.9 ms — **~9x faster than brute force** |

At 300K rows brute force is already fast (it's just a matrix-vector
product); the IVF_PQ win compounds as N grows into the millions. The real
point is architectural: the index lives next to the data, no ETL into a
separate vector store required just to run the query.

**Trade-off to know (verified, with the OSS-vs-Enterprise split this
originally glossed over):**

- **LanceDB OSS is a single embedded process** — no built-in sharding or
  replication. It scales with the host it runs on, and LanceDB's own docs
  put OSS throughput around **10-50 QPS** vs Enterprise's **up to 10,000
  QPS** ([LanceDB Enterprise docs](https://docs.lancedb.com/enterprise)).
  A real production account of 700M vectors on a single 32-CPU/128GB box
  reports hitting RAM limits during `IVF_PQ` index builds (worked around by
  batching in 50M-row chunks) and disk bloat from version accumulation
  (needing hourly `optimize()` cleanup) — real, but manageable, friction at
  that scale. Notably, that same migration *off* Milvus cut their monthly
  cost from $30k to $7k
  ([Scaling LanceDB: 700M vectors in production](https://sprytnyk.dev/posts/running-lancedb-in-production/)).
- **Milvus** is built C++-native for billion-scale from day one, with
  GPU acceleration and distributed clustering — but running it means
  operating Kafka, MinIO, etcd, and its own coordination plane alongside
  it, more moving parts than Pinecone or Qdrant
  ([Zilliz: Milvus vs LanceDB](https://zilliz.com/comparison/milvus-vs-lancedb)).
- **LanceDB Enterprise** (the paid/hosted tier, not OSS) now explicitly
  targets this gap: distributed query execution across a "fleet," distributed
  NVMe caching claimed to cut latency from 500-1000ms to 50-200ms, and a
  stated goal of **10B+ vector, 100B+ row scale**
  ([LanceDB Enterprise docs](https://docs.lancedb.com/enterprise)). This is
  vendor-published, not independently benchmarked at that scale in what I
  found, so treat it as a roadmap/marketing claim rather than a settled fact.

**Corrected framing:** the "not yet the default choice at billion-vector,
extreme-QPS scale" claim is accurate for **LanceDB OSS** specifically — it's
still a single-node embedded engine, and that's a real, sourced constraint
(10-50 QPS, no sharding/replication). It is *not* accurate as a blanket
statement about "Lance" once Enterprise is in scope, since that product line
is explicitly built to compete with Milvus/Pinecone at that scale — it just
doesn't have the multi-year production track record they do yet.

### Update (2026-08-12): Milvus 3.0 makes "Lance vs. Milvus" the wrong frame

Milvus 3.0 shipped 2026-07-27
([announcement](https://milvus.io/blog/announcing-milvus-3-lake-native-vector-search-and-a-more-powerful-retrieval-engine.md),
[Zilliz newsroom](https://zilliz.com/news/milvus-3-0-lake-native-vector-database)).
The headline feature is **External Collections**: Milvus can index and serve
vector/BM25/JSON/scalar search directly over data sitting in object storage
in an open table format — **Parquet, Lance, Iceberg, and Vortex are all
explicitly supported** — with no ingestion/copy into Milvus's own storage.
A new manifest-based storage engine ("Loon") is what makes point-lookup
latency over object storage viable (their benchmark: ~9.4MB -> ~0.07MB of
I/O per point read on one config).

The load-bearing caveat, from Milvus's own docs: **External Collections are
read-only and zero-copy — "not intended for systems requiring continuous
writes."** The write-heavy path is still native Milvus collections, separate
storage.

**What this changes for a Cosmos-Curator-shaped pipeline:** it does not
change the write-side recommendation — Lance remains the right choice for
the curation pipeline itself (many parallel Ray workers doing concurrent
fragment-level commits + versioning is precisely the "continuous writes"
case Milvus 3.0 says External Collections are *not* for). What it removes is
the old either/or framing for *serving*: previously, exposing the curated
Lance dataset via Milvus-grade high-QPS vector search meant ETL into a
second system (the dual-write/resync problem described above). Now a Milvus
3.0 External Collection can point at that same Lance dataset directly and
serve distributed, high-QPS search over it with zero copy and no second
system to keep in sync. Net: **Lance for ingestion, optionally Milvus 3.0
as a read-only serving layer on the same data** — not Lance-or-Milvus as a
single up-front choice.

### Runnable demo

```bash
uv run python sql_lance_ray_cosmos/parquet_vs_lance_compare.py
# or bigger, to watch the gap widen:
N_ROWS=2000000 uv run python sql_lance_ray_cosmos/parquet_vs_lance_compare.py
```

Generates a synthetic dataset, writes it as both Parquet and Lance, and
times all three patterns above.

## 2. Multi-version concurrency control (MVCC)

**Parquet has no MVCC at all.** A Parquet file (or directory of them) is
just bytes — no transaction concept, no version. Anything MVCC-like over
Parquet is either hand-rolled or comes from a table format on top: Delta
Lake, Iceberg, or Hudi. That's the reason those projects exist. So the real
comparison is **Lance vs. Delta Lake**, with Parquet as the (non-)baseline.

### Delta Lake: MVCC bolted on top of Parquet

- Data files are still plain, immutable Parquet — MVCC logic lives entirely
  outside them.
- A separate **transaction log** (`_delta_log/000...N.json`, periodically
  compacted into Parquet checkpoints) is the source of truth. Each commit
  is a JSON file listing logical actions: `add file`, `remove file`,
  metadata changes.
- Version = the log file sequence number. Time travel:
  `VERSION AS OF n` / `TIMESTAMP AS OF ts` — resolve table state by
  replaying the log up to entry n.
- Concurrency control: **optimistic**. Writer reads the log at version n,
  stages new/removed files, then tries to atomically write log entry n+1.
  Atomicity historically depended on the store supporting conditional/atomic
  put (native on HDFS/ADLS/GCS; S3 lacked this until 2024, so older
  deployments needed an external commit coordinator — DynamoDB lock table,
  Hive metastore, etc.). Losing writer detects the conflict and retries by
  rebasing.
- Deletes/updates: originally full row-group rewrite (copy-on-write);
  Delta 2.x+ added deletion vectors so a delete can be a small bitmap file
  instead of rewriting the whole Parquet file.
- Engine-agnostic by design — Spark, Trino, standalone `deltalake`/Rust
  reader, DuckDB's delta extension can all read the log. That portability
  is the core value prop, at the cost of two things to reason about
  (log + data files) instead of one.

### Lance: MVCC native to the format, not layered on

Lance doesn't separate "file format" from "table format" — it's one
system, closer in spirit to Iceberg's manifest model but *as* the storage
layer, not a spec on top of someone else's file format:

- A Lance **dataset** = a directory of immutable **fragments** (roughly
  Lance's analogue of a row group, but each is its own set of files) + a
  sequence of versioned **manifest** files. Each manifest is a snapshot:
  which fragments compose the dataset at that version, plus schema.
- Writes never mutate existing fragments — they add new fragments and
  write manifest N+1 referencing old + new fragments. Deletes are
  **deletion vector files** (row-id bitmaps per fragment) — the same idea
  as Delta's deletion vectors, but present from the start.
- Concurrency control is also **optimistic**: writer bases a new manifest
  on a known version, commit is a conditional write of manifest N+1
  (atomic rename on a filesystem, conditional PUT on supporting object
  stores, or an external commit lock otherwise). Mechanically the same
  race-and-retry as Delta, just without a JSON log to replay — the
  manifest chain *is* the log.
- Native Python API, no metastore/Spark required:
  ```python
  ds = lance.dataset(path)
  ds.versions()                    # list all versions with timestamps
  lance.dataset(path, version=3)   # read a historical snapshot directly
  ds.checkout_version(3)           # or checkout in-place
  ds.restore()                     # roll dataset head back to checked-out version
  ds.tags.create("v1-clean", 3)    # named tags on a version, like a git tag
  ds.cleanup_old_versions()        # GC unreferenced fragments/manifests past retention
  ```
- Append-only-fragment + new-manifest means **readers get snapshot
  isolation automatically** — a Ray Data job can append new curated shards
  to a Lance dataset while a training job reads a fixed version, with zero
  coordination beyond "pin the version at the start of the epoch."

**Why it matters for a curation pipeline** (see
`exercises/04_curator_stage_pipeline`): if a stage (dedup, aesthetic
filter, etc.) produces a bad output, both Delta and Lance let you roll back
to the pre-stage snapshot instead of re-running upstream stages. The
practical value of MVCC here isn't concurrent writers so much as **cheap,
instant rollback** in an iterative pipeline. Delta gets you that via the
mature Spark/JVM multi-engine ecosystem; Lance gets you the same guarantee
natively from Python/Ray/Arrow with no cluster required — the more natural
fit for an embedded, Python-first ML data pipeline.

### Delta Lake vs. Lance — comparison table

| Dimension | Delta Lake | Lance |
|---|---|---|
| Architecture | Table-format spec layered on plain Parquet + a JSON transaction log (`_delta_log`) | Native format — versioning, fragments, and encodings are the storage layer itself |
| Commit mechanism | Optimistic concurrency; atomic write of log entry N+1 | Optimistic concurrency; atomic write of manifest N+1 (manifest chain *is* the log) |
| Time travel API | SQL: `VERSION AS OF n` / `TIMESTAMP AS OF ts` | Python-native: `lance.dataset(path, version=n)`, `checkout_version()`, `restore()`, `tags` |
| Deletes/updates | Copy-on-write rewrite historically; deletion vectors added in Delta 2.x+ | Deletion vectors from the start |
| Row-level random access | No — still constrained by Parquet's row-group decode cost | Yes — native `take(indices)`, direct offset addressing |
| Vector index | None built in | Native (IVF_PQ/HNSW) on the same versioned dataset |
| Engine support | Broad and mature: Spark, Trino, Presto, Flink, standalone Rust/Python readers, DuckDB extension | Python/Rust-native (Arrow, DuckDB via registration, Ray Data); younger, narrower ecosystem |
| Primary write path | Historically Spark/JVM-centric (Rust/Python `deltalake` writer has closed the gap) | Python/Rust-native, no JVM or cluster required |
| Maturity / ecosystem | Very mature, widely deployed in lakehouse production | Newer (LanceDB-originated), smaller footprint, moving fast |
| Best-fit workload | Multi-engine analytical lakehouse, orgs already on Spark/Trino | Python-first ML pipelines: training data, embeddings, curation |

### Pros / cons

**Delta Lake**
- Battle-tested at scale, huge ecosystem, many engines can read/write it
- Strong governance/auditing tooling around table schemas (e.g. Unity Catalog)
- Deletion vectors + `OPTIMIZE`/compaction are mature and well-understood operationally
- No native vector index or fast random row access — still Parquet underneath
- Historically tied to Spark/JVM for the best write-path experience
- Two things to reason about operationally (data files + log)

**Lance**
- Random access and vector search are first-class — designed for the ML curation/training loop
- Versioning API is simple, local, Python-native — no metastore, no cluster
- One format does file layout + table versioning + ANN index, fewer moving pieces
- Narrower engine support — mostly Python/Arrow/Rust, not a drop-in for an existing Spark/Trino lakehouse
- Less production track record at Delta's scale/adoption
- Multi-engine governance/catalog tooling far less mature than Delta's

**Rule of thumb**: Delta/Iceberg answer "how do I get ACID and time travel
over my existing Spark lakehouse." Lance answers "how do I get ACID,
versioning, random access, *and* vector search natively in my Python ML
data pipeline without standing up a second system." They solve overlapping
problems for different primary users.
