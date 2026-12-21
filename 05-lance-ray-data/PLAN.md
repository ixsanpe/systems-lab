For learning purposes, these are the steps to get hands-on with ML data storage formats (Lance vs Parquet) and Ray Data as the engine on top.
Claude is used as a mentor.

Goal: understand *why* a storage format is fast or slow for a given access pattern (random lookup, streaming scan, vector search, concurrent writes), and what an engine like Ray Data adds or costs on top — by measuring it, not by quoting vendor numbers.

Starting point (already done in an earlier project folder; code and results copied into this folder as-is):
- `parquet_vs_lance_compare.py` + `docs/parquet_vs_lance_vs_milvus_notes.md`: synthetic 300K rows x 128-dim. Random read Lance 6.5x faster, GROUP BY scan at parity, IVF_PQ ~9x faster than brute force.
- `ray_data_bench/` (README has all tables): 30 GB OpenVid video (33k clips, ~1 MB/row), Lance vs Parquet rg=1 / rg=64, direct vs Ray Data, local (page cache purged) and SeaweedFS + Toxiproxy (25 ms).
  - Parquet's penalty is read amplification from row-group size, not the engine: rg=1 matches Lance, rg=64 is 21–30x slower at p50 locally.
  - Lance pulls away on S3 for batched reads (16 rows: 68 ms vs 858 ms for rg=1) because `take` overlaps its reads.
  - Ray Data adds ~0.1 ms per call, but a single direct loop beat 8 Ray workers on local throughput.
  - `read_lance` default scanner batch (8,192 rows) = 8 GB before the first block with 1 MB rows; `scanner_options={"batch_size": 16}` fixes it. Issue draft in `ray_data_bench/ray_issue_draft.md`.

Reality check that shapes the plan: the headline numbers exist. What's missing is the *why* behind several of them (left as hypotheses), and everything on the write side. This project closes those gaps instead of re-running the same grid. Keep the dataset fixed (OpenVid part 0, same three layouts) so numbers stay comparable with the earlier run.

### Step 0: Reproduce one cell
- Code and results are copied in unchanged. Datasets stay outside git (`latency_bench/s3-data` and `data/` are gitignored).
- Environment pinned to the 2026-11-19 versions (Python 3.11, Ray 2.56.1, pylance 9.0.1, pyarrow 25) — `uv sync` in this folder.
- Run Ray scripts with `.venv/bin/python`, not `uv run` from a subfolder: Ray's uv integration then fails because `pyproject.toml` isn't in the working dir.
- `latency_bench/s3-data` is a symlink to the old bucket data (~154 GB) in the earlier project folder, so `docker compose up` here serves the same bucket. Needs OrbStack running.
- Re-run one configuration per location (e.g. direct B=16, all three layouts) and check it lands within the earlier p50 range. If it doesn't, find out why before going further (pylance / Ray version drift, disk, Docker state).
- Rebuild the environment check: Ray, pylance, pyarrow versions in `results/env.json`.

### Step 1: Explain the Ray throughput gap (open hypothesis)
- Earlier finding 5: locally, direct B=16 gave 3,167 Lance rows/s, Ray W=8 B=16 only 1,285. Hypothesis: moving ~1 MB rows through the object store to the driver. Not isolated.
- Experiments: (a) have the reader return only a checksum/length instead of bytes — if throughput jumps, it's transfer; (b) vary W on a fixed B to separate CPU contention (10 CPUs, 8 workers + driver) from transfer; (c) look at `ds.stats()` and the object store spill counters.
- Deliverable: one sentence you can defend, with the number that proves it.

### Step 2: `read_lance` memory, not just latency
- The 8 GB first scanner batch implies several GB resident in one worker. Measure it (worker RSS / Ray memory monitor) for default vs `batch_size=16`.
- Split the dataset into many fragments (e.g. 64) and redo the native-reader experiment: with one 31.7 GB fragment there was only one read task. Does parallelism change ttfb and rows/s?
- Decide whether to file the Ray issue (upstream, public — your call), and whether to fold the memory number into it.

### Step 3: Write path — concurrent commits and versions
- The notes cover Lance MVCC (fragments + manifest chain, optimistic commit, deletion vectors) only on paper. Test it:
  - N Ray workers each appending a fragment to the same dataset at once. How many commit conflicts/retries? Does every row end up there exactly once?
  - Delete a subset, check the deletion vector files, time-travel to the old version, then `compact_files` / `cleanup_old_versions` and watch disk usage.
- Note: Ray's `write_lance` was incompatible with pylance 9.0.1 — check whether a newer Ray fixes it, otherwise write via `lance.write_dataset` / fragment API from `map_batches`.
- Optional comparison: the same append storm on Delta Lake (`deltalake` Python) over Parquet.

### Step 4: Vector search as N grows
- Earlier: 300K x 128-dim, IVF_PQ 8.9 ms vs brute force 55 ms. Repeat at 1M / 5M / 20M (or until RAM says stop) and plot latency + recall@10 vs brute force. Index build time and memory too.
- Tune `num_partitions` / `nprobes` / `refine_factor` and see the recall–latency curve, not just one point.
- Optional: Milvus 3.0 External Collection pointed at the same Lance dataset (read-only serving on top of the curated data).

### Step 5 (optional): Spark
- PySpark was out of scope before. Same random-lookup and scan workloads through Spark on the Parquet layouts, to see whether the engine story differs from Ray Data.

### Caveats carried over
- "S3" is SeaweedFS + Toxiproxy, not real S3 (no bandwidth limits, throttling, cold object cache). A real S3 run would be the honest version of Step 0.
- 2 repetitions, ~1,000 samples per run: p99 for B=16 is effectively the max.
- Disk (checked 2026-12-21): `/tmp/lb_ray` is gone (rebuild with `localize.py` for local runs); `latency_bench/s3-data` (~165 GB) and `~/datasets/openvid` (59 GB) still exist. Remove `/etc/sudoers.d/purge` when done with purged runs.
