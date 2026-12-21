**Title:** [Data] `read_lance`: default scanner batch size (8192 rows) means multi-GB reads before the first block for large-row datasets

**Labels (suggested):** data, docs / usability, lance

### What happened

`ray.data.read_lance` passes `scanner_options` straight to `LanceDataset.scanner(...)` and yields one table per scanner batch. If the user doesn't set `batch_size`, Lance falls back to 8192 rows per batch. For datasets with large rows (video clips, images, ~1 MB each) the first scanner batch is therefore ~8 GB, and the read task cannot emit anything until that whole batch has been read and held in the worker. Ray then splits it into small blocks (`ReadLance->SplitBlocks`), but only afterwards.

Observed effect: very long time to first block. On a 30 GB video dataset (33k clips, ~1 MB/row) behind a 25 ms-latency S3-compatible endpoint, the first batch took ~155 s with defaults and ~4.9 s with `scanner_options={"batch_size": 16}`. Locally it was 9.5 s vs 1.9 s.

This looks like working-as-designed behaviour of Lance's default combined with Ray's thin wrapper, so I'm filing it as a usability/docs issue rather than a bug. Lance's performance guide does say to lower `batch_size` for large rows, but nothing in the `read_lance` docs points users at it, and the symptom (a stalled pipeline, high worker memory) isn't obviously connected to `scanner_options`.

### Minimal reproduction (no S3, ~9 GB of local disk)

```python
import time, numpy as np, pyarrow as pa, lance, ray

URI, N, ROW_MB = "/tmp/lance_repro/data.lance", 9000, 1          # ~9 GB of random bytes (incompressible)

rng = np.random.default_rng(0)
schema = pa.schema([("id", pa.int64()), ("blob", pa.large_binary())])
rows = (pa.record_batch([pa.array([i]), pa.array([rng.bytes(ROW_MB * 10**6)], pa.large_binary())], schema=schema) for i in range(N))
lance.write_dataset(pa.RecordBatchReader.from_batches(schema, rows), URI, schema=schema, mode="overwrite")

# Lance alone: size of the first scanner batch
first = lance.dataset(URI).scanner(columns=["blob"]).to_reader().read_next_batch()
print(f"default scanner batch: {first.num_rows} rows, {first.nbytes / 1e6:.0f} MB")

ray.init(include_dashboard=False)
for opts in (None, {"batch_size": 16}):
    t = time.perf_counter()
    ds = ray.data.read_lance(URI, columns=["blob"], scanner_options=opts)
    next(iter(ds.iter_batches(batch_size=None, batch_format="pyarrow")))
    print(f"read_lance scanner_options={opts}: time to first block {time.perf_counter() - t:.2f}s")
```

Output on my machine (Apple Silicon, local NVMe, warm page cache, so the effect is understated compared with remote storage):

```
default scanner batch: 8192 rows, 8192 MB
read_lance scanner_options=None: time to first block 8.27s
read_lance scanner_options={'batch_size': 16, 'columns': ['blob']}: time to first block 0.91s
```

`ds.stats()` for `read_lance(...).limit(64).materialize()`: `ReadLance->SplitBlocks(200)` produces 1-row blocks in both cases, but the slowest read-task output takes 1.81 s with defaults vs 42 ms with `batch_size=16`. In my tests `batch_size_bytes=16MB` also gave 16-row batches, yet the first batch was not faster (2.1 s with the scanner alone, 3.3 s through Ray), so `batch_size` (rows) is the effective knob.

### Suggestions (happy to send a PR for whichever you prefer)

1. **Docs:** add a note to the `read_lance` docstring that for large rows (images, video, other blobs) users should set `scanner_options={"batch_size": <small>}` to avoid multi-GB scanner batches before the first block.
2. **Behaviour (optional, more debatable):** pick a default that bounds the scanner batch for wide rows, so the default does not depend on row size.

### Separate minor observation

`read_lance(uri, columns=[...], scanner_options=opts)` mutates the caller's `opts` dict (it adds a `columns` key, visible in the output above). Copying the dict in `LanceDatasource.__init__` would avoid this. I can include it in the same PR or leave it out.

### Versions

- Ray 2.56.1 (the relevant code in `lance_datasource.py` looks unchanged on current master)
- pylance 9.0.1, pyarrow 25
- Python 3.11, macOS (arm64)
