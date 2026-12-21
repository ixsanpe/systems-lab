"""Random-access latency: Lance vs Parquet, local disk or S3 (MinIO).

  # 0) plumbing test, no videos needed
  uv run python bench.py prepare --synthetic 400 --size-mb 1 --target /tmp/lb/local
  # 1) real clips (mp4 files, one row per file; pre-segment with ffmpeg first)
  uv run python bench.py prepare --videos ~/videos --target /tmp/lb/local
  # 2) MinIO (create bucket once: see README), optionally via the latency proxy
  uv run python bench.py prepare --videos ~/videos --target s3://bench/run1 --endpoint http://localhost:19000
  # read benchmark
  uv run python bench.py read --target s3://bench/run1 --endpoint http://localhost:19000 -n 2000

Cold  = fresh process-level handle (dataset reopened, footer/manifest fetched) + first read, repeated.
Warm  = steady state on a reused handle after warm-up reads.
Indices are a seeded permutation WITHOUT replacement, identical for both formats.
Local runs: `sudo purge` (macOS) before the cold phase, else you measure RAM.
"""
import argparse, glob, os, subprocess, time
import numpy as np, pyarrow as pa, pyarrow.fs as pafs, pyarrow.parquet as pq, lance

KEY, SECRET = "minioadmin", "minioadmin"

def s3_opts(endpoint):
    return {"aws_access_key_id": KEY, "aws_secret_access_key": SECRET, "aws_endpoint": endpoint,
            "aws_region": "us-east-1", "allow_http": "true", "aws_allow_http": "true"}

def pq_fs_path(target, endpoint):
    if target.startswith("s3://"):
        fs = pafs.S3FileSystem(access_key=KEY, secret_key=SECRET, scheme="http",
                               endpoint_override=endpoint.split("://")[1], region="us-east-1")
        return fs, target[5:] + "/data.parquet"
    return pafs.LocalFileSystem(), target + "/data.parquet"

def lance_uri(target): return target + "/data.lance"

class Pcts:
    def __init__(s): s.ms = []
    def add(s, ns): s.ms.append(ns / 1e6)
    def row(s, name):
        a = np.array(s.ms); p = lambda q: np.percentile(a, q)
        print(f"{name:<22} n={len(a):<5} p50={p(50):8.2f}  p90={p(90):8.2f}  p99={p(99):8.2f}  max={a.max():8.2f}  (ms)")

def _batches(a, paths, chunk):
    """Yield pyarrow tables of <=chunk rows; files are read lazily so memory stays bounded."""
    rng = np.random.default_rng(0)
    for lo in range(0, len(paths) if paths else a.synthetic, chunk):
        hi = min(lo + chunk, len(paths) if paths else a.synthetic)
        blobs = [open(p, "rb").read() for p in paths[lo:hi]] if paths else [rng.bytes(int(a.size_mb * 1e6)) for _ in range(hi - lo)]
        yield pa.table({"id": pa.array(range(lo, hi), pa.int64()), "video": pa.array(blobs, pa.large_binary())})

SCHEMA = pa.schema([("id", pa.int64()), ("video", pa.large_binary())])

def prepare(a):
    paths = None
    if not a.synthetic:
        root = os.path.expanduser(a.videos)   # recursive; UCF101 ships .avi, OpenVid .mp4
        paths = sorted(p for e in ("mp4", "avi") for p in glob.glob(os.path.join(root, "**", f"*.{e}"), recursive=True))
        if a.limit: paths = paths[::max(1, len(paths) // a.limit)][:a.limit]   # even subsample
    g = a.pq_rows_per_group
    chunk = max(g, (256 // g) * g)         # multiple of the row-group size, so groups are never split
    if not a.target.startswith("s3://"): os.makedirs(a.target, exist_ok=True)
    fs, path = pq_fs_path(a.target, a.endpoint)
    n = 0
    with pq.ParquetWriter(path, SCHEMA, filesystem=fs, compression="snappy") as w:   # streaming: bounded RAM
        for t in _batches(a, paths, chunk): w.write_table(t, row_group_size=g); n += t.num_rows; nbytes = locals().get("nbytes", 0) + t.nbytes
    reader = pa.RecordBatchReader.from_batches(SCHEMA, (b for t in _batches(a, paths, chunk) for b in t.to_batches()))
    lance.write_dataset(reader, lance_uri(a.target), mode="overwrite", schema=SCHEMA,
                        storage_options=s3_opts(a.endpoint) if a.target.startswith("s3://") else None)
    print(f"{n} rows, {nbytes/1e6:.0f} MB")
    print("written. parquet row groups:", pq.ParquetFile(path, filesystem=fs).num_row_groups)

class ParquetReader:
    def __init__(s, target, endpoint):
        fs, path = pq_fs_path(target, endpoint)
        s.pf = pq.ParquetFile(path, filesystem=fs)           # footer fetch happens here
        s.offs = np.cumsum([0] + [s.pf.metadata.row_group(i).num_rows for i in range(s.pf.num_row_groups)])
    def take(s, i):
        rg = int(np.searchsorted(s.offs, i, side="right") - 1)
        return s.pf.read_row_group(rg, columns=["video"])["video"][i - s.offs[rg]].as_py()  # whole group read

class LanceReader:
    def __init__(s, target, endpoint):
        so = s3_opts(endpoint) if target.startswith("s3://") else None
        s.ds = lance.dataset(lance_uri(target), storage_options=so)   # manifest fetch happens here
    def take(s, i): return s.ds.take([int(i)], columns=["video"])["video"][0].as_py()

def drop_caches(cmd):
    if cmd: subprocess.run(cmd, shell=True, check=True); time.sleep(1)

def timed(fn):
    t = time.perf_counter_ns(); out = fn(); return time.perf_counter_ns() - t, out

def read(a):
    readers = {"parquet": ParquetReader, "lance": LanceReader}
    fs, path = pq_fs_path(a.target, a.endpoint)
    n_rows = pq.ParquetFile(path, filesystem=fs).metadata.num_rows
    idx = np.random.default_rng(a.seed).permutation(n_rows)
    need = a.cold_trials + a.warmup + a.n
    if need > n_rows: print(f"note: only {n_rows} rows; reducing -n"); a.n = max(10, n_rows - a.cold_trials - a.warmup)
    for name, R in readers.items():
        cold, warm, k = Pcts(), Pcts(), 0
        for _ in range(a.cold_trials):
            drop_caches(a.purge_cmd)                        # e.g. "sudo -n purge" (host) or drop_caches (container)                      # COLD: new handle + first read
            ns, _o = timed(lambda: R(a.target, a.endpoint).take(idx[k])); cold.add(ns); k += 1
        h = R(a.target, a.endpoint)
        for _ in range(a.warmup): h.take(idx[k]); k += 1    # discarded
        for _ in range(a.n):                                # WARM: steady state
            ns, o = timed(lambda: h.take(idx[k])); warm.add(ns); k += 1
        cold.row(f"{name} cold(open+1)"); warm.row(f"{name} warm")
    pf = pq.ParquetFile(path, filesystem=fs)
    rg = pf.metadata.row_group(0); row_mb = rg.column(1).total_uncompressed_size / rg.num_rows / 1e6
    print(f"\nread amplification (parquet): row group {rg.num_rows} rows -> ~{rg.num_rows}x bytes per 1-row fetch (~{row_mb:.2f} MB/row)")

if __name__ == "__main__":
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    for c in ("prepare", "read"):
        s = sp.add_parser(c); s.add_argument("--target", required=True); s.add_argument("--endpoint", default="http://localhost:8333")
    sp.choices["prepare"].add_argument("--videos"); sp.choices["prepare"].add_argument("--synthetic", type=int); sp.choices["prepare"].add_argument("--limit", type=int)
    sp.choices["prepare"].add_argument("--size-mb", type=float, default=1.0); sp.choices["prepare"].add_argument("--pq-rows-per-group", type=int, default=64)
    r = sp.choices["read"]; r.add_argument("-n", type=int, default=1000); r.add_argument("--cold-trials", type=int, default=30)
    r.add_argument("--warmup", type=int, default=50); r.add_argument("--seed", type=int, default=0)
    r.add_argument("--purge-cmd", default=None, help="run before EACH cold trial, e.g. 'sudo -n purge'")
    a = p.parse_args(); {"prepare": prepare, "read": read}[a.cmd](a)
