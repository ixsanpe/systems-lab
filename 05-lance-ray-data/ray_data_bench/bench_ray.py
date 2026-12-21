"""Ray Data benchmark: Lance vs Parquet on the 30 GB OpenVid set (33,117 clips, ~0.96 MB/row).

Question: how do the storage format (Lance / Parquet rg=1 / Parquet rg=64) and the engine (direct library
call vs. Ray Data) interact, locally and on S3 with injected latency?

Experiments (each is ONE fresh process, so Ray start-up / caches never leak between runs):
  lookup  : random-row fetch. Same Reader code is used by both engines.
            engine=direct -> plain Python loop, one process.
            engine=ray    -> ray.data pipeline: index rows -> map_batches(Reader actor pool, concurrency=W)
                             -> rows (video bytes) delivered to the driver via iter_batches.
  native  : the "normal" Ray Data path: ray.data.read_lance / read_parquet -> limit(N) -> iter_batches
            with a local shuffle buffer. This is streaming access (NOT random access); it shows what
            the engine does by default with each format.

  # one run
  python bench_ray.py run lookup --engine ray --fmt lance --loc local -W 8 -B 16
  # everything (what produced results/)
  python bench_ray.py suite --loc local ; python bench_ray.py suite --loc s3
  python bench_ray.py verify      # byte-identical check across the three datasets
Each run appends one JSON line to results/runs.jsonl.
"""
import argparse, json, os, platform, subprocess, sys, time
import numpy as np, pyarrow as pa, pyarrow.fs as pafs, pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "runs.jsonl")
KEY = SECRET = "minioadmin"
ENDPOINT = "http://localhost:19000"          # Toxiproxy (25 ms +/- 10 ms) in front of SeaweedFS
LOCAL_ROOT = "/tmp/lb_ray"
N_ROWS = 33117
RESERVED = 64                                 # first indices of the permutation: warm-up only, never measured

# format -> (dataset dir, file)
FORMATS = {"lance": ("ov_rg64", "data.lance"), "pq_rg64": ("ov_rg64", "data.parquet"), "pq_rg1": ("ov_rg1", "data.parquet")}


def path_of(fmt, loc):
    d, f = FORMATS[fmt]
    return f"s3://bench/{d}/{f}" if loc == "s3" else f"{LOCAL_ROOT}/{d}/{f}"


def s3_opts():
    return {"aws_access_key_id": KEY, "aws_secret_access_key": SECRET, "aws_endpoint": ENDPOINT, "aws_region": "us-east-1",
            "allow_http": "true", "aws_allow_http": "true"}


def pq_fs(loc):
    if loc == "s3":
        return pafs.S3FileSystem(access_key=KEY, secret_key=SECRET, scheme="http", endpoint_override=ENDPOINT.split("://")[1], region="us-east-1")
    return pafs.LocalFileSystem()


def pq_path(fmt, loc):
    p = path_of(fmt, loc)
    return p[5:] if loc == "s3" else p


class Reader:
    """Fetch the `video` bytes for a list of row indices. Opened once (footer/manifest fetch), then reused."""

    def __init__(self, fmt, loc, warm=()):
        t = time.perf_counter()
        self.fmt = fmt
        if fmt == "lance":
            import lance
            self.ds = lance.dataset(path_of(fmt, loc), storage_options=s3_opts() if loc == "s3" else None)
        else:
            self.pf = pq.ParquetFile(pq_path(fmt, loc), filesystem=pq_fs(loc))
            self.offs = np.cumsum([0] + [self.pf.metadata.row_group(i).num_rows for i in range(self.pf.num_row_groups)])
        self.open_s = time.perf_counter() - t
        for i in warm:                                       # steady state: discarded reads
            self.read(np.array([i]))

    def read(self, idx):
        idx = np.asarray(idx)
        if self.fmt == "lance":
            return self.ds.take([int(i) for i in idx], columns=["video"])["video"].to_pylist()
        rgs = np.searchsorted(self.offs, idx, side="right") - 1
        out = [None] * len(idx)
        for rg in np.unique(rgs):                            # each touched row group is read whole (read amplification)
            col = self.pf.read_row_group(int(rg), columns=["video"])["video"]
            for j in np.where(rgs == rg)[0]:
                out[j] = col[int(idx[j] - self.offs[rg])].as_py()
        return out


def pcts(ms):
    a = np.asarray(ms, dtype=float)
    return {"p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)), "p99": float(np.percentile(a, 99)), "max": float(a.max()), "mean": float(a.mean())}


def indices(a):
    perm = np.random.default_rng(a.seed).permutation(N_ROWS)          # without replacement, identical for all formats
    warm = perm[:RESERVED]
    lo = RESERVED + a.rep * a.n
    return warm, perm[lo:lo + a.n]


# --------------------------------------------------------------------------- lookup
def run_lookup(a):
    warm, idx = indices(a)
    B, W = a.B, a.W
    batches = [idx[i:i + B] for i in range(0, len(idx), B)]
    rec = {}
    if a.engine == "direct":
        t0 = time.perf_counter()
        r = Reader(a.fmt, a.loc, warm[:4])
        rec["open_s"] = r.open_s
        ms, nbytes = [], 0
        t1 = time.perf_counter()
        for b in batches:
            t = time.perf_counter(); out = r.read(b); ms.append((time.perf_counter() - t) * 1e3)
            nbytes += sum(len(x) for x in out)
        wall = time.perf_counter() - t1
        rec.update(batch_ms=pcts(ms), wall_s=wall, rows_per_s=len(idx) / wall, ttfb_s=rec["open_s"] + ms[0] / 1e3, bytes=nbytes)
    else:
        import ray
        from ray.data import DataContext
        ray.init(num_cpus=a.cpus, include_dashboard=False, logging_level="ERROR")
        DataContext.get_current().enable_progress_bars = False
        fmt, loc, warm4 = a.fmt, a.loc, [int(x) for x in warm[:4]]

        class RayReader:
            def __init__(self):
                self.r = Reader(fmt, loc, warm4)

            def __call__(self, batch):
                ix = batch["idx"]
                t = time.perf_counter(); blobs = self.r.read(ix); ms = (time.perf_counter() - t) * 1e3
                return pa.table({"idx": ix, "video": pa.array(blobs, pa.large_binary()), "read_ms": np.full(len(ix), ms)})

        items = [{"idx": int(i)} for i in idx]
        ds = ray.data.from_items(items, override_num_blocks=len(batches))
        ds = ds.map_batches(RayReader, batch_size=B, concurrency=W, num_cpus=1, batch_format="numpy")
        ms, nbytes, rows, first_t, first_rows = [], 0, 0, None, 0
        t0 = time.perf_counter()
        for blk in ds.iter_batches(batch_size=None, batch_format="pyarrow"):
            now = time.perf_counter()
            if first_t is None: first_t, first_rows = now, blk.num_rows
            rows += blk.num_rows
            nbytes += blk["video"].nbytes
            ms.extend(blk["read_ms"].to_numpy().tolist())            # one value per row; batch latency repeated B times
        t_end = time.perf_counter()
        assert rows == len(idx), (rows, len(idx))
        steady = max(t_end - first_t, 1e-9)
        rec.update(batch_ms=pcts(ms), wall_s=t_end - t0, rows_per_s=(rows - first_rows) / steady if rows > first_rows else rows / (t_end - t0),
                   ttfb_s=first_t - t0, bytes=nbytes)
        ray.shutdown()
    return rec


# --------------------------------------------------------------------------- native
def run_native(a):
    import ray
    from ray.data import DataContext
    ray.init(num_cpus=a.cpus, include_dashboard=False, logging_level="ERROR")
    DataContext.get_current().enable_progress_bars = False
    t0 = time.perf_counter()
    if a.fmt == "lance":
        ds = ray.data.read_lance(path_of("lance", a.loc), columns=["video"], storage_options=s3_opts() if a.loc == "s3" else None)
    else:
        ds = ray.data.read_parquet(path_of(a.fmt, a.loc), columns=["video"], filesystem=pq_fs(a.loc) if a.loc == "s3" else None)
    t_plan = time.perf_counter() - t0
    ds = ds.limit(a.n)
    rows, first_t, first_rows, nbytes, lat = 0, None, 0, 0, []
    t1 = time.perf_counter(); prev = t1
    for b in ds.iter_batches(batch_size=a.B, batch_format="pyarrow", local_shuffle_buffer_size=a.shuffle_buf):
        now = time.perf_counter(); lat.append((now - prev) * 1e3); prev = now
        if first_t is None: first_t, first_rows = now, b.num_rows
        rows += b.num_rows; nbytes += b["video"].nbytes
    t_end = time.perf_counter()
    ray.shutdown()
    steady = max(t_end - first_t, 1e-9)
    return dict(plan_s=t_plan, ttfb_s=first_t - t1, wall_s=t_end - t0, rows=rows, rows_per_s=(rows - first_rows) / steady if rows > first_rows else rows / (t_end - t1),
                batch_ms=pcts(lat[1:] or lat), bytes=nbytes)


def env():
    import ray, lance
    return {"ray": ray.__version__, "pylance": lance.__version__, "pyarrow": pa.__version__, "python": platform.python_version(),
            "cpus": os.cpu_count(), "machine": platform.machine(), "os": platform.platform()}


def cmd_run(a):
    rec = {"exp": a.exp, "engine": a.engine if a.exp == "lookup" else "ray", "fmt": a.fmt, "loc": a.loc, "W": a.W if a.engine == "ray" or a.exp == "native" else 1,
           "B": a.B, "n": a.n, "rep": a.rep, "seed": a.seed, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    rec.update(run_lookup(a) if a.exp == "lookup" else run_native(a))
    print(json.dumps(rec), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n")


# --------------------------------------------------------------------------- suite / verify
def purge():
    subprocess.run("sudo -n purge", shell=True, check=True); time.sleep(2)


def sub(argv, timeout):
    cmd = [sys.executable, os.path.abspath(__file__), "run"] + argv
    try:
        r = subprocess.run(cmd, timeout=timeout, capture_output=True, text=True)
        if r.returncode: print("FAILED", argv, r.stderr[-600:], flush=True)
        else: print(r.stdout.strip()[-400:], flush=True)
    except subprocess.TimeoutExpired:
        rec = {"exp": argv[0], "status": "timeout", "timeout_s": timeout, "argv": argv, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
        print(json.dumps(rec), flush=True)
        with open(OUT, "a") as f: f.write(json.dumps(rec) + "\n")


def cmd_suite(a):
    fmts = ["lance", "pq_rg1", "pq_rg64"]
    with open(os.path.join(HERE, "results", "env.json"), "w") as f: json.dump(env(), f, indent=1)
    for rep in range(a.reps):
        for fmt in fmts:
            # (engine, W, B): direct loops are sequential; ray adds a worker pool and batching
            for engine, W, B in [("direct", 1, 1), ("ray", 1, 1), ("ray", 8, 1), ("direct", 1, 16), ("ray", 8, 16)]:
                if a.loc == "local": purge()
                sub(["lookup", "--engine", engine, "--fmt", fmt, "--loc", a.loc, "-W", str(W), "-B", str(B), "-n", str(a.n), "--rep", str(rep)], a.timeout)
        if a.native:
            for fmt in fmts:
                if a.loc == "local": purge()
                sub(["native", "--fmt", fmt, "--loc", a.loc, "-B", "16", "-n", str(a.n_native), "--rep", str(rep)], a.native_timeout)


def cmd_verify(a):
    rng = np.random.default_rng(123); idx = rng.integers(0, N_ROWS, 12)
    import hashlib
    out = {}
    for loc in a.locs:
        for fmt in FORMATS:
            r = Reader(fmt, loc)
            out[(loc, fmt)] = [hashlib.md5(b).hexdigest()[:8] for b in r.read(idx)]
            print(loc, fmt, "open %.2fs" % r.open_s, out[(loc, fmt)][:4], flush=True)
    ref = next(iter(out.values()))
    print("ALL IDENTICAL" if all(v == ref for v in out.values()) else "MISMATCH!")


if __name__ == "__main__":
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run"); r.add_argument("exp", choices=["lookup", "native"])
    r.add_argument("--engine", choices=["direct", "ray"], default="ray"); r.add_argument("--fmt", choices=list(FORMATS), required=True)
    r.add_argument("--loc", choices=["local", "s3"], required=True); r.add_argument("-W", type=int, default=1); r.add_argument("-B", type=int, default=1)
    r.add_argument("-n", type=int, default=1024); r.add_argument("--rep", type=int, default=0); r.add_argument("--seed", type=int, default=0)
    r.add_argument("--cpus", type=int, default=10); r.add_argument("--shuffle-buf", type=int, default=64)
    s = sp.add_parser("suite"); s.add_argument("--loc", choices=["local", "s3"], required=True); s.add_argument("--reps", type=int, default=2)
    s.add_argument("-n", type=int, default=1024); s.add_argument("--n-native", type=int, default=1024); s.add_argument("--native", action="store_true")
    s.add_argument("--timeout", type=int, default=1500); s.add_argument("--native-timeout", type=int, default=900)
    v = sp.add_parser("verify"); v.add_argument("--locs", nargs="+", default=["local", "s3"])
    a = p.parse_args()
    {"run": cmd_run, "suite": cmd_suite, "verify": cmd_verify}[a.cmd](a)
