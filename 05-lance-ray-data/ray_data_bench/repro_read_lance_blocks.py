"""Self-contained repro: ray.data.read_lance emits one block per Lance scanner batch, and with the default scanner
batch size (8192 rows) a dataset of ~1 MB rows yields multi-GB blocks -> very slow time-to-first-block.

No S3, no external data. Needs ~9 GB free disk (random bytes, so compression cannot shrink it).
    python repro_read_lance_blocks.py [--rows 9000] [--row-mb 1.0] [--dir /tmp/lance_blocks_repro]
Prints: (A) rows/bytes of the first batches straight from the Lance scanner (no Ray),
        (B) rows/bytes of the first blocks and time-to-first-block through ray.data.read_lance, per scanner option.
"""
import argparse, json, os, platform, shutil, subprocess, sys, time
import numpy as np, pyarrow as pa

p = argparse.ArgumentParser()
p.add_argument("--rows", type=int, default=9000); p.add_argument("--row-mb", type=float, default=1.0)
p.add_argument("--dir", default="/tmp/lance_blocks_repro"); p.add_argument("--purge", action="store_true", help="run `sudo -n purge` before each timed read (macOS)")
p.add_argument("--child", help=argparse.SUPPRESS)
a = p.parse_args()
URI = os.path.join(a.dir, "data.lance")


def make():
    import lance
    shutil.rmtree(a.dir, ignore_errors=True); os.makedirs(a.dir)
    rng = np.random.default_rng(0); n = int(a.row_mb * 1e6)
    schema = pa.schema([("id", pa.int64()), ("blob", pa.large_binary())])
    gen = (pa.record_batch([pa.array([i], pa.int64()), pa.array([rng.bytes(n)], pa.large_binary())], schema=schema) for i in range(a.rows))
    t = time.time()
    lance.write_dataset(pa.RecordBatchReader.from_batches(schema, gen), URI, schema=schema)
    print(f"wrote {a.rows} rows x {a.row_mb} MB = {a.rows * a.row_mb / 1e3:.1f} GB in {time.time()-t:.0f}s")


def child(opts_json):
    """One timed read in a fresh process. Prints a JSON line."""
    import lance, ray
    from ray.data import DataContext
    opts = json.loads(opts_json) or None
    out = {"scanner_options": opts or "none (default)"}
    if os.environ.get("MODE") == "lance":                     # (A) Lance scanner alone
        ds = lance.dataset(URI); t = time.perf_counter()
        r = ds.scanner(columns=["blob"], **(opts or {})).to_reader()
        first = [r.read_next_batch() for _ in range(2)]
        out.update(ttfb_s=round(time.perf_counter() - t, 2), batch_rows=[b.num_rows for b in first], batch_mb=[round(b.nbytes / 1e6) for b in first])
    else:                                                     # (B) through Ray Data
        ray.init(num_cpus=4, include_dashboard=False, logging_level="ERROR"); DataContext.get_current().enable_progress_bars = False
        t = time.perf_counter()
        ds = ray.data.read_lance(URI, columns=["blob"], scanner_options=opts)
        rows, mbs, tt = [], [], []
        for blk in ds.iter_batches(batch_size=None, batch_format="pyarrow"):
            rows.append(blk.num_rows); mbs.append(round(blk.nbytes / 1e6)); tt.append(round(time.perf_counter() - t, 2))
            if len(rows) == 3: break
        out.update(ttfb_s=tt[0], block_rows=rows, block_mb=mbs, block_arrival_s=tt)
        ray.shutdown()
    print("RESULT " + json.dumps(out), flush=True)


def run(mode, opts):
    if a.purge: subprocess.run("sudo -n purge", shell=True, check=True); time.sleep(2)
    env = dict(os.environ, MODE=mode)
    r = subprocess.run([sys.executable, __file__, "--rows", str(a.rows), "--row-mb", str(a.row_mb), "--dir", a.dir, "--child", json.dumps(opts)],
                       env=env, capture_output=True, text=True)
    line = [l for l in r.stdout.splitlines() if l.startswith("RESULT ")]
    print(("  " + line[0][7:]) if line else r.stderr[-500:], flush=True)


if a.child is not None:
    child(a.child)
else:
    import lance, ray
    print(f"python {platform.python_version()}  ray {ray.__version__}  pylance {lance.__version__}  {platform.platform()}")
    if not os.path.exists(URI): make()
    configs = [None, {"batch_size": 16}, {"batch_size": 1024}, {"batch_size_bytes": 16 << 20}]
    print("\n(A) Lance scanner alone: first two batches"); [run("lance", c) for c in configs]
    print("\n(B) ray.data.read_lance: first three blocks and arrival times"); [run("ray", c) for c in configs]
