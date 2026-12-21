"""Why is native read_lance slow to first batch? Test: scanner batch_size (rows per scan batch; each row ~1 MB)."""
import sys, time, ray, json
from ray.data import DataContext
sys.path.insert(0, ".")
from bench_ray import path_of, s3_opts
loc, bs = sys.argv[1], int(sys.argv[2])
ray.init(num_cpus=10, include_dashboard=False, logging_level="ERROR"); DataContext.get_current().enable_progress_bars = False
t0 = time.perf_counter()
ds = ray.data.read_lance(path_of("lance", loc), columns=["video"], storage_options=s3_opts() if loc == "s3" else None,
                         scanner_options={"batch_size": bs} if bs else None).limit(1024)
n, first = 0, None
for b in ds.iter_batches(batch_size=16, batch_format="pyarrow", local_shuffle_buffer_size=64):
    first = first or time.perf_counter() - t0; n += b.num_rows
print(json.dumps({"exp": "probe_native_lance", "loc": loc, "scan_batch_size": bs or "default", "ttfb_s": round(first, 1), "wall_s": round(time.perf_counter() - t0, 1), "rows": n}))
