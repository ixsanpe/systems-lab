"""
EXPLORATION SKETCH (not run end-to-end): video data stack benchmark,
Ray Data + Lance  vs  PySpark + Parquet.

Pipeline under test (identical logic on both stacks):
    decode (cv2) -> frame sampling (every STRIDE-th) -> embed -> write
Row schema written by both:
    video_id, frame_idx, jpeg (bytes), embedding (fixed-size list<float32>)

Then read-side benchmarks on the written outputs:
    A. sequential scan          (column projection over everything)
    B. random read              (N point lookups by row position)
    C. shuffled epoch           (what a training loader does: random order, batches)
    D. vector lookup            (top-k NN: brute force on Parquet vs IVF_PQ on Lance)

The embedder is a fixed random projection, NOT a real model, so the numbers
reflect I/O + scheduling + serialization rather than GPU/model time. Swap in
open_clip in `embed_frames` for a realistic run.

Setup:
    uv add pyspark            # also needs a JVM (brew install openjdk@17)
Run:
    N_VIDEOS=32 SECONDS=10 uv run python videostack_benchmark_sketch.py
    PROFILE=1 ...             # also runs E (needs `uv add torch`)

    E. torch profiler           (data vs. compute breakdown of a training-style loop)
"""

import glob
import os
import shutil
import time
from contextlib import contextmanager

import cv2
import lance
import numpy as np
import pyarrow as pa
import pyarrow.dataset as pds
import pyarrow.parquet as pq

N_VIDEOS = int(os.environ.get("N_VIDEOS", 16))
SECONDS = int(os.environ.get("SECONDS", 5))
FPS, W, H = 24, 320, 180
STRIDE = 12  # sample 2 frames/sec
DIM = 128
WORK = os.environ.get("BENCH_DIR", "/tmp/videostack_bench")  # point at scratchpad if you prefer
VIDEO_DIR, LANCE_OUT, PARQUET_OUT = (f"{WORK}/{n}" for n in ("videos", "out.lance", "out_parquet"))

_PROJ = np.random.default_rng(0).normal(size=(W * H * 3 // 64, DIM)).astype(np.float32)

SCHEMA = pa.schema([
    ("video_id", pa.string()),
    ("frame_idx", pa.int32()),
    ("jpeg", pa.binary()),
    ("embedding", pa.list_(pa.float32(), DIM)),
])


@contextmanager
def timer(label, results):
    t = time.perf_counter()
    yield
    results[label] = time.perf_counter() - t
    print(f"  {label:<44} {results[label]:>9.3f} s")


# --------------------------------------------------------------------------- #
# Shared per-video logic: the *only* thing that differs between stacks is the
# orchestration and the sink.
# --------------------------------------------------------------------------- #
def embed_frames(frames: list[np.ndarray]) -> np.ndarray:
    # stand-in encoder: downsample -> flatten -> random projection -> L2 norm
    x = np.stack([cv2.resize(f, (W // 8, H // 8)).reshape(-1) for f in frames]).astype(np.float32)
    x = x[:, : _PROJ.shape[0]] if x.shape[1] >= _PROJ.shape[0] else np.pad(x, ((0, 0), (0, _PROJ.shape[0] - x.shape[1])))
    e = x @ _PROJ
    return e / np.linalg.norm(e, axis=1, keepdims=True)


def process_video(path: str) -> pa.Table:
    cap = cv2.VideoCapture(path)
    frames, idxs, i = [], [], 0
    while True:
        ok, frame = cap.read()  # decode every frame; cv2 can't skip cheaply
        if not ok:
            break
        if i % STRIDE == 0:
            frames.append(frame)
            idxs.append(i)
        i += 1
    cap.release()
    jpegs = [cv2.imencode(".jpg", f)[1].tobytes() for f in frames]
    emb = embed_frames(frames)
    vid = os.path.basename(path)
    return pa.table({
        "video_id": [vid] * len(idxs),
        "frame_idx": pa.array(idxs, pa.int32()),
        "jpeg": pa.array(jpegs, pa.binary()),
        "embedding": pa.FixedSizeListArray.from_arrays(emb.reshape(-1), DIM),
    }).cast(SCHEMA)


def make_videos():
    os.makedirs(VIDEO_DIR, exist_ok=True)
    rng = np.random.default_rng(0)
    for v in range(N_VIDEOS):
        out = cv2.VideoWriter(f"{VIDEO_DIR}/v{v:04d}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        base = rng.integers(0, 255, size=(H, W, 3), dtype=np.uint8)
        for t in range(SECONDS * FPS):
            out.write(np.roll(base, t * 3, axis=1))  # moving texture, so frames differ
        out.release()


# --------------------------------------------------------------------------- #
# Stack 1: Ray Data -> Lance
# --------------------------------------------------------------------------- #
def run_ray_lance():
    import ray

    ray.init(ignore_reinit_error=True)
    paths = sorted(glob.glob(f"{VIDEO_DIR}/*.mp4"))

    def per_video(batch: dict) -> dict:
        tables = [process_video(p) for p in batch["path"]]
        t = pa.concat_tables(tables)
        return {c: t[c].to_numpy(zero_copy_only=False) if c != "embedding"
                else np.stack(t[c].to_pylist()) for c in t.column_names}

    ds = ray.data.from_items([{"path": p} for p in paths])
    # one video per task keeps decode state local; concurrency = CPU count by default
    ds = ds.map_batches(per_video, batch_size=1, num_cpus=1)
    ds.write_lance(LANCE_OUT)  # parallel fragment writes, one commit


# --------------------------------------------------------------------------- #
# Stack 2: PySpark -> Parquet
# --------------------------------------------------------------------------- #
#
# Notes (coming from tabular/SQL):
# - Decoding a video is a fan-out: 1 input row (a path) -> ~N output rows (frames),
#   done by a C library (cv2). No SQL built-in does this, so we need Python code.
#   `mapInArrow` = "run my Python on each batch of rows, return any number of rows"
#   (a table-valued function written in Python; same idea as mapPartitions).
# - Spark runs on the JVM, your code in a separate Python process; rows cross that
#   boundary as Arrow batches. mapInPandas/mapInArrow only differ in the batch format.
#   We use Arrow because process_video already returns Arrow, and the jpeg (binary) and
#   embedding (array) columns stay as flat buffers instead of per-row Python objects.
# - Two schemas exist on purpose: `spark_schema` (Spark types, what the JVM expects back)
#   and `spark_arrow_schema` (same columns in PyArrow types, what we build). They must match.
#   Spark has no fixed-size list type, so embedding is cast to a variable-length list here
#   (Lance keeps the fixed-size list; this is a real format difference for vector search).
# - Alternative: a UDF returning an array of frames + `explode`. Works and stays in
#   DataFrame/SQL land, but a whole video's frames must sit in ONE array cell (memory
#   scales with video length), and you can't stream batches out or control model batching.
#   Candidate extra benchmark row if we want to measure that cost.
# --------------------------------------------------------------------------- #
def run_spark_parquet():
    from pyspark.sql import SparkSession

    spark = (SparkSession.builder.master("local[*]").appName("videostack")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true").getOrCreate())
    paths = sorted(glob.glob(f"{VIDEO_DIR}/*.mp4"))

    # Spark has no fixed-size list type: emit variable-length list<float> instead
    spark_arrow_schema = SCHEMA.set(3, pa.field("embedding", pa.list_(pa.float32())))

    def per_partition(batches):
        for batch in batches:
            for p in batch.column("path").to_pylist():
                yield from process_video(p).cast(spark_arrow_schema).to_batches()

    from pyspark.sql.types import (ArrayType, BinaryType, FloatType, IntegerType, StringType, StructField, StructType)
    spark_schema = StructType([
        StructField("video_id", StringType()), StructField("frame_idx", IntegerType()),
        StructField("jpeg", BinaryType()), StructField("embedding", ArrayType(FloatType())),
    ])
    df = spark.createDataFrame([(p,) for p in paths], "path string").repartition(len(paths))
    df.mapInArrow(per_partition, spark_schema).write.mode("overwrite").parquet(PARQUET_OUT)
    spark.stop()


# --------------------------------------------------------------------------- #
# Read-side benchmarks
# --------------------------------------------------------------------------- #
def read_benchmarks(results):
    lds = lance.dataset(LANCE_OUT)
    pds_ = pds.dataset(PARQUET_OUT, format="parquet")
    n = lds.count_rows()
    assert n == pds_.count_rows(), "row counts differ between stacks"
    rng = np.random.default_rng(1)
    print(f"\nrows: {n:,}")

    print("\nA) sequential scan (embedding column only)")
    with timer("lance  scan", results):
        lds.to_table(columns=["embedding"])
    with timer("parquet scan", results):
        pds_.to_table(columns=["embedding"])

    print("\nB) random read: 500 single-row lookups (latency per call)")
    ids = rng.integers(0, n, 500).tolist()
    with timer("lance  take (one call per row)", results):
        for i in ids:
            lds.take([i], columns=["jpeg"])
    # Parquet has no row addressing: read the file containing the row, slice.
    # (Spark-written output is many files; this is the best a plain reader does.)
    files = sorted(glob.glob(f"{PARQUET_OUT}/*.parquet"))
    counts = [pq.ParquetFile(f).metadata.num_rows for f in files]
    starts = np.cumsum([0] + counts)
    with timer("parquet row lookup (file read + slice)", results):
        for i in ids:
            k = int(np.searchsorted(starts, i, side="right") - 1)
            pq.read_table(files[k], columns=["jpeg"]).slice(int(i - starts[k]), 1)

    print("\nC) shuffled epoch: random order, batch=64, jpeg+embedding")
    perm = rng.permutation(n)
    batches = [perm[i:i + 64].tolist() for i in range(0, n, 64)]
    with timer("lance  take(batch) epoch", results):
        for b in batches:
            lds.take(b, columns=["jpeg", "embedding"])
    with timer("parquet epoch (load all, then index)", results):  # best case for parquet: RAM-resident
        t = pds_.to_table(columns=["jpeg", "embedding"])
        for b in batches:
            t.take(pa.array(b))

    print("\nD) vector lookup: top-10, 50 queries")
    qs = rng.normal(size=(50, DIM)).astype(np.float32)
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    with timer("parquet brute force (load + numpy)", results):
        col = pds_.to_table(columns=["embedding"])["embedding"].combine_chunks()
        E = np.asarray(col.values).reshape(-1, DIM)
        for q in qs:
            np.argpartition(np.linalg.norm(E - q, axis=1), 10)[:10]
    if n >= 256:  # IVF_PQ needs enough rows to train
        with timer("lance  create_index IVF_PQ (one-time)", results):
            lds.create_index("embedding", "IVF_PQ", num_partitions=max(2, int(n ** 0.5) // 4),
                             num_sub_vectors=16, replace=True)
        lds = lance.dataset(LANCE_OUT)
        with timer("lance  indexed nearest", results):
            for q in qs:
                lds.to_table(nearest={"column": "embedding", "q": q, "k": 10, "nprobes": 8},
                             columns=["video_id", "frame_idx"])


# --------------------------------------------------------------------------- #
# PyTorch profiler: where does a training step spend time, data or compute?
# --------------------------------------------------------------------------- #
# Runs a toy training loop over the Lance output (shuffled batches, like E above)
# and labels each phase with record_function so they show up as named rows in
# the table and as spans in the trace. If "data/*" dominates, the loader is the
# bottleneck (the storage-format question this benchmark is about); if "model/*"
# dominates, it isn't.
#
# View the trace: open PROFILE_TRACE in https://ui.perfetto.dev (or chrome://tracing),
# or `tensorboard --logdir` on the same dir with torch-tb-profiler installed.
def profile_torch_epoch(steps=12, batch=64):
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function, schedule

    lds = lance.dataset(LANCE_OUT)
    n = lds.count_rows()
    rng = np.random.default_rng(2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = torch.nn.Sequential(torch.nn.Linear(DIM, 256), torch.nn.ReLU(), torch.nn.Linear(256, 10)).to(dev)
    opt = torch.optim.AdamW(model.parameters())
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if dev == "cuda" else [])
    trace = f"{WORK}/torch_trace.json"

    # skip 1 step, warm up 2 (profiler overhead + cudnn autotune), record 6
    sched = schedule(wait=1, warmup=2, active=6, repeat=1)
    with profile(activities=acts, schedule=sched, record_shapes=True, profile_memory=True,
                 on_trace_ready=lambda p: p.export_chrome_trace(trace)) as prof:
        for _ in range(steps):
            with record_function("data/take"):  # Lance random-access read
                t = lds.take(rng.integers(0, n, batch).tolist(), columns=["jpeg", "embedding"])
            with record_function("data/decode"):  # jpeg -> pixels: the CPU work a real vision loader does
                for b in t["jpeg"].to_pylist():
                    cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
            with record_function("data/to_device"):
                x = torch.from_numpy(np.asarray(t["embedding"].combine_chunks().values).reshape(-1, DIM)).to(dev)
                y = torch.randint(0, 10, (len(x),), device=dev)  # dummy labels
            with record_function("model/fwd_bwd"):
                loss = torch.nn.functional.cross_entropy(model(x), y)
                opt.zero_grad()
                loss.backward()
            with record_function("model/optim"):
                opt.step()
            prof.step()  # tells the schedule a step finished; required

    sort = "cuda_time_total" if dev == "cuda" else "cpu_time_total"
    print(prof.key_averages().table(sort_by=sort, row_limit=12, max_name_column_width=40))
    print(f"  chrome trace: {trace}")


def main():
    shutil.rmtree(WORK, ignore_errors=True)
    results = {}
    make_videos()
    print("WRITE PATH: decode -> sample -> embed -> write")
    with timer("ray data  -> lance", results):
        run_ray_lance()
    with timer("pyspark   -> parquet", results):
        run_spark_parquet()
    n_frames = lance.dataset(LANCE_OUT).count_rows()
    print(f"  throughput: ray {n_frames / results['ray data  -> lance']:.0f} frames/s | "
          f"spark {n_frames / results['pyspark   -> parquet']:.0f} frames/s")
    read_benchmarks(results)
    if os.environ.get("PROFILE"):
        print("\nE) torch profiler: training-style loop over the Lance output")
        profile_torch_epoch()


if __name__ == "__main__":
    main()
