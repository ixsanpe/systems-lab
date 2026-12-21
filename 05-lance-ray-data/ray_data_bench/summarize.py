"""results/runs.jsonl -> results/summary.md (median over repetitions; min..max shown for the headline columns)."""
import json, os, statistics as st, collections

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(f"{HERE}/results/runs.jsonl")]
ok = [r for r in rows if not r.get("status")]
bad = [r for r in rows if r.get("status")]
FMT = {"lance": "Lance", "pq_rg1": "Parquet rg=1", "pq_rg64": "Parquet rg=64"}
ORDER = ["lance", "pq_rg1", "pq_rg64"]
g = collections.defaultdict(list)
for r in ok: g[(r["exp"], r["loc"], r["engine"], r["W"], r["B"], r["fmt"])].append(r)


def med(rs, f): return st.median(f(r) for r in rs)
def rng(rs, f): v = [f(r) for r in rs]; return f"{min(v):.1f}-{max(v):.1f}" if len(v) > 1 else ""


out = []
for loc in ("local", "s3"):
    out.append(f"\n## Lookup, {'local disk, page cache purged before every run' if loc=='local' else 'S3 (SeaweedFS) behind 25 ms +/- 10 ms proxy'}\n")
    out.append("Per-batch read latency in ms (p50 / p99), median of repetitions; rows/s is steady-state throughput; ttfb = first row delivered (incl. open, and for Ray actor start-up).\n")
    out.append("| engine | W | B | format | p50 ms | p99 ms | rows/s | ttfb s | reps | p50 range |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    keys = sorted({(k[2], k[3], k[4]) for k in g if k[0] == "lookup" and k[1] == loc}, key=lambda x: (x[2], x[0] != "direct", x[1]))
    for eng, W, B in keys:
        for fmt in ORDER:
            rs = g.get(("lookup", loc, eng, W, B, fmt))
            if not rs: continue
            out.append(f"| {eng} | {W} | {B} | {FMT[fmt]} | {med(rs, lambda r: r['batch_ms']['p50']):.2f} | {med(rs, lambda r: r['batch_ms']['p99']):.2f} | "
                       f"{med(rs, lambda r: r['rows_per_s']):.0f} | {med(rs, lambda r: r['ttfb_s']):.1f} | {len(rs)} | {rng(rs, lambda r: r['batch_ms']['p50'])} |")
    out.append("\nLance advantage over Parquet (ratio of medians; >1 means Lance faster)\n")
    out.append("| engine | W | B | vs | p50 x | p99 x | throughput x |")
    out.append("|---|---|---|---|---|---|---|")
    for eng, W, B in keys:
        L = g.get(("lookup", loc, eng, W, B, "lance"))
        for fmt in ("pq_rg1", "pq_rg64"):
            P = g.get(("lookup", loc, eng, W, B, fmt))
            if not (L and P): continue
            out.append(f"| {eng} | {W} | {B} | {FMT[fmt]} | {med(P, lambda r: r['batch_ms']['p50'])/med(L, lambda r: r['batch_ms']['p50']):.1f} | "
                       f"{med(P, lambda r: r['batch_ms']['p99'])/med(L, lambda r: r['batch_ms']['p99']):.1f} | "
                       f"{med(L, lambda r: r['rows_per_s'])/med(P, lambda r: r['rows_per_s']):.1f} |")
    out.append("\n### Engine overhead (same format, same W=1/B=1: direct vs Ray Data), p50 ms\n")
    out.append("| format | direct | ray | overhead ms |")
    out.append("|---|---|---|---|")
    for fmt in ORDER:
        D, R = g.get(("lookup", loc, "direct", 1, 1, fmt)), g.get(("lookup", loc, "ray", 1, 1, fmt))
        if D and R:
            d, r_ = med(D, lambda r: r['batch_ms']['p50']), med(R, lambda r: r['batch_ms']['p50'])
            out.append(f"| {FMT[fmt]} | {d:.2f} | {r_:.2f} | {r_-d:+.2f} |")

    out.append(f"\n## Native Ray Data readers (read_lance / read_parquet -> limit -> iter_batches, shuffle buffer), {loc}\n")
    out.append("| format | plan s | ttfb s | rows/s | wall s | rows | reps |")
    out.append("|---|---|---|---|---|---|---|")
    for fmt in ORDER:
        rs = g.get(("native", loc, "ray", 1, 16, fmt))
        if rs: out.append(f"| {FMT[fmt]} | {med(rs, lambda r: r['plan_s']):.1f} | {med(rs, lambda r: r['ttfb_s']):.1f} | {med(rs, lambda r: r['rows_per_s']):.0f} | {med(rs, lambda r: r['wall_s']):.1f} | {rs[0]['rows']} | {len(rs)} |")
if bad:
    out.append("\n## Runs that hit the timeout\n")
    for r in bad: out.append(f"- `{' '.join(r['argv'])}` -> timeout after {r['timeout_s']} s")
open(f"{HERE}/results/summary.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
