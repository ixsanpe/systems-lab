
## Lookup, local disk, page cache purged before every run

Per-batch read latency in ms (p50 / p99), median of repetitions; rows/s is steady-state throughput; ttfb = first row delivered (incl. open, and for Ray actor start-up).

| engine | W | B | format | p50 ms | p99 ms | rows/s | ttfb s | reps | p50 range |
|---|---|---|---|---|---|---|---|---|---|
| direct | 1 | 1 | Lance | 0.42 | 2.84 | 1718 | 0.8 | 2 | 0.4-0.4 |
| direct | 1 | 1 | Parquet rg=1 | 0.31 | 2.77 | 2210 | 0.0 | 2 | 0.3-0.3 |
| direct | 1 | 1 | Parquet rg=64 | 10.91 | 29.24 | 84 | 0.0 | 2 | 10.3-11.5 |
| ray | 1 | 1 | Lance | 0.53 | 3.01 | 459 | 0.9 | 2 | 0.5-0.5 |
| ray | 1 | 1 | Parquet rg=1 | 0.40 | 2.89 | 402 | 0.4 | 2 | 0.4-0.4 |
| ray | 1 | 1 | Parquet rg=64 | 11.22 | 29.40 | 69 | 0.5 | 2 | 10.7-11.8 |
| ray | 8 | 1 | Lance | 1.05 | 4.78 | 560 | 1.1 | 2 | 1.0-1.1 |
| ray | 8 | 1 | Parquet rg=1 | 0.59 | 4.23 | 767 | 0.5 | 2 | 0.6-0.6 |
| ray | 8 | 1 | Parquet rg=64 | 31.15 | 108.41 | 134 | 0.7 | 2 | 26.7-35.6 |
| direct | 1 | 16 | Lance | 4.29 | 15.13 | 3167 | 0.7 | 2 | 3.9-4.7 |
| direct | 1 | 16 | Parquet rg=1 | 6.65 | 15.47 | 2205 | 0.0 | 2 | 6.4-6.9 |
| direct | 1 | 16 | Parquet rg=64 | 183.17 | 410.39 | 83 | 0.5 | 2 | 178.7-187.6 |
| ray | 8 | 16 | Lance | 5.57 | 31.60 | 1285 | 1.2 | 2 | 4.7-6.4 |
| ray | 8 | 16 | Parquet rg=1 | 7.27 | 23.71 | 1038 | 0.6 | 2 | 7.1-7.5 |
| ray | 8 | 16 | Parquet rg=64 | 700.21 | 1224.63 | 196 | 1.7 | 2 | 602.3-798.1 |

Lance advantage over Parquet (ratio of medians; >1 means Lance faster)

| engine | W | B | vs | p50 x | p99 x | throughput x |
|---|---|---|---|---|---|---|
| direct | 1 | 1 | Parquet rg=1 | 0.7 | 1.0 | 0.8 |
| direct | 1 | 1 | Parquet rg=64 | 26.2 | 10.3 | 20.5 |
| ray | 1 | 1 | Parquet rg=1 | 0.8 | 1.0 | 1.1 |
| ray | 1 | 1 | Parquet rg=64 | 21.2 | 9.8 | 6.6 |
| ray | 8 | 1 | Parquet rg=1 | 0.6 | 0.9 | 0.7 |
| ray | 8 | 1 | Parquet rg=64 | 29.8 | 22.7 | 4.2 |
| direct | 1 | 16 | Parquet rg=1 | 1.6 | 1.0 | 1.4 |
| direct | 1 | 16 | Parquet rg=64 | 42.7 | 27.1 | 38.2 |
| ray | 8 | 16 | Parquet rg=1 | 1.3 | 0.8 | 1.2 |
| ray | 8 | 16 | Parquet rg=64 | 125.7 | 38.8 | 6.6 |

### Engine overhead (same format, same W=1/B=1: direct vs Ray Data), p50 ms

| format | direct | ray | overhead ms |
|---|---|---|---|
| Lance | 0.42 | 0.53 | +0.11 |
| Parquet rg=1 | 0.31 | 0.40 | +0.10 |
| Parquet rg=64 | 10.91 | 11.22 | +0.31 |

## Native Ray Data readers (read_lance / read_parquet -> limit -> iter_batches, shuffle buffer), local

| format | plan s | ttfb s | rows/s | wall s | rows | reps |
|---|---|---|---|---|---|---|
| Lance | 0.8 | 14.2 | 1104 | 16.2 | 1024 | 2 |
| Parquet rg=1 | 0.8 | 5.8 | 2098 | 7.1 | 1024 | 2 |
| Parquet rg=64 | 0.7 | 5.4 | 1980 | 6.6 | 1024 | 2 |

## Lookup, S3 (SeaweedFS) behind 25 ms +/- 10 ms proxy

Per-batch read latency in ms (p50 / p99), median of repetitions; rows/s is steady-state throughput; ttfb = first row delivered (incl. open, and for Ray actor start-up).

| engine | W | B | format | p50 ms | p99 ms | rows/s | ttfb s | reps | p50 range |
|---|---|---|---|---|---|---|---|---|---|
| direct | 1 | 1 | Lance | 50.76 | 70.76 | 19 | 0.9 | 2 | 50.2-51.3 |
| direct | 1 | 1 | Parquet rg=1 | 55.57 | 94.17 | 17 | 0.3 | 2 | 55.2-55.9 |
| direct | 1 | 1 | Parquet rg=64 | 220.62 | 414.97 | 4 | 0.4 | 2 | 218.9-222.4 |
| ray | 1 | 1 | Lance | 49.01 | 64.35 | 18 | 1.4 | 2 | 49.0-49.0 |
| ray | 1 | 1 | Parquet rg=1 | 52.22 | 87.39 | 17 | 0.8 | 2 | 52.1-52.3 |
| ray | 1 | 1 | Parquet rg=64 | 215.82 | 415.00 | 4 | 1.9 | 2 | 215.1-216.6 |
| ray | 8 | 1 | Lance | 47.98 | 61.36 | 124 | 2.9 | 2 | 47.9-48.0 |
| ray | 8 | 1 | Parquet rg=1 | 50.31 | 80.50 | 124 | 0.9 | 2 | 50.2-50.4 |
| ray | 8 | 1 | Parquet rg=64 | 270.87 | 587.48 | 27 | 2.2 | 2 | 262.3-279.5 |
| direct | 1 | 16 | Lance | 68.16 | 86.57 | 231 | 0.7 | 2 | 67.7-68.6 |
| direct | 1 | 16 | Parquet rg=1 | 857.90 | 954.01 | 19 | 1.1 | 2 | 852.3-863.5 |
| direct | 1 | 16 | Parquet rg=64 | 3703.00 | 4305.16 | 4 | 3.8 | 2 | 3688.0-3718.0 |
| ray | 8 | 16 | Lance | 218.04 | 396.42 | 650 | 3.3 | 2 | 215.3-220.8 |
| ray | 8 | 16 | Parquet rg=1 | 764.18 | 860.77 | 185 | 1.6 | 2 | 763.9-764.5 |
| ray | 8 | 16 | Parquet rg=64 | 4659.53 | 5581.18 | 29 | 5.8 | 2 | 4318.9-5000.1 |

Lance advantage over Parquet (ratio of medians; >1 means Lance faster)

| engine | W | B | vs | p50 x | p99 x | throughput x |
|---|---|---|---|---|---|---|
| direct | 1 | 1 | Parquet rg=1 | 1.1 | 1.3 | 1.1 |
| direct | 1 | 1 | Parquet rg=64 | 4.3 | 5.9 | 4.5 |
| ray | 1 | 1 | Parquet rg=1 | 1.1 | 1.4 | 1.1 |
| ray | 1 | 1 | Parquet rg=64 | 4.4 | 6.4 | 4.2 |
| ray | 8 | 1 | Parquet rg=1 | 1.0 | 1.3 | 1.0 |
| ray | 8 | 1 | Parquet rg=64 | 5.6 | 9.6 | 4.6 |
| direct | 1 | 16 | Parquet rg=1 | 12.6 | 11.0 | 12.5 |
| direct | 1 | 16 | Parquet rg=64 | 54.3 | 49.7 | 53.4 |
| ray | 8 | 16 | Parquet rg=1 | 3.5 | 2.2 | 3.5 |
| ray | 8 | 16 | Parquet rg=64 | 21.4 | 14.1 | 22.4 |

### Engine overhead (same format, same W=1/B=1: direct vs Ray Data), p50 ms

| format | direct | ray | overhead ms |
|---|---|---|---|
| Lance | 50.76 | 49.01 | -1.74 |
| Parquet rg=1 | 55.57 | 52.22 | -3.35 |
| Parquet rg=64 | 220.62 | 215.82 | -4.80 |

## Native Ray Data readers (read_lance / read_parquet -> limit -> iter_batches, shuffle buffer), s3

| format | plan s | ttfb s | rows/s | wall s | rows | reps |
|---|---|---|---|---|---|---|
| Lance | 1.0 | 146.6 | 968 | 149.5 | 1024 | 2 |
| Parquet rg=1 | 2.7 | 1.8 | 1463 | 5.3 | 1024 | 2 |
| Parquet rg=64 | 1.7 | 0.9 | 1311 | 3.4 | 1024 | 2 |
