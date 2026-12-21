#!/usr/bin/env bash
# usage: ./setup_toxic.sh [latency_ms] [jitter_ms]   (default 25 / 10)
set -euo pipefail
LAT=${1:-25}; JIT=${2:-10}
curl -s -X DELETE localhost:8474/proxies/s3 >/dev/null || true
curl -s -X POST localhost:8474/proxies -d '{"name":"s3","listen":"0.0.0.0:19000","upstream":"s3:8333"}' >/dev/null
curl -s -X POST localhost:8474/proxies/s3/toxics \
  -d "{\"type\":\"latency\",\"attributes\":{\"latency\":$LAT,\"jitter\":$JIT}}" >/dev/null
echo "proxy up: localhost:19000 -> s3:8333 with ${LAT}ms +/- ${JIT}ms"
