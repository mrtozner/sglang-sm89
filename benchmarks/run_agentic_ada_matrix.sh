#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash benchmarks/run_agentic_ada_matrix.sh NEW_RESULTS_DIR" >&2
  exit 2
fi

bench_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
out_dir="$1"
port_url="http://127.0.0.1:31000"
model="qwen3.8-27b-fp8"
run_id="ada-$(date -u +%Y%m%d-%H%M%S)-$$"
compose=(docker compose -p "sm89-agentic-$$" -f "$bench_dir/compose.agentic-ada.yml")

"${compose[@]}" config --quiet
gpu_processes="$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader,nounits)"
if [[ -n "$gpu_processes" ]]; then
  echo "GPU 0 already has active compute processes. Use an idle GPU for the comparison." >&2
  exit 1
fi
mkdir -- "$out_dir"
nvidia-smi --id=0 --query-gpu=name,memory.total,power.limit,driver_version \
  --format=csv >"$out_dir/gpu.csv"
"${compose[@]}" config --images >"$out_dir/images.txt"
python3 "$bench_dir/bench_agentic_engine_matrix.py" --dry-run --pairs 1 --temps 0.0 \
  --concurrency 1 --run-id "$run_id" --out "$out_dir/order.json" >/dev/null
python3 - "$out_dir/order.json" >"$out_dir/order.tsv" <<'PY'
import json
import sys

with open(sys.argv[1]) as source:
    for round_index, engines in enumerate(json.load(source)["engine_order"]):
        for engine in engines:
            print(round_index, engine, sep="\t")
PY

trap '"${compose[@]}" down' EXIT
while IFS=$'\t' read -r round engine; do
  case "$engine" in
    sglang-stock) url_arg=--stock-url ;;
    sglang-sm89)  url_arg=--overlay-url ;;
    vllm)         url_arg=--vllm-url ;;
    *) exit 2 ;;
  esac

  "${compose[@]}" up -d "$engine"
  deadline=$((SECONDS + 900))
  until curl --fail --silent --max-time 5 "$port_url/v1/models" >/dev/null; do
    if (( SECONDS >= deadline )); then
      "${compose[@]}" logs --tail=100 "$engine" >&2
      exit 1
    fi
    sleep 5
  done
  python3 "$bench_dir/bench_agentic_engine_matrix.py" \
    --engine "$engine" --round "$round" "$url_arg" "$port_url" \
    --model "$model" --run-id "$run_id" --out "$out_dir/round-$round-$engine.json" >/dev/null
  "${compose[@]}" down
done <"$out_dir/order.tsv"

python3 "$bench_dir/bench_agentic_engine_matrix.py" --merge "$out_dir"/round-*.json \
  --out "$out_dir/combined.json" >/dev/null
printf 'Combined report: %s/combined.json\n' "$out_dir"
