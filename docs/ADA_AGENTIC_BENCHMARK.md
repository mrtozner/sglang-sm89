# Agentic serving on one Ada GPU

Compare stock SGLang v0.5.23, SGLang with the SM89 overlay, and vLLM v0.34.0 on the same card. The two-turn benchmark emits a strict JSON tool call, executes a deterministic local lookup, then checks the model's final JSON against the lookup result. The fixture uses synthetic data and needs neither production services nor external tools.

## GPU and model setup

Use an x86-64 Linux host with Docker, NVIDIA Container Toolkit, and an idle 48 GB Ada GPU. The historical 300 W measurements used a 48 GB RTX 4090 D. A stock 24 GB RTX 4090 or 4090 D needs a separate model profile and a separately labeled result.

Download identical target and draft weights to local directories, then build the overlay image from this checkout. The stock image matches the overlay Dockerfile's base digest. Tune schedules on the same GPU used for serving.

```bash
export ADA_TARGET_MODEL_DIR="$HOME/.cache/sglang-sm89/models/qwen3.8-27b-fp8"
export ADA_DRAFT_MODEL_DIR="$HOME/.cache/sglang-sm89/models/qwen3.8-27b-dflash2"
export ADA_FP8_CONFIG_DIR="$HOME/.cache/sglang-sm89/fp8_configs"
hf download Qwen/Qwen3.8-27B-FP8 \
  --revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a --local-dir "$ADA_TARGET_MODEL_DIR"
hf download z-lab/Qwen3.8-27B-DFlash2 \
  --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 --local-dir "$ADA_DRAFT_MODEL_DIR"
mkdir -p "$ADA_FP8_CONFIG_DIR"
docker build -t sglang-sm89:agentic-bench .
docker run --rm --gpus device=0 --entrypoint python3 \
  -v "$ADA_TARGET_MODEL_DIR:/models/target:ro" \
  -v "$ADA_FP8_CONFIG_DIR:/root/.cache/sglang-sm89/fp8_configs" \
  sglang-sm89:agentic-bench -m sglang_sm89.autotune_fp8 --model /models/target
```

The Compose services share a loopback-only port. They use 8192 context, eight running requests, XGrammar, prefix caching, FP8 E4M3 KV and BF16 SSM state. DFlash2's eight positions include an anchor, so the corresponding vLLM setting is seven speculative tokens. Engine-specific scheduling, cache capacity and draft execution can differ. The overlay enables its FP8 draft and GDN ReplaySSM paths as part of the end-to-end candidate. Stock SGLang v0.5.23 rejects speculative ReplaySSM on this GDN model, so the stock profile uses its default state path. Record each engine's effective draft settings and cache capacity alongside the results. [DFlash decoding configuration](https://docs.vllm.ai/en/latest/features/speculative_decoding/index.html)

## Paired runs

Run the full comparison on the idle GPU with the model directory variables still exported. The runner creates the results directory and a separate Compose project, saves each engine's report, and removes its containers on exit.

```bash
bash benchmarks/run_agentic_ada_matrix.sh /tmp/sm89-ada-run
```

For manual collection, plan the order with a dry run. Collect each engine in order on the single GPU and use the same fresh run ID and flags in all arms. A new prompt namespace isolates prefix reuse per arm, so the client does not need an engine-specific cache flush.

```bash
python3 benchmarks/bench_agentic_engine_matrix.py --dry-run --out /tmp/sm89-matrix-plan.json
python3 -c 'import json; print(json.load(open("/tmp/sm89-matrix-plan.json"))["engine_order"])'
```

For example, collect `sglang-sm89` in round zero with the default seed. The other arms use `--stock-url` and `--vllm-url` respectively. Stop the benchmark service between arms. Use the same isolated Compose project throughout.

```bash
mkdir -p /tmp/sm89-ada-run
docker compose -p sm89-agentic-bench -f benchmarks/compose.agentic-ada.yml up -d sglang-sm89
# Wait until /v1/models lists qwen3.8-27b-fp8.
curl --fail --silent --show-error http://127.0.0.1:31000/v1/models
python3 benchmarks/bench_agentic_engine_matrix.py \
  --engine sglang-sm89 --round 0 --overlay-url http://127.0.0.1:31000 \
  --model qwen3.8-27b-fp8 --run-id ada-comparison-01 --concurrency 1,4,8 \
  --out /tmp/sm89-ada-run/round-0-sglang-sm89.json
docker compose -p sm89-agentic-bench -f benchmarks/compose.agentic-ada.yml down

# After each of the three engines has been measured in all three rounds.
python3 benchmarks/bench_agentic_engine_matrix.py \
  --merge /tmp/sm89-ada-run/round-*.json --out /tmp/sm89-ada-run/combined.json
```

Start with a one-pair smoke run in each service to catch model, API, or memory incompatibilities. For the published run, keep prompts, schemas, temperatures, completion cap, hardware and power limit fixed. Record model revisions, image digests, commit, driver, actual GPU power limit, and all startup options. Report exact match, valid trajectories/s, p95 tool-call and complete-trajectory latency, and cold versus warm groups. Compare the paired rounds before attributing a gain to the engine.

## First upstream contribution

Use SGLang's existing tuner for a narrow Ada Block-FP8 contribution. Start with `14336×5120` and `34816×5120` on RTX 4090 D. Run the following from an upstream checkout pinned to the PR base, with that checkout's SGLang environment.

```bash
python3 benchmark/kernels/quantization/tuning_block_wise_kernel.py \
  --N 14336 --K 5120 --out-dtype bfloat16 --save-path /tmp/sm89-upstream-tuning
```

This repo's independent validation tool compares its tuning summary against the installed stock SGLang loader without installing configs. Run it with a clean SGLang environment and the matching GPU. It uses identical inputs, checks the BF16 outputs, and records CUDA Graph timings in stock/tuned/tuned/stock order.

```bash
python3 benchmarks/bench_block_fp8_configs.py benchmarks/results/fp8_autotune_summary_4090d.json \
  --shape 14336x5120 --shape 34816x5120 --batch 1 8 32 128 512 \
  --out /tmp/sm89-block-fp8-comparison.json
```

For a fresh upstream tuner candidate, pass the generated JSON directly with its single `--shape`. Attach the raw results, the tuning command, and only the shape schedules that improve on the upstream default and pass numeric checks. Publish the agentic matrix separately with the runnable recipe and clearly labeled 48 GB and 24 GB results as they become available. [Upstream tuning guide](https://github.com/sgl-project/sglang/blob/v0.5.23/benchmark/kernels/quantization/README.md)


## v0.4.0 5-Engine Matrix Results (RTX 4090 D 48GB, 300 W)

Recorded on `2026-11-30` on an idle `NVIDIA GeForce RTX 4090 D` (`48 GB`, `300.0 W`) with identical `prompt_and_schema_sha256=f00241f7095c43188624afff179b0f3a036588c41714da8bb50931cc3407bc89` (`pairs=2`, `iterations=2`, `rounds=3`, `seed=1741`, `624/624 = 100.0%` schema-valid & exact-match on each of the 4 SGLang `v0.4.0` arms and `208/208 = 100.0%` on historical `vLLM 0.34.0`). Raw artifacts: [`benchmarks/results/agentic_engine_matrix_v040_4090d.json`](../benchmarks/results/agentic_engine_matrix_v040_4090d.json), [`benchmarks/results/agentic_c8_sweep_v040_4090d.json`](../benchmarks/results/agentic_c8_sweep_v040_4090d.json), and [`benchmarks/results/e2e_aba_baseline_vs_sm89_v040_4090d.json`](../benchmarks/results/e2e_aba_baseline_vs_sm89_v040_4090d.json). Historical `2026-11-26` baseline artifacts remain preserved in [`benchmarks/results/agentic_engine_matrix_4090d_2026-11-26.json`](../benchmarks/results/agentic_engine_matrix_4090d_2026-11-26.json) and [`benchmarks/results/block_fp8_stock_vs_tuned_4090d_2026-11-26.json`](../benchmarks/results/block_fp8_stock_vs_tuned_4090d_2026-11-26.json).

### 12-Cell Valid Tasks/s (`all_groups`) Across All 5 Engines

| `c` | `t` | Prefix Regime | `vLLM 0.34.0` | `Stock 0.5.23` | `Main bc9968e1` (`#46185`) | `sm89 v0.4.0 (0.5.23)` | `sm89 v0.4.0 (main)` | `sm89_23` vs Stock | `sm89_23` vs Main | `sm89_main` vs Main | `sm89_23` vs vLLM |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `0.0` | `catalog_first` | `0.991` | `1.483` | `1.528` | **`1.829`** | **`1.783`** | **`+23.3%`** | **`+19.7%`** | **`+16.7%`** | **`1.85×`** |
| `1` | `0.0` | `volatile_first` | `0.623` | `0.890` | `0.874` | **`1.036`** | **`1.044`** | **`+16.4%`** | **`+18.5%`** | **`+19.5%`** | **`1.66×`** |
| `1` | `0.6` | `catalog_first` | `0.975` | `1.498` | `1.489` | **`2.005`** | **`2.017`** | **`+33.8%`** | **`+34.7%`** | **`+35.5%`** | **`2.06×`** |
| `1` | `0.6` | `volatile_first` | `0.607` | `0.878` | `0.879` | **`1.035`** | **`1.030`** | **`+17.9%`** | **`+17.7%`** | **`+17.2%`** | **`1.71×`** |
| `4` | `0.0` | `catalog_first` | `1.700` | `2.763` | `2.736` | **`3.037`** | **`3.113`** | **`+9.9%`** | **`+11.0%`** | **`+13.8%`** | **`1.79×`** |
| `4` | `0.0` | `volatile_first` | `0.719` | `1.167` | `1.177` | **`1.243`** | **`1.253`** | **`+6.5%`** | **`+5.6%`** | **`+6.5%`** | **`1.73×`** |
| `4` | `0.6` | `catalog_first` | `1.694` | `2.894` | `2.922` | **`3.494`** | **`3.519`** | **`+20.7%`** | **`+19.6%`** | **`+20.4%`** | **`2.06×`** |
| `4` | `0.6` | `volatile_first` | `0.717` | `1.165` | `1.178` | **`1.256`** | **`1.250`** | **`+7.8%`** | **`+6.6%`** | **`+6.1%`** | **`1.75×`** |
| `8` | `0.0` | `catalog_first` | `1.842` | `3.890` | `3.543` | **`4.332`** | **`3.880`** | **`+11.4%`** | **`+22.3%`** | **`+9.5%`** | **`2.35×`** |
| `8` | `0.0` | `volatile_first` | `0.740` | `1.254` | `1.255` | **`1.309`** | **`1.305`** | **`+4.4%`** | **`+4.3%`** | **`+4.0%`** | **`1.77×`** |
| `8` | `0.6` | `catalog_first` | `1.855` | `3.707` | `3.467` | **`4.325`** | **`3.928`** | **`+16.7%`** | **`+24.7%`** | **`+13.3%`** | **`2.33×`** |
| `8` | `0.6` | `volatile_first` | `0.737` | `1.256` | `1.250` | **`1.315`** | **`1.305`** | **`+4.7%`** | **`+5.2%`** | **`+4.4%`** | **`1.78×`** |

- **`c=8, t=0.6` p95 latency (`all_groups`):** `volatile_first`: `10,865.1 ms` (`vLLM`) / `6,460.0 ms` (`Main`) / `6,433.1 ms` (`Stock`) → **`6,134.3 ms`** (`sm89 0.5.23`) / **`6,256.9 ms`** (`sm89 main`); `catalog_first`: `4,495.7 ms` (`vLLM`) / `3,749.5 ms` (`Main`) / `3,355.4 ms` (`Stock`) → **`3,064.2 ms`** (`sm89 0.5.23`) / **`3,472.2 ms`** (`sm89 main`).
- **`c=8, t=0.6` warm-prefix (`subsequent_group`) `catalog_first`:** `1.948` (`vLLM`) / `8.622` (`Stock`) / `9.069` (`Main`) → **`12.572`** (`sm89 0.5.23`, `+45.8%` vs Stock / `6.45×` vs vLLM) and **`13.287`** (`sm89 main`, `+46.5%` vs Main / `6.82×` vs vLLM).
- **`c=8, t=0.6` coupled-grammar policy sweep (`agentic_c8_sweep_v040_4090d.json`, `64/64` exact match per arm: `32/32` `catalog_first` + `32/32` `volatile_first`):** `MAX_SAMPLED_GRAMMAR_BS=0` (`4.284` `catalog_first` all / `12.181` sub, `661.1 ms` sub p95; `1.326` `volatile_first`, `6105.2 ms` p95) decisively outperformed `MAX_SAMPLED_GRAMMAR_BS=4` (`3.146` all / `6.279` sub, `1639.9 ms` sub p95; `1.321` `volatile_first`, `6140.4 ms` p95), `MIN_SURVIVAL=0.05` (`3.611` all / `8.341` sub), and `SAM_GRAFT=1` (`3.623` all / `7.493` sub).
- **Matched-flag control A/B/A (`e2e_aba_baseline_vs_sm89_v040_4090d.json`, `159,931` KV in all 3 arms):** Greedy English regressions from `v0.3.3` eliminated (`c=1 t=0.0 eng` `104.71 → 105.15 → 103.59`, `+0.96%` vs mean; `c=8 t=0.0 eng` `545.69 → 562.57 → 559.82`, `+1.78%` vs mean, `ttft_p50=200.8 ms`; `c=1 t=0.0 sql` `+6.98%`; `c=8 t=0.0 sql` `+2.62%`; `c=1 t=0.6 json` `+3.78%`).
